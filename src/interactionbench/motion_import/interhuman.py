"""Read a raw paired InterHuman PKL without executing pickled code.

The accepted document is a dictionary with exactly these fields::

    person1, person2   per-person dictionaries (below)
    mocap_framerate    finite source frame rate in Hz, 0 < rate <= 1000
    frames             positive integer frame count

    trans        (frames, 3)   float, metres
    root_orient  (frames, 3)   float, axis-angle radians
    pose_body    (frames, 63)  float, axis-angle radians for SMPL joints 1-21
    betas        (10,)         float, SMPL+H shape coefficients
    gender       "neutral", "male" or "female"

Only NumPy array, dtype and scalar reconstruction (plus the ``_codecs.encode`` spelling of
raw bytes in old pickle protocols) is allowed while unpickling. Any other
global, including every callable that could run code, rejects the file before it is
resolved. Unknown fields are rejected rather than ignored, so hand or finger channels can
never be dropped silently.
"""

import importlib
import io
import math
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..api import InteractionBenchError

type Array = NDArray[np.float64]

PERSONS = ("person1", "person2")
TOP_FIELDS = frozenset({*PERSONS, "mocap_framerate", "frames"})
PERSON_FIELDS = frozenset({"trans", "root_orient", "pose_body", "betas", "gender"})
GENDERS = ("neutral", "male", "female")
BETAS = 10
MAX_FPS = 1000.0
# SMPL+H pose layout written for the Blender add-on: root (3), body (63), hands (90).
HAND_POSE_WIDTH = 90
POSE_WIDTH = 3 + 63 + HAND_POSE_WIDTH
# The per-person files declare this rate and the add-on is asked for the same rate, so
# it keys one Blender frame per source frame and never resamples. The true source rate
# is carried separately and restored in the exported timestamps.
IMPORTER_FPS = 60


class MotionImportError(InteractionBenchError):
    """A motion input or conversion step violates the documented import contract."""


def _latin1_bytes(text: Any, encoding: Any = "latin1") -> bytes:
    if not isinstance(text, str) or encoding not in ("latin1", "latin-1"):
        raise MotionImportError("Refusing _codecs.encode other than the latin1 bytes spelling")
    return text.encode("latin1")


def _allowed_globals() -> dict[tuple[str, str], Any]:
    multiarray = importlib.import_module("numpy._core.multiarray")
    numeric = importlib.import_module("numpy._core.numeric")
    reconstruct = multiarray._reconstruct
    scalar = multiarray.scalar
    frombuffer = numeric._frombuffer
    allowed: dict[tuple[str, str], Any] = {
        ("numpy", "ndarray"): np.ndarray,
        ("numpy", "dtype"): np.dtype,
        # Protocol 0-2 pickles spell raw bytes as _codecs.encode(text, "latin1").
        ("_codecs", "encode"): _latin1_bytes,
    }
    for package in ("numpy.core", "numpy._core"):
        allowed[(f"{package}.multiarray", "_reconstruct")] = reconstruct
        allowed[(f"{package}.multiarray", "scalar")] = scalar
        allowed[(f"{package}.numeric", "_frombuffer")] = frombuffer
    return allowed


ALLOWED_GLOBALS = _allowed_globals()


class _RestrictedUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        try:
            return ALLOWED_GLOBALS[(module, name)]
        except KeyError:
            raise MotionImportError(
                f"Refusing pickled global {module}.{name}: only NumPy arrays, dtypes and "
                "scalars may appear in a motion PKL"
            ) from None

    def persistent_load(self, pid: Any) -> Any:
        raise MotionImportError("Refusing a motion PKL with persistent references")


def restricted_load(data: bytes) -> Any:
    """Unpickle bytes allowing only NumPy array reconstruction."""
    try:
        return _RestrictedUnpickler(io.BytesIO(data)).load()
    except MotionImportError:
        raise
    except Exception as error:
        raise MotionImportError(
            f"Unreadable motion PKL: {type(error).__name__}: {error}"
        ) from error


@dataclass(frozen=True)
class PersonMotion:
    key: str
    trans: Array
    root_orient: Array
    pose_body: Array
    betas: Array
    gender: str

    def smplh_poses(self) -> Array:
        """(frames, 156) SMPL+H axis-angle poses; finger channels are explicitly zero."""
        hands = np.zeros((self.trans.shape[0], HAND_POSE_WIDTH), dtype=np.float64)
        return np.concatenate([self.root_orient, self.pose_body, hands], axis=1)


@dataclass(frozen=True)
class InterHumanClip:
    frames: int
    fps: float
    persons: tuple[PersonMotion, PersonMotion]

    def times_ns(self) -> list[int]:
        """Integer nanosecond timestamps of the source frames, starting at zero."""
        return frame_times_ns(self.frames, self.fps)


def frame_times_ns(frames: int, fps: float) -> list[int]:
    times = [round(index * 1_000_000_000 / fps) for index in range(frames)]
    if any(a >= b for a, b in zip(times, times[1:], strict=False)):
        raise MotionImportError(f"Frame rate {fps} Hz does not give increasing timestamps")
    return times


def _scalar(value: Any, label: str) -> Any:
    if isinstance(value, np.ndarray):
        if value.shape != ():
            raise MotionImportError(f"{label} must be a scalar")
        value = value[()]
    if isinstance(value, (bool, np.bool_)):
        raise MotionImportError(f"{label} must be a number, not a boolean")
    return value


def _frames(value: Any) -> int:
    value = _scalar(value, "frames")
    if not isinstance(value, (int, np.integer)):
        raise MotionImportError(f"frames must be an integer, got {type(value).__name__}")
    if int(value) < 1:
        raise MotionImportError(f"frames must be positive, got {int(value)}")
    return int(value)


def _fps(value: Any) -> float:
    value = _scalar(value, "mocap_framerate")
    if not isinstance(value, (int, float, np.integer, np.floating)):
        raise MotionImportError(
            f"mocap_framerate must be a real number, got {type(value).__name__}"
        )
    rate = float(value)
    if not math.isfinite(rate) or not 0 < rate <= MAX_FPS:
        raise MotionImportError(f"mocap_framerate must be in (0, {MAX_FPS:g}] Hz, got {rate}")
    return rate


def _array(value: Any, shape: tuple[int, ...], label: str) -> Array:
    if not isinstance(value, np.ndarray):
        raise MotionImportError(f"{label} must be a NumPy array, got {type(value).__name__}")
    if value.dtype.kind not in "fiu":
        raise MotionImportError(f"{label} must hold real numbers, got dtype {value.dtype}")
    if value.shape != shape:
        raise MotionImportError(f"{label}: expected shape {shape}, got {value.shape}")
    array = np.array(value, dtype=np.float64, copy=True)
    if not np.isfinite(array).all():
        raise MotionImportError(f"{label} contains non-finite values")
    return array


def _gender(value: Any, label: str) -> str:
    if isinstance(value, np.ndarray) and value.shape == () and value.dtype.kind == "U":
        value = str(value[()])
    if not isinstance(value, str):
        raise MotionImportError(f"{label} must be a string, got {type(value).__name__}")
    if value not in GENDERS:
        raise MotionImportError(f"{label} must be one of {GENDERS}, got {value!r}")
    return str(value)


def _exact(value: Any, label: str, expected: frozenset[str]) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise MotionImportError(f"{label} must be a dictionary, got {type(value).__name__}")
    keys = set(value)
    if any(not isinstance(key, str) for key in keys):
        raise MotionImportError(f"{label} has non-string keys")
    missing, unknown = expected - keys, keys - expected
    if missing or unknown:
        raise MotionImportError(
            f"{label}: missing {sorted(missing)}, unsupported {sorted(map(str, unknown))}"
        )
    return value


def validate_interhuman(document: Any) -> InterHumanClip:
    """Check a loaded document against the paired InterHuman layout."""
    top = _exact(document, "Motion file", TOP_FIELDS)
    frames = _frames(top["frames"])
    fps = _fps(top["mocap_framerate"])
    persons = []
    for key in PERSONS:
        body = _exact(top[key], key, PERSON_FIELDS)
        persons.append(
            PersonMotion(
                key=key,
                trans=_array(body["trans"], (frames, 3), f"{key}.trans"),
                root_orient=_array(body["root_orient"], (frames, 3), f"{key}.root_orient"),
                pose_body=_array(body["pose_body"], (frames, 63), f"{key}.pose_body"),
                betas=_array(body["betas"], (BETAS,), f"{key}.betas"),
                gender=_gender(body["gender"], f"{key}.gender"),
            )
        )
    clip = InterHumanClip(frames, fps, (persons[0], persons[1]))
    clip.times_ns()
    return clip


def load_interhuman(path: Path) -> InterHumanClip:
    """Read and validate a raw paired InterHuman PKL. The file is only read."""
    try:
        data = Path(path).read_bytes()
    except OSError as error:
        raise MotionImportError(f"Cannot read motion PKL {path}: {error}") from error
    return validate_interhuman(restricted_load(data))


def write_person_npz(path: Path, clip: InterHumanClip, person: PersonMotion) -> None:
    """Write one person in the AMASS-style layout read by the SMPL-X Blender add-on."""
    with path.open("xb") as stream:
        np.savez(
            stream,
            poses=person.smplh_poses(),
            trans=person.trans,
            betas=person.betas,
            gender=np.array(person.gender),
            mocap_framerate=np.array(IMPORTER_FPS, dtype=np.int64),
            source_mocap_framerate=np.array(clip.fps, dtype=np.float64),
            hands_recorded=np.array(False),
        )
