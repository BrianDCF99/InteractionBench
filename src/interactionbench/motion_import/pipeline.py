"""Convert a raw paired InterHuman PKL into retargeter inputs.

Stages: validate the PKL with a restricted unpickler, write one AMASS-style NPZ per
person, run the packaged extraction script inside the user's Blender with the user's
SMPL-X add-on, check and convert the extracted skeletons, then publish

    inputs/person1.npz, inputs/person2.npz   per-person add-on input
    extracted.npz                             paired Blender bone transforms
    joint-motion.json                         interactionbench.joint-motion.v1
    source-model.xml                          paired primitive MJCF (p1_/p2_ bodies)
    blender.log                               Blender's console output
    import-receipt.json                       hashes, timing, conventions, identities

All work happens in a hidden staging directory beside the destination. The destination
appears only after every check passed, by an atomic rename that refuses to replace
anything (`files.publish_directory`): an output path that already exists, or that some
other process creates while the import runs, is never overwritten, and a failed import
leaves nothing behind.
"""

import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..files import file_hash, publish_directory, read_json, tree_hash, write_json
from ..setup import identifier
from . import skeleton
from .interhuman import (
    ALLOWED_GLOBALS,
    IMPORTER_FPS,
    PERSONS,
    InterHumanClip,
    MotionImportError,
    restricted_load,
    validate_interhuman,
    write_person_npz,
)
from .receipt import (
    BLENDER_LOG_NAME,
    EXTRACTED_NAME,
    INPUTS_DIRECTORY,
    JOINT_MOTION_NAME,
    RECEIPT_NAME,
    RECEIPT_SCHEMA,
    SOURCE_MODEL_NAME,
)

type Array = NDArray[np.float64]

JOINT_MOTION_SCHEMA = "interactionbench.joint-motion.v1"
DEFAULT_ADDON_MODULES = ("bl_ext.user_default.smplx_blender_addon", "smplx_blender_addon")
BODY_PREFIXES = ("p1_", "p2_")
BLENDER_SCRIPT = Path(__file__).with_name("blender_extract.py")
JOB_PROTOCOL = 1
# Standard macOS install locations, searched after PATH.
MAC_BLENDER_LOCATIONS: tuple[Path, ...] = (
    Path("/Applications/Blender.app/Contents/MacOS/Blender"),
    Path.home() / "Applications" / "Blender.app" / "Contents" / "MacOS" / "Blender",
)
_LOG_TAIL = 4000


@dataclass(frozen=True)
class Extracted:
    """Paired Blender bone transforms, persons in source order."""

    rest_positions: Array  # (persons, 22, 3)
    rest_quaternions: Array  # (persons, 22, 4) wxyz
    positions: Array  # (frames, persons, 22, 3)
    quaternions: Array  # (frames, persons, 22, 4) wxyz
    first_blender_frame: int


@dataclass(frozen=True)
class Conversion:
    joint_motion: dict[str, Any]
    source_xml: str
    transforms: dict[str, Any]


@dataclass(frozen=True)
class ImportResult:
    directory: Path
    receipt: Path
    joint_motion: Path
    source_model: Path


# ---------------------------------------------------------------------------
# Blender
# ---------------------------------------------------------------------------


def find_blender(explicit: Path | str | None = None) -> Path:
    """An explicit executable, else ``blender`` on PATH, else the standard macOS app."""
    if explicit is not None:
        path = Path(explicit).expanduser()
        if not path.is_file() or not os.access(path, os.X_OK):
            raise MotionImportError(f"Blender executable not found or not executable: {path}")
        return path
    found = shutil.which("blender")
    if found is not None:
        return Path(found)
    if sys.platform == "darwin":
        for candidate in MAC_BLENDER_LOCATIONS:
            if candidate.is_file() and os.access(candidate, os.X_OK):
                return candidate
    raise MotionImportError(
        "Blender was not found. Install Blender from https://www.blender.org/download/ and "
        "pass --blender PATH, or put a `blender` command on PATH."
    )


def blender_version(executable: Path) -> str:
    try:
        completed = subprocess.run(
            [str(executable), "--version"],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise MotionImportError(f"Cannot run {executable} --version: {error}") from error
    lines = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
    if completed.returncode != 0 or not lines:
        raise MotionImportError(
            f"{executable} --version failed (exit {completed.returncode}): "
            f"{completed.stderr[-_LOG_TAIL:]}"
        )
    return lines[0]


def _run_blender(
    executable: Path, job: dict[str, Any], job_path: Path, log: Path, timeout_s: float
) -> None:
    job_path.write_text(json.dumps(job, indent=2), encoding="utf-8")
    command = [
        str(executable),
        "--background",
        "--factory-startup",
        "--python-exit-code",
        "1",
        "--python",
        str(BLENDER_SCRIPT),
        "--",
        "--job",
        str(job_path),
    ]
    try:
        completed = subprocess.run(
            command, capture_output=True, text=True, timeout=timeout_s, check=False
        )
    except subprocess.TimeoutExpired as error:
        raise MotionImportError(f"Blender extraction timed out after {timeout_s:g} s") from error
    except OSError as error:
        raise MotionImportError(f"Cannot start Blender: {error}") from error
    text = completed.stdout + ("\n--- stderr ---\n" + completed.stderr if completed.stderr else "")
    log.write_text(text, encoding="utf-8")
    if completed.returncode != 0:
        raise MotionImportError(
            f"Blender extraction failed (exit {completed.returncode}). Log tail:\n"
            f"{text[-_LOG_TAIL:]}"
        )


def _read_report(path: Path, frames: int) -> dict[str, Any]:
    if not path.is_file():
        raise MotionImportError("Blender finished without writing its extraction report")
    report = read_json(path)
    if (
        not isinstance(report, dict)
        or report.get("protocol") != JOB_PROTOCOL
        or report.get("status") != "ok"
        or report.get("frames") != frames
    ):
        raise MotionImportError("Blender extraction report does not confirm a complete export")
    for key in ("blender", "addon", "persons", "import_settings"):
        if key not in report:
            raise MotionImportError(f"Blender extraction report lacks {key!r}")
    persons = report["persons"]
    if (
        not isinstance(persons, list)
        or len(persons) != len(PERSONS)
        or not all(isinstance(person, dict) for person in persons)
        or not all(isinstance(report[key], dict) for key in ("blender", "addon"))
    ):
        raise MotionImportError("Blender extraction report must describe both persons")
    return report


def _unit(values: Array, label: str) -> Array:
    norms = np.linalg.norm(values, axis=-1)
    if not np.allclose(norms, 1.0, rtol=0, atol=1e-4):
        raise MotionImportError(f"{label} are not unit quaternions")
    return skeleton.qnormalize(values)


def read_extracted(path: Path, frames: int) -> Extracted:
    """Load the Blender output and check names, hierarchy, shapes and values."""
    persons = len(PERSONS)
    shapes = {
        "rest_positions": (persons, skeleton.N_BONES, 3),
        "rest_quaternions": (persons, skeleton.N_BONES, 4),
        "positions": (frames, persons, skeleton.N_BONES, 3),
        "quaternions": (frames, persons, skeleton.N_BONES, 4),
    }
    expected = {*shapes, "bone_names", "parents", "frames", "first_blender_frame"}
    try:
        with np.load(path, allow_pickle=False) as archive:
            if set(archive.files) != expected:
                raise MotionImportError(
                    f"Extracted motion has arrays {sorted(archive.files)}; "
                    f"expected {sorted(expected)}"
                )
            names = tuple(str(name) for name in archive["bone_names"])
            parents = tuple(int(parent) for parent in archive["parents"])
            count = int(archive["frames"])
            first = int(archive["first_blender_frame"])
            arrays = {key: np.array(archive[key], dtype=np.float64) for key in shapes}
    except (OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile) as error:
        raise MotionImportError(f"Cannot read extracted motion: {error}") from error
    if names != skeleton.BONE_NAMES or parents != skeleton.PARENTS:
        raise MotionImportError("Extracted motion does not use the SMPL body hierarchy")
    if count != frames:
        raise MotionImportError(f"Extracted motion has {count} frames; the source has {frames}")
    for key, shape in shapes.items():
        if arrays[key].shape != shape:
            raise MotionImportError(f"Extracted {key}: expected {shape}, got {arrays[key].shape}")
        if not np.isfinite(arrays[key]).all():
            raise MotionImportError(f"Extracted {key} contains non-finite values")
    return Extracted(
        arrays["rest_positions"],
        _unit(arrays["rest_quaternions"], "Extracted rest rotations"),
        arrays["positions"],
        _unit(arrays["quaternions"], "Extracted pose rotations"),
        first,
    )


# ---------------------------------------------------------------------------
# Conversion
# ---------------------------------------------------------------------------


def validate_joint_motion(document: Any, actor_ids: Sequence[str]) -> None:
    """Apply the structural rules that both the GMR and OmniRetarget readers enforce."""
    if not isinstance(document, dict) or set(document) != {"schema", "times_ns", "actors"}:
        raise MotionImportError("Joint motion must have exactly schema, times_ns and actors")
    if document["schema"] != JOINT_MOTION_SCHEMA:
        raise MotionImportError(f"Joint motion schema must be {JOINT_MOTION_SCHEMA}")
    times = document["times_ns"]
    if (
        not isinstance(times, list)
        or not times
        or any(type(t) is not int for t in times)
        or times[0] != 0
        or any(a >= b for a, b in zip(times, times[1:], strict=False))
    ):
        raise MotionImportError("Joint motion timestamps must be integers from 0, increasing")
    actors = document["actors"]
    if not isinstance(actors, dict) or set(actors) != set(actor_ids):
        raise MotionImportError("Joint motion actors do not match the requested actor IDs")
    for actor, track in actors.items():
        if not isinstance(track, dict) or set(track) != {"joints", "positions", "rotations_wxyz"}:
            raise MotionImportError(f"Joint motion for {actor} has unexpected fields")
        if tuple(track["joints"]) != skeleton.BONE_NAMES:
            raise MotionImportError(f"Joint motion for {actor} does not list the 22 SMPL joints")
        positions = np.asarray(track["positions"], dtype=np.float64)
        rotations = np.asarray(track["rotations_wxyz"], dtype=np.float64)
        if positions.shape != (len(times), skeleton.N_BONES, 3) or rotations.shape != (
            len(times),
            skeleton.N_BONES,
            4,
        ):
            raise MotionImportError(f"Joint motion for {actor} has the wrong shape")
        if not np.isfinite(positions).all() or not np.allclose(
            np.linalg.norm(rotations, axis=-1), 1.0, rtol=0, atol=1e-6
        ):
            raise MotionImportError(f"Joint motion for {actor} is non-finite or non-unit")


def convert(
    clip: InterHumanClip,
    extracted: Extracted,
    actor_ids: Sequence[str] = PERSONS,
    *,
    fk_tolerance_m: float = 1e-3,
    prefixes: tuple[str, ...] = BODY_PREFIXES,
) -> Conversion:
    """Turn extracted bone transforms into joint motion and the paired source model."""
    if not math.isfinite(fk_tolerance_m) or fk_tolerance_m <= 0:
        raise MotionImportError("The FK tolerance must be a positive number of metres")
    try:
        rest_check = skeleton.check_rest_convention(extracted.rest_positions)
    except ValueError as error:
        raise MotionImportError(str(error)) from error
    offsets = skeleton.body_offsets(extracted.rest_positions)
    deltas = skeleton.world_deltas(extracted.quaternions, extracted.rest_quaternions)
    fk = skeleton.forward_kinematics(offsets, extracted.positions[:, :, skeleton.ROOT], deltas)
    errors = np.linalg.norm(fk - extracted.positions, axis=-1)
    fk_max = float(errors.max())
    if fk_max > fk_tolerance_m:
        frame, person, bone = (int(i) for i in np.unravel_index(int(errors.argmax()), errors.shape))
        raise MotionImportError(
            f"Forward kinematics of the primitive model misses the Blender heads by "
            f"{fk_max:.4g} m (frame {frame}, person {person + 1}, "
            f"{skeleton.BONE_NAMES[bone]}); tolerance {fk_tolerance_m:g} m"
        )
    floor_offset = -skeleton.lowest_geom_point(offsets, fk[0], deltas[0])
    positions = fk.copy()
    positions[..., 2] += floor_offset
    rotations = skeleton.export_rotations(deltas)
    xml = skeleton.build_source_xml(extracted.rest_positions, prefixes)
    try:
        mujoco_report = skeleton.mujoco_check(xml, prefixes, positions, deltas)
    except ImportError as error:
        raise MotionImportError(
            "The import checks the source model with MuJoCo; install "
            f"interactionbench[simulation]: {error}"
        ) from error
    except ValueError as error:
        raise MotionImportError(str(error)) from error
    times = clip.times_ns()
    document = {
        "schema": JOINT_MOTION_SCHEMA,
        "times_ns": times,
        "actors": {
            actor: {
                "joints": list(skeleton.BONE_NAMES),
                "positions": positions[:, person].tolist(),
                "rotations_wxyz": rotations[:, person].tolist(),
            }
            for person, actor in enumerate(actor_ids)
        },
    }
    validate_joint_motion(document, actor_ids)
    rest_frame = np.array(skeleton.REST_FRAME_WXYZ)
    transforms = {
        "world_frame": "right-handed, Z up, metres; the Blender scene built by the add-on",
        "source_interpretation": (
            "trans and root_orient imported by the SMPL-X add-on in AMASS mode, which treats "
            "them as Z-up world values; pose_body drives SMPL joints 1-21"
        ),
        "placement": (
            "both persons keep their recorded translations in one shared frame; no "
            "recentring and no per-person offset"
        ),
        "floor_offset_z_m": floor_offset,
        "floor_rule": (
            "one shared vertical shift, added to every exported position of both persons, "
            "that puts the lowest primitive geom of either person at frame 0 on z = 0"
        ),
        "joint_positions": "bone heads, reproduced by forward kinematics of source-model.xml",
        "joint_rotations_wxyz": (
            "D * Rx(+90 deg) with world delta D = q_pose * inv(q_rest); equals Rx(+90 deg) "
            "at rest, the SMPL body frame in the Z-up world expected by GMR"
        ),
        "rest_frame_rotation_wxyz": list(skeleton.REST_FRAME_WXYZ),
        "gmr_rest_rotation_x_deg": 0,
        "source_model": {
            "file": SOURCE_MODEL_NAME,
            "body_prefixes": dict(zip(actor_ids, prefixes, strict=True)),
            "rest_pose": "qpos0 is the extracted rest skeleton of each person",
            "body_offsets": "child rest head minus parent rest head, identity body frames",
            "purpose": (
                "stature measurement and kinematic checks during preparation; primitive "
                "capsules and spheres, not a physically realistic human model"
            ),
        },
        "rest_convention_check": rest_check,
        "rest_rotation_deviation_from_rx90_rad": [
            float(np.max(skeleton.qangle(person, rest_frame[None])))
            for person in extracted.rest_quaternions
        ],
        "fk_check": {
            "reference": "Blender world bone heads",
            "max_error_m": fk_max,
            "rms_error_m": float(np.sqrt(np.mean(errors**2))),
            "tolerance_m": fk_tolerance_m,
            "passed": True,
        },
        "mujoco_check": mujoco_report,
        "first_frame_pelvis_m": {
            actor: positions[0, person, skeleton.ROOT].tolist()
            for person, actor in enumerate(actor_ids)
        },
    }
    return Conversion(document, xml, transforms)


# ---------------------------------------------------------------------------
# Receipt
# ---------------------------------------------------------------------------


def _name_tokens(observed: dict[str, Any]) -> set[str]:
    text = f"{observed.get('mesh_name', '')} {observed.get('armature_name', '')}".lower()
    return set("".join(ch if ch.isalnum() else " " for ch in text).split())


def _body_status(betas: Array, gender: str, observed: dict[str, Any]) -> dict[str, Any]:
    values = observed.get("shape_key_values")
    applied = np.zeros(len(betas))
    if isinstance(values, list) and values:
        head = np.asarray(values[: len(betas)], dtype=np.float64)
        applied[: len(head)] = head
    if not observed.get("shape_key_count"):
        shape = "add-on body has no shape keys; source betas not applied"
    elif np.allclose(applied, betas, atol=1e-4):
        shape = "source betas copied onto the add-on's body shape keys"
    elif np.allclose(applied, 0.0):
        shape = "source betas not applied; template body shape"
    else:
        shape = "add-on shape keys differ from the source betas"
    tokens = _name_tokens(observed)
    named = [g for g in ("neutral", "male", "female") if g in tokens]
    if named == [gender]:
        gender_status = f"add-on object names indicate the source gender ({gender})"
    elif named:
        gender_status = f"add-on object names indicate {named}, source gender is {gender}"
    else:
        gender_status = "add-on object names do not indicate a gender; not verified"
    return {"shape": shape, "gender": gender_status, "observed": observed}


def _outputs(directory: Path) -> dict[str, dict[str, Any]]:
    return {
        path.relative_to(directory).as_posix(): {
            "sha256": file_hash(path),
            "bytes": path.stat().st_size,
        }
        for path in sorted(directory.rglob("*"))
        if path.is_file() and path.name != RECEIPT_NAME
    }


def converter_identity() -> dict[str, Any]:
    root = Path(__file__).resolve().parent
    try:
        release = version("interactionbench")
    except PackageNotFoundError:
        release = None
    return {
        "package": "interactionbench",
        "version": release,
        "module": "interactionbench.motion_import",
        "files_sha256": {path.name: file_hash(path) for path in sorted(root.glob("*.py"))},
        "source_sha256": tree_hash(root, (".py",)),
    }


def _receipt(
    *,
    source: Path,
    source_sha256: str,
    source_bytes: int,
    clip: InterHumanClip,
    actor_ids: Sequence[str],
    executable: Path,
    executable_sha256: str,
    version_line: str,
    report: dict[str, Any],
    conversion: Conversion,
    staging: Path,
) -> dict[str, Any]:
    times = clip.times_ns()
    actors: dict[str, Any] = {}
    for index, (actor, person) in enumerate(zip(actor_ids, clip.persons, strict=True)):
        actors[actor] = {
            "source_key": person.key,
            "body_prefix": BODY_PREFIXES[index],
            "source_gender": person.gender,
            "source_betas": person.betas.tolist(),
            "input": f"{INPUTS_DIRECTORY}/{person.key}.npz",
            "blender_body": _body_status(person.betas, person.gender, report["persons"][index]),
        }
    return {
        "schema": RECEIPT_SCHEMA,
        "status": "complete",
        "format": "interhuman-paired-pkl",
        "source": {
            "name": source.name,
            "sha256": source_sha256,
            "bytes": source_bytes,
            "unchanged_during_import": True,
            "loader": {
                "method": "restricted unpickler",
                "allowed_globals": sorted(f"{m}.{n}" for m, n in ALLOWED_GLOBALS),
            },
        },
        "timing": {
            "frames": clip.frames,
            "source_fps": clip.fps,
            "times_ns_rule": "round(frame * 1e9 / source_fps)",
            "first_time_ns": times[0],
            "last_time_ns": times[-1],
            "duration_s": times[-1] / 1e9,
            "importer_fps": IMPORTER_FPS,
            "importer_fps_note": (
                "declared in the per-person NPZ files and requested from the add-on so it keys "
                "one Blender frame per source frame; the clip is not resampled and timestamps "
                "use the source rate"
            ),
            "first_blender_frame": report.get("first_blender_frame"),
            "resampled": False,
        },
        "actors": actors,
        "hands": {
            "recorded": False,
            "policy": (
                "the source has no finger channels; the SMPL+H finger poses in the add-on "
                "input are zero with a flat hand reference, and no hand or finger joint is "
                "exported"
            ),
        },
        "body_model": {
            "addon_body": sorted(
                {str(person.get("body_model", "unknown")) for person in report["persons"]}
            ),
            "skeleton_source": "rest bone heads of the imported Blender rigs",
            "limitations": [
                "InterHuman supplies SMPL+H shape coefficients. Geometry comes from the "
                "installed add-on's body model. Source beta values "
                "on shape keys do not independently establish equality with the dataset's "
                "original body geometry; different model families have different shape spaces.",
                "See actors.*.blender_body for what the add-on actually applied.",
            ],
        },
        "transforms": conversion.transforms,
        "blender": {
            "executable_name": executable.name,
            "executable_sha256": executable_sha256,
            "version_output": version_line,
            **report["blender"],
            "import_settings": report["import_settings"],
            "extraction_script_sha256": file_hash(BLENDER_SCRIPT),
        },
        "addon": report["addon"],
        "converter": converter_identity(),
        "outputs": _outputs(staging),
        "limitations": [
            "Hands and fingers are not recorded in the source and are not exported.",
            "The source model is a primitive preparation model, not a physical human.",
            "Body shape follows the installed add-on's body model; see body_model.",
            "Retargeters solve each person independently; contact is not a constraint.",
        ],
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def _actors(actor_ids: Sequence[str]) -> tuple[str, ...]:
    ids = tuple(identifier(actor, "actor ID") for actor in actor_ids)
    if len(ids) != len(PERSONS) or len(set(ids)) != len(ids):
        raise MotionImportError("Give two distinct actor IDs")
    return ids


def import_interhuman(
    source: Path | str,
    output: Path | str,
    *,
    blender: Path | str | None = None,
    addon_modules: Sequence[str] = DEFAULT_ADDON_MODULES,
    actor_ids: Sequence[str] = PERSONS,
    fk_tolerance_m: float = 1e-3,
    timeout_s: float = 3600.0,
    progress: Callable[[str], None] | None = None,
) -> ImportResult:
    """Convert a raw paired InterHuman PKL into a new output directory.

    ``output`` must not exist. ``source`` is only read, and its hash is checked again
    before publishing. Raises :class:`MotionImportError` on any failed check.
    """

    def say(message: str) -> None:
        (progress or (lambda text: print(text, file=sys.stderr)))(message)

    source = Path(source)
    output = Path(output).absolute()
    actors = _actors(actor_ids)
    if not addon_modules or any(not isinstance(m, str) or not m for m in addon_modules):
        raise MotionImportError("Give at least one SMPL-X add-on module name")
    if not math.isfinite(timeout_s) or timeout_s <= 0:
        raise MotionImportError("The Blender timeout must be a positive number of seconds")
    if not source.is_file():
        raise MotionImportError(f"Source PKL not found: {source}")
    if output.exists() or output.is_symlink():
        raise MotionImportError(f"Refusing to overwrite existing output {output}")

    say(f"Validating {source.name}")
    data = source.read_bytes()
    source_sha256 = hashlib.sha256(data).hexdigest()
    clip = validate_interhuman(restricted_load(data))
    say(f"  {clip.frames} frames at {clip.fps:g} Hz, two persons")
    executable = find_blender(blender)
    version_line = blender_version(executable)
    say(f"Using {version_line} ({executable})")

    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.partial-", dir=output.parent))
    try:
        inputs = staging / INPUTS_DIRECTORY
        inputs.mkdir()
        for person in clip.persons:
            write_person_npz(inputs / f"{person.key}.npz", clip, person)
        with tempfile.TemporaryDirectory(prefix="interactionbench-blender-") as scratch:
            report_path = Path(scratch) / "report.json"
            job = {
                "protocol": JOB_PROTOCOL,
                "person_npz": [str(inputs / f"{p.key}.npz") for p in clip.persons],
                "frames": clip.frames,
                "importer_fps": IMPORTER_FPS,
                "addon_modules": list(addon_modules),
                "output_npz": str(staging / EXTRACTED_NAME),
                "report_json": str(report_path),
            }
            say("Extracting skeletons in Blender")
            _run_blender(
                executable, job, Path(scratch) / "job.json", staging / BLENDER_LOG_NAME, timeout_s
            )
            report = _read_report(report_path, clip.frames)
        extracted = read_extracted(staging / EXTRACTED_NAME, clip.frames)
        say("Converting and checking kinematics")
        conversion = convert(clip, extracted, actors, fk_tolerance_m=fk_tolerance_m)
        write_json(staging / JOINT_MOTION_NAME, conversion.joint_motion)
        with (staging / SOURCE_MODEL_NAME).open("x", encoding="utf-8") as stream:
            stream.write(conversion.source_xml)
        validate_joint_motion(read_json(staging / JOINT_MOTION_NAME), actors)
        if file_hash(source) != source_sha256:
            raise MotionImportError(f"{source} changed while it was being imported")
        receipt = _receipt(
            source=source,
            source_sha256=source_sha256,
            source_bytes=len(data),
            clip=clip,
            actor_ids=actors,
            executable=executable,
            executable_sha256=file_hash(executable),
            version_line=version_line,
            report=report,
            conversion=conversion,
            staging=staging,
        )
        (staging / RECEIPT_NAME).write_text(
            json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        try:
            publish_directory(staging, output)
        except FileExistsError as error:
            raise MotionImportError(
                f"Refusing to overwrite {output}, which appeared meanwhile"
            ) from error
        except OSError as error:
            raise MotionImportError(f"Cannot publish {output}: {error}") from error
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    say(f"Wrote {output}")
    return ImportResult(
        output, output / RECEIPT_NAME, output / JOINT_MOTION_NAME, output / SOURCE_MODEL_NAME
    )
