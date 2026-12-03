"""Write the retargeting and tracking setups for an imported motion.

These are convenience recipes. The generated ``retarget.json`` selects GMR or
OmniRetarget for the imported joint motion and ``setup.json`` tracks the prepared
``reference.json`` with a controller. The controller is any registered controller name
with its own settings; the default is the built-in PD controller with ``kp`` and ``kd``.
Retargeting does not depend on the controller choice, so one prepared reference can be
tracked by several controllers. Both actors use one target model that the user stages
first with the retargeter's own instructions. Whether the controller is installed and
accepts the model, reference and timestep is checked when the setup runs.
"""

import math
import shutil
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ..files import asset_path, file_hash, json_object, read_json, write_json
from ..setup import SETUP_SCHEMA, grouping_name, plugin_spec
from .interhuman import MotionImportError
from .receipt import JOINT_MOTION_NAME, RECEIPT_NAME, SOURCE_MODEL_NAME, read_receipt

RETARGETERS = ("gmr", "omni")
SOURCE_DIRECTORY = "source"
RETARGET_SETUP_NAME = "retarget.json"
TRACKING_SETUP_NAME = "setup.json"
COPIED = (JOINT_MOTION_NAME, SOURCE_MODEL_NAME, RECEIPT_NAME)
DEFAULT_CONTROLLER = "pd"
DEFAULT_PD_GAINS = {"kp": 30.0, "kd": 2.0}


def _gain(label: str, value: object) -> None:
    """Reject a ``kp``/``kd`` argument that is not a finite nonnegative int or float.

    ``bool`` is an ``int`` subclass and is rejected explicitly. Integers too large for a
    float count as non-finite. Other numeric types (strings, NumPy integers, Decimals,
    arbitrary objects) are rejected rather than coerced, so the written file holds
    exactly the number the caller passed.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MotionImportError(
            f"kp and kd must be finite and nonnegative numbers; {label} is a {type(value).__name__}"
        )
    try:
        finite = math.isfinite(value)
    except OverflowError:
        finite = False
    if not finite or value < 0:
        raise MotionImportError(f"kp and kd must be finite and nonnegative; {label}={value!r:.40}")


def _controller(
    name: str,
    settings: Mapping[str, Any] | None,
    kp: float | None,
    kd: float | None,
) -> dict[str, Any]:
    """The setup's ``controller`` entry, checked against the setup schema.

    ``kp``/``kd`` only fill in the default PD controller's settings. They are never
    added to another controller's settings or merged into explicit settings. Given
    gains are type- and range-checked here, before any output exists; explicit
    ``settings`` are written unchanged and left to the controller plugin to validate.
    """
    gains = {key: value for key, value in (("kp", kp), ("kd", kd)) if value is not None}
    for label, value in gains.items():
        _gain(label, value)
    if name == DEFAULT_CONTROLLER and settings is None:
        settings = {**DEFAULT_PD_GAINS, **gains}
    elif gains:
        raise MotionImportError(
            "kp and kd only set the default pd controller's gains; pass this controller's "
            "settings, including any gains, in controller_settings"
        )
    checked = json_object({} if settings is None else settings, "controller settings")
    plugin = plugin_spec({"name": name, "settings": checked}, "controller")
    return {"name": plugin.name, "settings": plugin.settings}


def _checked_import(imported: Path) -> dict[str, Any]:
    receipt = read_receipt(imported / RECEIPT_NAME)
    for name in (JOINT_MOTION_NAME, SOURCE_MODEL_NAME):
        entry = receipt["outputs"].get(name)
        path = imported / name
        if entry is None or not path.is_file() or file_hash(path) != entry["sha256"]:
            raise MotionImportError(f"{path} is missing or differs from the import receipt")
    actors = receipt.get("actors")
    if not isinstance(actors, dict) or len(actors) != 2:
        raise MotionImportError("The import receipt must name two actors")
    return receipt


def write_retarget_setup(
    imported: Path,
    setup_dir: Path,
    *,
    retargeter: str,
    model: str,
    robot: str = "unitree_g1",
    venv_python: str | None = None,
    holosoma_root: str | None = None,
    timestep_ns: int = 5_000_000,
    kp: float | None = None,
    kd: float | None = None,
    controller: str = DEFAULT_CONTROLLER,
    controller_settings: Mapping[str, Any] | None = None,
    grouping: str | None = None,
) -> tuple[Path, Path]:
    """Copy the imported source files and write ``retarget.json`` and ``setup.json``.

    ``model`` is relative to ``setup_dir`` and must already exist. ``controller`` is any
    registered controller name and ``controller_settings`` its settings object, written
    unchanged. Without settings, the default ``pd`` controller gets ``kp`` (default 30) and
    ``kd`` (default 2), which must be finite nonnegative ``int`` or ``float`` values (not
    ``bool``); ``kp``/``kd`` are rejected for any other combination. ``grouping``
    (``together`` or ``per_actor``) is written only when given, so the Environment default
    applies otherwise. All arguments are checked before anything is written. Nothing
    existing is overwritten. Returns the retargeting and tracking setup paths.
    """
    if retargeter not in RETARGETERS:
        raise MotionImportError(f"retargeter must be one of {RETARGETERS}")
    if type(timestep_ns) is not int or timestep_ns <= 0:
        raise MotionImportError("timestep_ns must be a positive integer")
    controller_entry = _controller(controller, controller_settings, kp, kd)
    if grouping is not None:
        grouping_name(grouping)
    receipt = _checked_import(imported)
    setup_dir.mkdir(parents=True, exist_ok=True)
    root = setup_dir.resolve()
    target = asset_path(root, model, "model")
    if not target.is_file():
        raise MotionImportError(
            f"Stage the target model first: {target} does not exist. See the GMR or "
            "OmniRetarget guide for the G1 model."
        )
    if retargeter == "omni":
        if not venv_python or not holosoma_root:
            raise MotionImportError("OmniRetarget needs venv_python and holosoma_root")
        settings: dict[str, Any] = {
            "venv_python": venv_python,
            "holosoma_root": holosoma_root,
            "source_model": f"{SOURCE_DIRECTORY}/{SOURCE_MODEL_NAME}",
            "actor_prefixes": {
                actor: entry["body_prefix"] for actor, entry in receipt["actors"].items()
            },
        }
    else:
        settings = {"robot": robot}
    paths = {name: root / name for name in (RETARGET_SETUP_NAME, TRACKING_SETUP_NAME)}
    existing = [path for path in (*paths.values(), root / SOURCE_DIRECTORY) if path.exists()]
    if existing:
        raise MotionImportError(f"Refusing to overwrite {', '.join(map(str, existing))}")

    times = read_json(imported / JOINT_MOTION_NAME)["times_ns"]
    ticks = max(1, math.ceil(times[-1] / timestep_ns))
    staging = Path(tempfile.mkdtemp(dir=root, prefix=".source.partial-"))
    try:
        for name in COPIED:
            shutil.copy2(imported / name, staging / name)
            if file_hash(staging / name) != file_hash(imported / name):
                raise MotionImportError(f"Copy of {name} does not match its original")
        staging.rename(root / SOURCE_DIRECTORY)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise

    actors = {actor: {"model": model} for actor in receipt["actors"]}
    common: dict[str, Any] = {
        "schema": SETUP_SCHEMA,
        "actors": actors,
        "source": f"{SOURCE_DIRECTORY}/{JOINT_MOTION_NAME}",
        "controller": controller_entry,
        "simulation": {"timestep_ns": timestep_ns, "ticks": ticks},
    }
    if grouping is not None:
        common["grouping"] = grouping
    write_json(
        paths[RETARGET_SETUP_NAME],
        {**common, "retargeter": {"name": retargeter, "settings": settings}},
    )
    write_json(paths[TRACKING_SETUP_NAME], {**common, "reference": "reference.json"})
    return paths[RETARGET_SETUP_NAME], paths[TRACKING_SETUP_NAME]
