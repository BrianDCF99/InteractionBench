"""Blender-side skeleton extraction for ``interactionbench import-motion``.

The importer runs this file inside Blender; it is not meant to be run by hand::

    blender --background --python-exit-code 1 --python blender_extract.py -- --job JOB.json

It imports each person with the user's installed SMPL-X Blender add-on and records the
world head position and world orientation of the 22 SMPL body bones on every keyed
frame. It never saves preferences or a .blend file, applies no centring, foot locking or
other pose corrections, and leaves the add-on's own assets untouched.

The job document names the per-person NPZ files, the expected frame count, the rate both
NPZ files declare to the add-on, the candidate add-on module names and the two output
paths. The script writes an ``.npz`` with the arrays and a JSON report identifying
Blender, the add-on and its model files, and what the add-on actually applied.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import traceback
from pathlib import Path
from typing import Any

import numpy as np

PROTOCOL = 1
BONE_NAMES = (
    "pelvis",
    "left_hip",
    "right_hip",
    "spine1",
    "left_knee",
    "right_knee",
    "spine2",
    "left_ankle",
    "right_ankle",
    "spine3",
    "left_foot",
    "right_foot",
    "neck",
    "left_collar",
    "right_collar",
    "head",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
)
PARENTS = (-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19)
MODEL_SUFFIXES = (".blend", ".npz", ".pkl", ".npy")


def _arguments() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(prog="blender_extract")
    parser.add_argument("--job", required=True, type=Path)
    return parser.parse_args(argv)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _text(value: Any) -> str:
    return value.decode("utf-8", "replace") if isinstance(value, bytes) else str(value)


def _enable_addon(candidates: list[str]) -> tuple[str, Any]:
    import addon_utils
    import bpy

    attempts = []
    for name in candidates:
        try:
            module = addon_utils.enable(name, default_set=False, persistent=False)
        except Exception as error:  # Blender reports add-on failures in many ways
            attempts.append(f"{name}: {error}")
            continue
        if module is not None and hasattr(bpy.context.window_manager, "smplx_tool"):
            return name, module
        attempts.append(f"{name}: not installed, or it did not register the SMPL-X tools")
    raise RuntimeError(
        "The SMPL-X Blender add-on is not available in this Blender. Download it from "
        "https://smpl-x.is.tue.mpg.de (registration and license acceptance required), "
        "install it in Blender, or name its module with --addon-module. Tried: "
        + "; ".join(attempts)
    )


def _addon_version(module: Any, root: Path) -> Any:
    info = getattr(module, "bl_info", None)
    if isinstance(info, dict) and "version" in info:
        return list(info["version"])
    manifest = root / "blender_manifest.toml"
    if manifest.is_file():
        match = re.search(r'^version\s*=\s*"([^"]+)"', manifest.read_text(), re.MULTILINE)
        if match:
            return match.group(1)
    return None


def _addon_identity(name: str, module: Any) -> dict[str, Any]:
    location = getattr(module, "__file__", None)
    if not location:
        raise RuntimeError(f"Cannot locate the files of add-on module {name}")
    root = Path(location).resolve().parent
    files = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc":
            files[path.relative_to(root).as_posix()] = _sha256(path)
    models = [item for item in files if item.lower().endswith(MODEL_SUFFIXES)]
    if not any(item.lower().endswith(".blend") for item in models):
        raise RuntimeError(
            f"The SMPL-X add-on {name} has no body model (.blend) files. Install the full "
            "add-on download from https://smpl-x.is.tue.mpg.de, which includes the licensed "
            "model data."
        )
    return {
        "module": name,
        "version": _addon_version(module, root),
        "directory_name": root.name,
        "files_sha256": files,
        "model_files": models,
    }


def _clear_scene() -> None:
    import bpy

    for item in list(bpy.data.objects):
        bpy.data.objects.remove(item, do_unlink=True)
    for action in list(bpy.data.actions):
        if action.users == 0:
            bpy.data.actions.remove(action)
    bpy.context.view_layer.update()


def _import_person(path: str, index: int, rate: int) -> tuple[Any, dict[str, Any]]:
    import bpy

    for item in bpy.context.view_layer.objects:
        item.select_set(False)
    try:
        result = bpy.ops.object.smplx_add_animation(
            filepath=path,
            anim_format="AMASS",
            rest_position="SMPL-X",
            hand_reference="FLAT",
            target_framerate=rate,
            keyframe_corrective_pose_weights=False,
        )
    except (RuntimeError, TypeError, AttributeError) as error:
        raise RuntimeError(f"SMPL-X add-on could not import person {index}: {error}") from error
    if result != {"FINISHED"}:
        raise RuntimeError(f"SMPL-X add-on import of person {index} returned {result}")
    mesh = bpy.context.view_layer.objects.active
    if mesh is None or mesh.type != "MESH" or mesh.parent is None:
        raise RuntimeError(f"SMPL-X add-on did not leave person {index}'s body selected")
    rig = mesh.parent
    if rig.type != "ARMATURE":
        raise RuntimeError(f"Person {index}'s body is not parented to an armature")
    shapes: dict[str, float] = {}
    keys = mesh.data.shape_keys
    if keys is not None:
        for block in keys.key_blocks:
            if re.fullmatch(r"Shape\d+", block.name):
                shapes[block.name] = float(block.value)
    ordered = [shapes[name] for name in sorted(shapes)]
    observed = {
        "mesh_name": mesh.name,
        "armature_name": rig.name,
        "body_model": str(getattr(bpy.context.window_manager.smplx_tool, "body_model", "unknown")),
        "shape_key_count": len(ordered),
        "shape_key_values": ordered[:16],
        "nonzero_shape_keys_beyond_16": sum(1 for value in ordered[16:] if value != 0.0),
    }
    mesh.name = f"interactionbench_person_{index}_body"
    rig.name = f"interactionbench_person_{index}_rig"
    return rig, observed


def _keyed_range(rig: Any, frames: int) -> int:
    data = rig.animation_data
    action = data.action if data is not None else None
    if action is None:
        raise RuntimeError(f"{rig.name} has no animation after import")
    start, end = (int(round(value)) for value in action.frame_range)
    count = end - start + 1
    if count != frames and not (frames == 1 and count <= 2):
        raise RuntimeError(
            f"{rig.name} is keyed on {count} frames ({start}..{end}); expected {frames}. "
            "The add-on resampled the motion or dropped frames."
        )
    return start


def _parents(rig: Any) -> list[int]:
    bones = {bone.name: bone for bone in rig.data.bones}
    parents = []
    for name in BONE_NAMES:
        if name not in bones:
            raise RuntimeError(f"{rig.name} lacks bone {name}")
        parent = bones[name].parent
        known = parent is not None and parent.name in BONE_NAMES
        parents.append(BONE_NAMES.index(parent.name) if known else -1)
    return parents


def _frame_of(rig: Any) -> np.ndarray:
    _, rotation, scale = rig.matrix_world.decompose()
    return np.array([rotation.w, rotation.x, rotation.y, rotation.z, *scale], dtype=np.float64)


def _rest(rig: Any) -> tuple[np.ndarray, np.ndarray]:
    world = rig.matrix_world
    bones = {bone.name: bone for bone in rig.data.bones}
    positions = np.zeros((len(BONE_NAMES), 3))
    rotations = np.zeros((len(BONE_NAMES), 4))
    for index, name in enumerate(BONE_NAMES):
        bone = bones[name]
        positions[index] = list(world @ bone.head_local)
        _, rotation, _ = (world @ bone.matrix_local).decompose()
        rotations[index] = [rotation.w, rotation.x, rotation.y, rotation.z]
    return positions, rotations


def _extract(
    rigs: list[Any], start: int, frames: int, frame0: list[np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    import bpy

    scene = bpy.context.scene
    positions = np.zeros((frames, len(rigs), len(BONE_NAMES), 3))
    rotations = np.zeros((frames, len(rigs), len(BONE_NAMES), 4))
    for row, frame in enumerate(range(start, start + frames)):
        scene.frame_set(frame)
        for person, rig in enumerate(rigs):
            if not np.allclose(_frame_of(rig), frame0[person], atol=1e-6):
                raise RuntimeError(
                    f"{rig.name}'s object rotation or scale changes at frame {frame}; "
                    "rest offsets would not be valid"
                )
            world = rig.matrix_world
            pose = rig.pose.bones
            for index, name in enumerate(BONE_NAMES):
                bone = pose[name]
                positions[row, person, index] = list(world @ bone.head)
                _, rotation, _ = (world @ bone.matrix).decompose()
                rotations[row, person, index] = [rotation.w, rotation.x, rotation.y, rotation.z]
    return positions, rotations


def run(job: dict[str, Any]) -> None:
    import bpy

    if job.get("protocol") != PROTOCOL:
        raise RuntimeError(f"Unsupported job protocol {job.get('protocol')!r}")
    frames = int(job["frames"])
    rate = int(job["importer_fps"])
    name, module = _enable_addon(list(job["addon_modules"]))
    addon = _addon_identity(name, module)
    _clear_scene()
    rigs: list[Any] = []
    observed: list[dict[str, Any]] = []
    for index, path in enumerate(job["person_npz"], start=1):
        rig, seen = _import_person(path, index, rate)
        rigs.append(rig)
        observed.append(seen)
    starts = [_keyed_range(rig, frames) for rig in rigs]
    if len(set(starts)) != 1:
        raise RuntimeError(f"Persons start on different frames: {starts}")
    for rig in rigs:
        if tuple(_parents(rig)) != PARENTS:
            raise RuntimeError(f"{rig.name} does not have the SMPL body hierarchy")
    scene = bpy.context.scene
    scene.frame_set(starts[0])
    frame0 = [_frame_of(rig) for rig in rigs]
    rest = [_rest(rig) for rig in rigs]
    positions, rotations = _extract(rigs, starts[0], frames, frame0)
    for label, values in (("rest", np.stack([r[1] for r in rest])), ("pose", rotations)):
        if not np.isfinite(values).all() or not np.allclose(
            np.linalg.norm(values, axis=-1), 1.0, atol=1e-4
        ):
            raise RuntimeError(f"Non-unit or non-finite {label} rotations from Blender")
    output = Path(job["output_npz"])
    with output.open("xb") as stream:
        np.savez(
            stream,
            bone_names=np.array(BONE_NAMES),
            parents=np.array(PARENTS, dtype=np.int64),
            rest_positions=np.stack([r[0] for r in rest]),
            rest_quaternions=np.stack([r[1] for r in rest]),
            positions=positions,
            quaternions=rotations,
            frames=np.array(frames, dtype=np.int64),
            first_blender_frame=np.array(starts[0], dtype=np.int64),
        )
    report = {
        "protocol": PROTOCOL,
        "status": "ok",
        "blender": {
            "version": _text(bpy.app.version_string),
            "build_hash": _text(getattr(bpy.app, "build_hash", "")),
            "build_date": _text(getattr(bpy.app, "build_date", "")),
            "build_platform": _text(getattr(bpy.app, "build_platform", "")),
            "python": sys.version.split()[0],
            "numpy": np.__version__,
        },
        "addon": addon,
        "import_settings": {
            "operator": "object.smplx_add_animation",
            "anim_format": "AMASS",
            "rest_position": "SMPL-X",
            "hand_reference": "FLAT",
            "target_framerate": rate,
            "keyframe_corrective_pose_weights": False,
        },
        "first_blender_frame": starts[0],
        "frames": frames,
        "persons": [
            {**seen, "object_rotation_wxyz_scale": frame.tolist()}
            for seen, frame in zip(observed, frame0, strict=True)
        ],
    }
    with Path(job["report_json"]).open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, sort_keys=True)


def main() -> None:
    arguments = _arguments()
    job = json.loads(arguments.job.read_text(encoding="utf-8"))
    try:
        run(job)
    except Exception:
        traceback.print_exc()
        print("interactionbench: Blender extraction failed", file=sys.stderr)
        raise


if __name__ == "__main__":
    main()
