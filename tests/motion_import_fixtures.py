"""Synthetic InterHuman clips and a stand-in Blender for the motion import tests.

Nothing here is licensed data. The skeleton is a hand-written 22-joint rest pose that
follows the SMPL hierarchy, upright in a Z-up world with the left side on +x.

Run as a script, this module imitates the Blender extraction step: it reads the job
document, poses the synthetic skeleton from each person's NPZ with SMPL-style forward
kinematics, and writes the arrays and report the importer expects. The environment
variable ``FAKE_BLENDER_MODE`` selects failure modes.
"""

import json
import math
import os
import pickle
import stat
import sys
from pathlib import Path
from typing import Any

import numpy as np

BONES = (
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
REST = {
    "pelvis": (0.0, 0.0, 0.95),
    "left_hip": (0.09, 0.0, 0.87),
    "right_hip": (-0.09, 0.0, 0.87),
    "spine1": (0.0, 0.0, 1.05),
    "left_knee": (0.10, 0.0, 0.50),
    "right_knee": (-0.10, 0.0, 0.50),
    "spine2": (0.0, 0.0, 1.18),
    "left_ankle": (0.10, 0.02, 0.09),
    "right_ankle": (-0.10, 0.02, 0.09),
    "spine3": (0.0, 0.0, 1.24),
    "left_foot": (0.11, -0.10, 0.03),
    "right_foot": (-0.11, -0.10, 0.03),
    "neck": (0.0, 0.0, 1.45),
    "left_collar": (0.07, 0.0, 1.38),
    "right_collar": (-0.07, 0.0, 1.38),
    "head": (0.0, -0.02, 1.62),
    "left_shoulder": (0.18, 0.0, 1.40),
    "right_shoulder": (-0.18, 0.0, 1.40),
    "left_elbow": (0.45, 0.0, 1.40),
    "right_elbow": (-0.45, 0.0, 1.40),
    "left_wrist": (0.70, 0.0, 1.40),
    "right_wrist": (-0.70, 0.0, 1.40),
}
# Person 2 is 5 % larger, so each person needs its own body offsets.
PERSON_SCALE = (1.0, 1.05)
PERSON2_OFFSET = (1.5, -0.3, 0.0)
RX90 = (math.cos(math.pi / 4), math.sin(math.pi / 4), 0.0, 0.0)


def rest_positions() -> np.ndarray:
    base = np.array([REST[name] for name in BONES], dtype=np.float64)
    return np.stack([base * scale for scale in PERSON_SCALE])


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        axis=-1,
    )


def axis_angle_quat(vector: np.ndarray) -> np.ndarray:
    angle = float(np.linalg.norm(vector))
    if angle < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0])
    axis = vector / angle
    return np.array([math.cos(angle / 2), *(math.sin(angle / 2) * axis)])


def quat_matrix(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def rest_quaternions() -> np.ndarray:
    """Bone rest orientations that differ per bone, like rolled Blender bones."""
    rows = []
    for index in range(len(BONES)):
        roll = axis_angle_quat(np.array([0.0, 0.0, 0.1 * index]))
        rows.append(quat_mul(np.array(RX90), roll))
    single = np.array(rows)
    return np.stack([single, single])


def pose_person(
    rest: np.ndarray, rest_q: np.ndarray, trans: np.ndarray, poses: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """SMPL-style FK: world heads (F, 22, 3) and world bone quaternions (F, 22, 4)."""
    frames = trans.shape[0]
    positions = np.zeros((frames, len(BONES), 3))
    rotations = np.zeros((frames, len(BONES), 4))
    for frame in range(frames):
        world = [np.zeros(4)] * len(BONES)
        for bone, parent in enumerate(PARENTS):
            local = axis_angle_quat(poses[frame, 3 * bone : 3 * bone + 3])
            if parent < 0:
                world[bone] = local
                positions[frame, bone] = rest[bone] + trans[frame]
            else:
                world[bone] = quat_mul(world[parent], local)
                offset = rest[bone] - rest[parent]
                positions[frame, bone] = (
                    positions[frame, parent] + quat_matrix(world[parent]) @ offset
                )
            rotations[frame, bone] = quat_mul(world[bone], rest_q[bone])
    return positions, rotations


def clip_document(
    frames: int = 5, fps: Any = 30.0, *, scalar_types: bool = False
) -> dict[str, Any]:
    """A small valid paired clip. Frame 0 is the rest pose for person 1."""
    t = np.arange(frames, dtype=np.float64)
    trans1 = np.stack([0.01 * t, np.zeros(frames), np.zeros(frames)], axis=1)
    trans2 = trans1 + np.array(PERSON2_OFFSET)
    root1 = np.zeros((frames, 3))
    root1[1:, 2] = math.pi / 2  # person 1 turns 90 degrees left after frame 0
    root2 = np.zeros((frames, 3))
    root2[:, 2] = math.pi  # person 2 faces person 1 throughout
    body1 = np.zeros((frames, 63))
    body2 = np.zeros((frames, 63))
    knee = 3 * (BONES.index("left_knee") - 1)
    elbow = 3 * (BONES.index("right_elbow") - 1)
    body1[1:, knee] = 0.6 * t[1:] / max(frames - 1, 1)
    body2[1:, elbow + 2] = -0.8
    gender: Any = np.str_("female") if scalar_types else "female"
    return {
        "person1": {
            "trans": trans1.astype(np.float32),
            "root_orient": root1.astype(np.float32),
            "pose_body": body1.astype(np.float32),
            "betas": np.linspace(-0.5, 0.5, 10).astype(np.float32),
            "gender": gender,
        },
        "person2": {
            "trans": trans2.astype(np.float32),
            "root_orient": root2.astype(np.float32),
            "pose_body": body2.astype(np.float32),
            "betas": np.zeros(10, dtype=np.float32),
            "gender": "male",
        },
        "mocap_framerate": np.float64(fps) if scalar_types else fps,
        "frames": np.int64(frames) if scalar_types else frames,
    }


def write_pkl(path: Path, document: Any, protocol: int = 4) -> Path:
    path.write_bytes(pickle.dumps(document, protocol=protocol))
    return path


def fake_blender(directory: Path) -> Path:
    """An executable that runs this module with the current interpreter."""
    if os.name == "nt":
        wrapper = directory / "fake-blender.cmd"
        wrapper.write_text(
            f'@"{sys.executable}" "{Path(__file__).resolve()}" %*\n', encoding="utf-8"
        )
    else:
        wrapper = directory / "fake-blender"
        wrapper.write_text(
            f'#!/bin/sh\nexec "{sys.executable}" "{Path(__file__).resolve()}" "$@"\n',
            encoding="utf-8",
        )
    wrapper.chmod(wrapper.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return wrapper


def _fake_main(argv: list[str]) -> int:
    if "--version" in argv:
        print("Blender 0.0.0 (synthetic test stand-in)")
        return 0
    mode = os.environ.get("FAKE_BLENDER_MODE", "ok")
    job = json.loads(Path(argv[argv.index("--job") + 1]).read_text(encoding="utf-8"))
    print(f"fake blender running mode {mode}")
    if mode == "crash":
        print("Traceback: SMPL-X add-on not found", file=sys.stderr)
        return 1
    frames = int(job["frames"])
    rest = rest_positions()
    rest_q = rest_quaternions()
    if mode == "tilted":
        # Rest skeletons lying along +y instead of standing up.
        rest = rest[..., [0, 2, 1]]
    positions, rotations, observed = [], [], []
    for person, path in enumerate(job["person_npz"]):
        with np.load(path, allow_pickle=False) as data:
            if int(data["mocap_framerate"]) != int(job["importer_fps"]):
                return 4
            if np.any(data["poses"][:, 66:]):
                return 5
            p, r = pose_person(rest[person], rest_q[person], data["trans"], data["poses"])
            betas = data["betas"].tolist()
            gender = str(data["gender"])
        positions.append(p)
        rotations.append(r)
        observed.append(
            {
                "mesh_name": f"SMPLX-mesh-{gender}",
                "armature_name": f"SMPLX-{gender}",
                "shape_key_count": 10,
                "shape_key_values": betas,
                "nonzero_shape_keys_beyond_16": 0,
            }
        )
    positions_array = np.stack(positions, axis=1)
    rotations_array = np.stack(rotations, axis=1)
    if mode == "short":
        positions_array, rotations_array = positions_array[:-1], rotations_array[:-1]
    if mode == "nan":
        positions_array[0, 0, 0, 0] = np.nan
    with open(job["output_npz"], "xb") as stream:
        np.savez(
            stream,
            bone_names=np.array(BONES),
            parents=np.array(PARENTS, dtype=np.int64),
            rest_positions=rest,
            rest_quaternions=rest_q,
            positions=positions_array,
            quaternions=rotations_array,
            frames=np.array(frames - (mode == "short"), dtype=np.int64),
            first_blender_frame=np.array(1, dtype=np.int64),
        )
    if mode == "no-report":
        return 0
    report = {
        "protocol": 1,
        "status": "ok",
        "frames": frames,
        "first_blender_frame": 1,
        "blender": {"version": "0.0.0", "build_hash": "synthetic", "python": "n/a"},
        "addon": {
            "module": job["addon_modules"][0],
            "version": [0, 0, 0],
            "files_sha256": {"data/model.blend": "0" * 64},
            "model_files": ["data/model.blend"],
        },
        "import_settings": {"operator": "synthetic"},
        "persons": observed,
    }
    Path(job["report_json"]).write_text(json.dumps(report), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(_fake_main(sys.argv[1:]))
