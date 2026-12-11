"""A small, real two-humanoid trial for the integrated evaluation tests.

Everything here is synthetic: a 13-joint humanoid MJCF with unit-gear torque motors, two people
of a made-up SMPL-22 joint motion (a handshake: the right wrists meet for about half a second), a
reference with the provenance InteractionBench writes (source and import receipt hashes, target
model bundle digests), a setup for the built-in MuJoCo simulation and PD controller, a robot
profile for the evaluator, and an evaluation config. No licensed data or model is used.
"""

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from interactionbench.files import directory_hash
from interactionbench.reference import PROVENANCE_SCHEMA, REFERENCE_SCHEMA
from interactionbench.setup import SETUP_SCHEMA

INERT = '<inertial pos="0 0 0" mass="2" diaginertia="0.02 0.02 0.02"/>'
FOOT = "".join(
    f'<geom type="sphere" size="0.02" pos="{x} {y} -0.03"/>'
    for x, y in ((-0.05, 0.025), (-0.05, -0.025), (0.08, 0.03), (0.08, -0.03))
)


def _leg(side: str, y: float) -> str:
    return (
        f'<body name="{side}_hip_pitch_link" pos="0 {y} -0.05">{INERT}'
        f'<joint name="{side}_hip_pitch_joint" axis="0 1 0" range="-2.5 2.8"/>'
        '<geom type="capsule" fromto="0 0 0 0 0 -0.35" size="0.04"/>'
        f'<body name="{side}_knee_link" pos="0 0 -0.4">{INERT}'
        f'<joint name="{side}_knee_joint" axis="0 1 0" range="0 2.8"/>'
        '<geom type="capsule" fromto="0 0 0 0 0 -0.35" size="0.035"/>'
        f'<body name="{side}_ankle_roll_link" pos="0 0 -0.4">{INERT}'
        f'<joint name="{side}_ankle_roll_joint" axis="1 0 0" range="-0.26 0.26"/>{FOOT}'
        "</body></body></body>"
    )


def _arm(side: str, y: float) -> str:
    return (
        f'<body name="{side}_shoulder_yaw_link" pos="0 {y} 0.25">{INERT}'
        f'<joint name="{side}_shoulder_joint" axis="0 1 0" range="-3 3"/>'
        '<geom type="capsule" fromto="0 0 0 0 0 -0.22" size="0.03"/>'
        f'<body name="{side}_elbow_link" pos="0 0 -0.25">{INERT}'
        f'<joint name="{side}_elbow_joint" axis="0 1 0" range="-1 2"/>'
        '<geom type="capsule" fromto="0 0 0 0 0 -0.18" size="0.025"/>'
        f'<body name="{side}_wrist_yaw_link" pos="0 0 -0.2">{INERT}'
        f'<joint name="{side}_wrist_joint" axis="0 0 1" range="-1.5 1.5"/>'
        '<geom type="sphere" size="0.03"/></body></body></body>'
    )


JOINTS = (
    "left_hip_pitch_joint",
    "left_knee_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_knee_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "left_shoulder_joint",
    "left_elbow_joint",
    "left_wrist_joint",
    "right_shoulder_joint",
    "right_elbow_joint",
    "right_wrist_joint",
)
N_DOF = len(JOINTS)
MOTORS = "".join(
    f'<motor name="{joint.removesuffix("_joint")}" joint="{joint}" forcelimited="true" '
    'forcerange="-80 80"/>'
    for joint in JOINTS
)
MINI_MJCF = (
    '<mujoco model="mini"><compiler angle="radian"/><worldbody>'
    f'<body name="pelvis" pos="0 0 0.9">{INERT}<freejoint name="root"/>'
    '<geom type="box" size="0.08 0.12 0.06"/>'
    f"{_leg('left', 0.1)}{_leg('right', -0.1)}"
    f'<body name="torso_link" pos="0 0 0.2">{INERT}'
    '<joint name="waist_yaw_joint" axis="0 0 1" range="-2.6 2.6"/>'
    '<geom type="box" size="0.07 0.12 0.15" pos="0 0 0.15"/>'
    '<body name="head_link" pos="0 0 0.5"><geom type="sphere" size="0.08"/></body>'
    f"{_arm('left', 0.2)}{_arm('right', -0.2)}"
    "</body></body></worldbody>"
    f"<actuator>{MOTORS}</actuator></mujoco>"
)

# The same humanoid with one visual mesh (a tetrahedron) in geom group 2, the browser viewer's
# default mesh group; it does not collide and the pelvis keeps its explicit inertia.
MESH_MJCF = MINI_MJCF.replace(
    '<mujoco model="mini">',
    '<mujoco model="mini"><asset><mesh name="tetra" '
    'vertex="0 0 0  0.1 0 0  0 0.1 0  0 0 0.1"/></asset>',
).replace(
    '<geom type="box" size="0.08 0.12 0.06"/>',
    '<geom type="box" size="0.08 0.12 0.06"/>'
    '<geom type="mesh" mesh="tetra" group="2" contype="0" conaffinity="0"/>',
    1,
)

ROBOT_YAML = """\
# A robot profile for the synthetic mini humanoid of tests/evaluation_fixtures.py.
robot: mini
foot_links: [left_ankle_roll_link, right_ankle_roll_link]
foot_sole_offset_m: null
default_radius_m: 0.05
link_radii_m: {pelvis: 0.10, torso_link: 0.12, head_point: 0.09}
default_profile: anatomical
keypoints:
  pelvis: pelvis
  head: head_point
  left_shoulder: left_shoulder_yaw_link
  right_shoulder: right_shoulder_yaw_link
  left_elbow: left_elbow_link
  right_elbow: right_elbow_link
  left_wrist: left_wrist_yaw_link
  right_wrist: right_wrist_yaw_link
  left_ankle: left_ankle_roll_link
  right_ankle: right_ankle_roll_link
torso_links: [pelvis, torso_link]
hand_offset_m: {left_wrist: [0.0, 0.0, 0.0], right_wrist: [0.0, 0.0, 0.0]}
emit_links: [pelvis, left_hip_pitch_link, left_knee_link, left_ankle_roll_link,
  right_hip_pitch_link, right_knee_link, right_ankle_roll_link, torso_link, head_link,
  left_shoulder_yaw_link, left_elbow_link, left_wrist_yaw_link,
  right_shoulder_yaw_link, right_elbow_link, right_wrist_yaw_link]
derived_links:
  head_point: {parent: torso_link, offset_m: [0.0, 0.0, 0.40]}
"""

SMPL22 = (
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
STEP_NS = 16_666_667  # 60 Hz reference samples; the evaluator strides them to 30 Hz
ACTORS = ("person1", "person2")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _person(t: np.ndarray, x0: float, facing: float, reach: np.ndarray) -> np.ndarray:
    """(T, 22, 3) joints of a standing person at x0 facing +x (facing=1) or -x (-1); the right
    wrist moves forward by `reach` metres."""
    left = 0.12 * facing
    base = {
        "pelvis": (0.0, 0.0, 0.95),
        "left_hip": (0.0, left, 0.90),
        "right_hip": (0.0, -left, 0.90),
        "spine1": (0.0, 0.0, 1.05),
        "left_knee": (0.0, left, 0.50),
        "right_knee": (0.0, -left, 0.50),
        "spine2": (0.0, 0.0, 1.20),
        "left_ankle": (0.0, left, 0.08),
        "right_ankle": (0.0, -left, 0.08),
        "spine3": (0.0, 0.0, 1.30),
        "left_foot": (0.1, left, 0.02),
        "right_foot": (0.1, -left, 0.02),
        "neck": (0.0, 0.0, 1.50),
        "left_collar": (0.0, 0.08 * facing, 1.45),
        "right_collar": (0.0, -0.08 * facing, 1.45),
        "head": (0.0, 0.0, 1.62),
        "left_shoulder": (0.0, 0.18 * facing, 1.42),
        "right_shoulder": (0.0, -0.18 * facing, 1.42),
        "left_elbow": (0.0, 0.20 * facing, 1.15),
        "right_elbow": (0.05, -0.20 * facing, 1.15),
        "left_wrist": (0.0, 0.20 * facing, 0.90),
        "right_wrist": (0.10, -0.20 * facing, 1.00),
    }
    out = np.zeros((len(t), 22, 3))
    for j, name in enumerate(SMPL22):
        x, y, z = base[name]
        out[:, j] = [x0 + facing * x, y, z]
    # The right hand reaches forward and toward the midline, where the partner's right hand is.
    out[:, SMPL22.index("right_wrist"), 0] += facing * reach
    out[:, SMPL22.index("right_wrist"), 1] += facing * 0.2 * reach / 0.33 * 0.9
    out[:, SMPL22.index("right_elbow"), 0] += facing * reach * 0.5
    return out


def human_motion(frames: int) -> dict[str, np.ndarray]:
    """Two people 0.9 m apart whose right wrists meet in the middle of the clip."""
    t = np.arange(frames) / 60.0
    reach = 0.33 * np.clip(np.sin(np.pi * t / t[-1]) * 1.4, 0.0, 1.0)
    return {
        ACTORS[0]: _person(t, -0.45, 1.0, reach),
        ACTORS[1]: _person(t, 0.45, -1.0, reach),
    }


def robot_qpos(frames: int, x0: float, yaw: float) -> np.ndarray:
    q = np.zeros((frames, 7 + N_DOF))
    q[:, 0], q[:, 2] = x0, 0.9
    q[:, 3], q[:, 6] = np.cos(yaw / 2), np.sin(yaw / 2)
    phase = np.linspace(0.0, np.pi, frames)
    q[:, 7 + JOINTS.index("right_shoulder_joint")] = -0.9 * np.sin(phase)
    q[:, 7 + JOINTS.index("left_hip_pitch_joint")] = 0.05 * np.sin(2 * phase)
    return q


def write_trial(
    root: Path,
    *,
    frames: int = 61,
    step_ns: int = STEP_NS,
    ticks: int | None = None,
    sample_every: int = 2,
    stand_in: bool = False,
    mjcf: str = MINI_MJCF,
    retargeter: dict[str, Any] | None = None,
) -> dict[str, Path]:
    """Write the inputs of a tracking trial under `root` and return their paths.

    `ticks` defaults to the reference duration at a 5 ms timestep; a smaller value makes a trial
    shorter than its reference. `mjcf` replaces the model (`MESH_MJCF` adds a visual mesh) and
    `retargeter` the reference's recorded retargeter provenance block; the reference records the
    digest of the model actually written either way.
    """
    root.mkdir(parents=True, exist_ok=True)
    model = root / "models" / "mini" / "mini.xml"
    model.parent.mkdir(parents=True)
    model.write_text(mjcf, encoding="utf-8")
    bundle = directory_hash(model)
    imported = root / "imports" / "handshake"
    imported.mkdir(parents=True)
    times = [k * step_ns for k in range(frames)]
    people = human_motion(frames)
    motion = {
        "schema": "interactionbench.joint-motion.v1",
        "times_ns": times,
        "actors": {
            actor: {"joints": list(SMPL22), "positions": people[actor].round(6).tolist()}
            for actor in ACTORS
        },
    }
    (imported / "joint-motion.json").write_text(json.dumps(motion), encoding="utf-8")
    addon = (
        {"name": "STAND-IN: python smplx (not the Blender add-on)"}
        if stand_in
        else {"module": "synthetic_test_import", "version": [1, 0]}
    )
    receipt = {
        "schema": "interactionbench.motion-import.v1",
        "status": "complete",
        "addon": addon,
        "blender": {"version": "test"},
        "source": {"name": "synthetic.pkl"},
        "outputs": {"joint-motion.json": {"sha256": sha256(imported / "joint-motion.json")}},
    }
    (imported / "import-receipt.json").write_text(json.dumps(receipt), encoding="utf-8")
    qpos = {ACTORS[0]: robot_qpos(frames, -0.45, 0.0), ACTORS[1]: robot_qpos(frames, 0.45, np.pi)}
    provenance: dict[str, Any] = {
        "schema": PROVENANCE_SCHEMA,
        "kind": "retargeted",
        "source": {
            "path": "imports/handshake/joint-motion.json",
            "sha256": sha256(imported / "joint-motion.json"),
            "import": {
                "receipt": "import-receipt.json",
                "receipt_sha256": sha256(imported / "import-receipt.json"),
                "status": "matched",
            },
        },
        "retargeter": retargeter
        or {
            "name": "fixture",
            "identity": {"name": "fixture", "distribution": {"name": "tests", "version": "0"}},
        },
        "targets": {actor: bundle for actor in ACTORS},
    }
    reference = {
        "schema": REFERENCE_SCHEMA,
        "times_ns": times,
        "actors": {
            actor: {
                "model_sha256": bundle,
                "qpos": qpos[actor].round(9).tolist(),
                "qvel": np.zeros((frames, 6 + N_DOF)).tolist(),
            }
            for actor in ACTORS
        },
        "provenance": provenance,
    }
    trial = root
    (trial / "reference.json").write_text(json.dumps(reference), encoding="utf-8")
    duration_ticks = (frames - 1) * step_ns // 5_000_000
    setup = trial / "setup.json"
    setup.write_text(
        json.dumps(
            {
                "schema": SETUP_SCHEMA,
                "actors": {actor: {"model": "models/mini/mini.xml"} for actor in ACTORS},
                "reference": "reference.json",
                "controller": {"name": "pd", "settings": {"kp": 120, "kd": 6, "period_ticks": 1}},
                "simulation": {
                    "timestep_ns": 5_000_000,
                    "ticks": duration_ticks if ticks is None else ticks,
                    "sample_every": sample_every,
                },
            }
        ),
        encoding="utf-8",
    )
    robot = root / "evaluation" / "robots" / "mini.yaml"
    robot.parent.mkdir(parents=True)
    robot.write_text(ROBOT_YAML, encoding="utf-8")
    config = root / "evaluation" / "handshake.yaml"
    config.write_text(
        "schema: interactionbench.evaluation-config.v1\n"
        "name: handshake-mini\n"
        "clip: synthetic-handshake\n"
        "scenario: handshake\n"
        "robot: robots/mini.yaml\n"
        "metrics: quick\n"
        "human:\n  import: ../imports/handshake\n  fps: 30\n"
        "options:\n  plots: true\n",
        encoding="utf-8",
    )
    return {
        "setup": setup,
        "model": model,
        "import": imported,
        "reference": trial / "reference.json",
        "robot": robot,
        "config": config,
        "runs": trial / "runs",
    }
