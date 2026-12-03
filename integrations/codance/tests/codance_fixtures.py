"""Generated MuJoCo scenes for CoDance simulation tests. No research assets are needed."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from interactionbench.setup import Actor

TIMESTEP_NS = 5_000_000


def robot_xml(
    *,
    kp: float = 10.0,
    kv: float = 0.0,
    ctrlrange: tuple[float, float] | None = None,
    forcerange: tuple[float, float] | None = (-100.0, 100.0),
    actfrcrange: tuple[float, float] | None = None,
    motor: bool = False,
    joints: tuple[str, ...] = ("elbow",),
    pelvis_z: float = 0.095,
) -> str:
    """A floating sphere (radius 0.1 m) with a torso marker and servo-driven arm bodies."""
    arms = []
    actuators = []
    for index, joint in enumerate(joints):
        limit = (
            f' actuatorfrclimited="true" actuatorfrcrange="{actfrcrange[0]} {actfrcrange[1]}"'
            if actfrcrange is not None
            else ""
        )
        arms.append(
            f'<body name="{joint}_link" pos="{0.2 + 0.15 * index} 0 0.2">'
            f'<joint name="{joint}" type="hinge" axis="0 1 0"{limit}/>'
            '<geom type="sphere" size="0.05" mass="0.5"/></body>'
        )
        ranges = ""
        if ctrlrange is not None:
            ranges += f' ctrllimited="true" ctrlrange="{ctrlrange[0]} {ctrlrange[1]}"'
        if forcerange is not None:
            ranges += f' forcelimited="true" forcerange="{forcerange[0]} {forcerange[1]}"'
        if motor:
            actuators.append(f'<motor name="{joint}_servo" joint="{joint}"{ranges}/>')
        else:
            actuators.append(
                f'<position name="{joint}_servo" joint="{joint}" kp="{kp}" kv="{kv}"{ranges}/>'
            )
    return f"""
<mujoco>
  <worldbody>
    <body name="pelvis" pos="0 0 {pelvis_z}">
      <freejoint name="root"/>
      <geom name="pelvis_geom" type="sphere" size="0.1" mass="5"/>
      <body name="torso_link" pos="0 0 0.2">
        <geom type="sphere" size="0.05" mass="1"/>
      </body>
      {"".join(arms)}
    </body>
  </worldbody>
  <actuator>{"".join(actuators)}</actuator>
</mujoco>
"""


PARTNER_XML = """
<mujoco>
  <worldbody>
    <body name="pelvis" pos="0 0 0.1">
      <freejoint name="root"/>
      <geom name="pelvis_geom" type="sphere" size="0.1" mass="5"/>
      <body name="hand" pos="0 0.2 0">
        <joint name="wrist" type="hinge" axis="1 0 0"/>
        <geom type="sphere" size="0.04" mass="0.2"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""
PARTNER_NQ = 8
PARTNER_NV = 7


def partner_frame(position: tuple[float, float, float], quat=(1.0, 0.0, 0.0, 0.0), wrist=0.0):
    return [*position, *quat, wrist]


def write_replay(path: Path, times: list[float], frames: list[list[float]], velocities=None):
    configurations = np.array(frames, dtype=np.float64)
    if velocities is None:
        velocities = np.zeros((len(times), PARTNER_NV))
    np.savez_compressed(
        path,
        times_s=np.array(times, dtype=np.float64),
        configurations=configurations,
        velocities=np.array(velocities, dtype=np.float64),
    )
    return path


def write_pose_track(path: Path, times: list[float], positions, quaternions):
    np.savez_compressed(
        path,
        times_s=np.array(times, dtype=np.float64),
        positions=np.array(positions, dtype=np.float64),
        quaternions=np.array(quaternions, dtype=np.float64),
    )
    return path


def scene(
    root: Path,
    *,
    robot: str | None = None,
    replay_times: list[float] | None = None,
    replay_frames: list[list[float]] | None = None,
    robot_translation: tuple[float, float, float] = (0.0, 0.0, 0.0),
    partner_translation: tuple[float, float, float] = (0.0, 0.0, 0.0),
    settings: dict[str, Any] | None = None,
) -> tuple[dict[str, Actor], dict[str, Any]]:
    """Write a robot, a partner, and a replay into `root`; return actors and settings."""
    robot_dir = root / "robot"
    partner_dir = root / "partner"
    robot_dir.mkdir(parents=True, exist_ok=True)
    partner_dir.mkdir(parents=True, exist_ok=True)
    (robot_dir / "model.xml").write_text(robot if robot is not None else robot_xml())
    (partner_dir / "model.xml").write_text(PARTNER_XML)
    times = replay_times if replay_times is not None else [0.0, 1.0]
    frames = (
        replay_frames
        if replay_frames is not None
        else [partner_frame((1.0, 0.0, 0.1)), partner_frame((1.0, 0.0, 0.1))]
    )
    write_replay(root / "partner-replay.npz", times, frames)
    actors = {
        "robot": Actor(robot_dir / "model.xml", robot_translation),
        "partner": Actor(partner_dir / "model.xml", partner_translation),
    }
    merged: dict[str, Any] = {"partner_replay": "partner-replay.npz"}
    merged.update(settings or {})
    return actors, merged


def zero_commands(simulation) -> dict[str, dict[str, Any]]:
    from interactionbench.api import Impedance

    robot = simulation.models["robot"]
    return {
        "robot": {j.name: Impedance(0.0, 0.0, 0.0, 0.0) for j in robot.joints},
        "partner": {},
    }


# A kinematic partner with the G1 body and joint names of CoDance's `g1_human`.
# Positions follow the released partner's rest pose; geometry is minimal.
G1_TREE = (
    # body, parent, world rest position, joint, axis
    ("pelvis", None, (0.0, 0.0, 0.793), None, None),
    ("{s}_hip_pitch_link", "pelvis", (0.0, 0.064, 0.69), "{s}_hip_pitch_joint", "0 1 0"),
    ("{s}_hip_roll_link", "{s}_hip_pitch_link", (0.0, 0.116, 0.66), "{s}_hip_roll_joint", "1 0 0"),
    ("{s}_hip_yaw_link", "{s}_hip_roll_link", (0.046, 0.116, 0.542), "{s}_hip_yaw_joint", "0 0 1"),
    ("{s}_knee_link", "{s}_hip_yaw_link", (0.0, 0.119, 0.354), "{s}_knee_joint", "0 1 0"),
    ("{s}_ankle_pitch_link", "{s}_knee_link",
     (0.0, 0.119, 0.054), "{s}_ankle_pitch_joint", "0 1 0"),
    ("{s}_ankle_roll_link", "{s}_ankle_pitch_link",
     (0.0, 0.119, 0.036), "{s}_ankle_roll_joint", "1 0 0"),
    ("waist_yaw_link", "pelvis", (0.0, 0.0, 0.793), "waist_yaw_joint", "0 0 1"),
    ("waist_roll_link", "waist_yaw_link", (-0.004, 0.0, 0.837), "waist_roll_joint", "1 0 0"),
    ("torso_link", "waist_roll_link", (-0.004, 0.0, 0.837), "waist_pitch_joint", "0 1 0"),
    ("{s}_shoulder_pitch_link", "torso_link",
     (0.0, 0.1, 1.085), "{s}_shoulder_pitch_joint", "0 1 0"),
    ("{s}_shoulder_roll_link", "{s}_shoulder_pitch_link",
     (0.0, 0.141, 1.082), "{s}_shoulder_roll_joint", "1 0 0"),
    ("{s}_shoulder_yaw_link", "{s}_shoulder_roll_link",
     (0.0, 0.147, 0.979), "{s}_shoulder_yaw_joint", "0 0 1"),
    ("{s}_elbow_link", "{s}_shoulder_yaw_link", (0.016, 0.147, 0.898), "{s}_elbow_joint", "0 1 0"),
    ("{s}_wrist_roll_link", "{s}_elbow_link",
     (0.116, 0.149, 0.888), "{s}_wrist_roll_joint", "1 0 0"),
    ("{s}_wrist_pitch_link", "{s}_wrist_roll_link",
     (0.154, 0.149, 0.888), "{s}_wrist_pitch_joint", "0 1 0"),
    ("{s}_wrist_yaw_link", "{s}_wrist_pitch_link",
     (0.2, 0.149, 0.888), "{s}_wrist_yaw_joint", "0 0 1"),
)  # fmt: skip
G1_ORDER = (
    "left_hip_pitch_link", "left_hip_roll_link", "left_hip_yaw_link", "left_knee_link",
    "left_ankle_pitch_link", "left_ankle_roll_link", "right_hip_pitch_link",
    "right_hip_roll_link", "right_hip_yaw_link", "right_knee_link", "right_ankle_pitch_link",
    "right_ankle_roll_link", "waist_yaw_link", "waist_roll_link", "torso_link",
    "left_shoulder_pitch_link", "left_shoulder_roll_link", "left_shoulder_yaw_link",
    "left_elbow_link", "left_wrist_roll_link", "left_wrist_pitch_link", "left_wrist_yaw_link",
    "right_shoulder_pitch_link", "right_shoulder_roll_link", "right_shoulder_yaw_link",
    "right_elbow_link", "right_wrist_roll_link", "right_wrist_pitch_link",
    "right_wrist_yaw_link",
)  # fmt: skip
G1_COLLIDING = {"pelvis", "left_hip_yaw_link", "left_knee_link", "left_ankle_roll_link",
                "right_hip_yaw_link", "right_knee_link", "right_ankle_roll_link"}  # fmt: skip


def g1_partner_xml(*, actuated: bool = False) -> str:
    """A G1-skeleton kinematic partner (nq=36, nv=35) in CoDance's joint order."""
    rows = {}
    for body, parent, position, joint, axis in G1_TREE:
        sides = ("left", "right") if "{s}" in body else ("",)
        for side in sides:
            sign = -1.0 if side == "right" else 1.0
            name = body.replace("{s}", side)
            rows[name] = (
                parent.replace("{s}", side) if parent else None,
                (position[0], position[1] * sign, position[2]),
                joint.replace("{s}", side) if joint else None,
                axis,
            )
    children: dict = {}
    for name in ("pelvis", *G1_ORDER):
        children.setdefault(rows[name][0], []).append(name)

    def emit(name: str, parent_position: tuple) -> str:
        parent, position, joint, axis = rows[name]
        local = " ".join(f"{a - b:.4f}" for a, b in zip(position, parent_position, strict=True))
        inner = (
            '<freejoint name="floating_base_joint"/>'
            if parent is None
            else (f'<joint name="{joint}" type="hinge" axis="{axis}"/>')
        )
        collide = name in G1_COLLIDING
        inner += (
            f'<geom type="sphere" size="0.03" mass="0.5" contype="0" '
            f'conaffinity="{1 if collide else 0}" group="{3 if collide else 2}"/>'
        )
        inner += "".join(emit(child, position) for child in children.get(name, ()))
        return f'<body name="{name}" pos="{local}">{inner}</body>'

    motors = ""
    if actuated:
        motors = '<actuator><motor name="m" joint="left_knee_joint"/></actuator>'
    return f"<mujoco><worldbody>{emit('pelvis', (0.0, 0.0, 0.0))}</worldbody>{motors}</mujoco>"


def g1_partner_frame(x: float, yaw: float = 0.0, knee: float = 0.0) -> list[float]:
    """A 36-wide G1 partner configuration standing at `x` with an optional knee bend."""
    import math

    q = [x, 0.0, 0.793, math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)] + [0.0] * 29
    q[7 + G1_ORDER.index("left_knee_link")] = knee
    return q
