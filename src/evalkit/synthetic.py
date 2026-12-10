"""Synthetic two-person clips with known geometry, for tests and the CLI demo.

Layout: two agents face each other along x, each with a right wrist that moves
along the x axis and meets on the midline, so wrist-to-wrist distance == gap. The gap
is `far` outside `contact_frames` and `near` inside (half-open [start, stop)), so
contact frames are known exactly.
"""

from __future__ import annotations

import numpy as np

from .schema import ClipData

FPS = 59.94
ROBOT_LINKS = (
    "pelvis",
    "torso",
    "head",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_ankle",
    "right_ankle",
)
N_DOF = 29
# SMPL-X body joint order (first 22): pelvis=0, head=15, shoulders=16/17, elbows=18/19,
# wrists=20/21.
HUMAN_N_JOINTS = 22
HUMAN_R_WRIST = 21
ROBOT_R_WRIST = ROBOT_LINKS.index("right_wrist")
from .keypoints import DEFAULT_HUMAN_KEYPOINTS as HUMAN_KEYPOINTS  # noqa: E402

_REST = {  # (x_forward, y_lateral, z) offsets from pelvis column, metres; agent faces +x
    "pelvis": (0, 0, 0.9),
    "torso": (0, 0, 1.15),
    "head": (0, 0, 1.5),
    "left_shoulder": (0, 0.2, 1.35),
    "right_shoulder": (0, -0.2, 1.35),
    "left_elbow": (0, 0.25, 1.1),
    "right_elbow": (0, -0.25, 1.1),
    "left_wrist": (0, 0.25, 0.9),
    "right_wrist": (0, -0.25, 0.9),
    "left_ankle": (0, 0.1, 0.03),
    "right_ankle": (0, -0.1, 0.03),
}


def wrist_gap(T: int, contact_frames: tuple, near: float, far: float) -> np.ndarray:
    gap = np.full(T, float(far))
    gap[contact_frames[0] : contact_frames[1]] = near
    return gap


def _agent(rest_names, gap, sign, scale=1.0):
    """(T, J, 3) positions for one agent. Agent 1 sits at -gap/2 (sign=-1), agent 2 at +gap/2."""
    T = len(gap)
    out = np.zeros((T, len(rest_names), 3))
    for j, n in enumerate(rest_names):
        x, y, z = _REST[n]
        out[:, j] = (x, y * (-sign), z * scale)  # agent 2 is mirrored (facing -x)
    out[:, :, 0] += sign * 0.6  # bodies stay put; only the right wrist moves
    w = rest_names.index("right_wrist")
    out[:, w, 0] = sign * 0.5 * gap
    out[:, w, 1] = 0.0  # wrists meet on the midline, so wrist distance == gap exactly
    return out


def make_clip(
    T: int = 120,
    contact_frames: tuple = (40, 80),
    near: float = 0.10,
    far: float = 1.20,
    fps: float = FPS,
    source: str = "reference",
    method: str = "synthetic",
    robot: str = "synthetic_g1",
    clip_id: str = "synthetic",
    robot_gap: tuple = None,
    human_scale: float = 1.0,
) -> ClipData:
    """Build a clip. The human wrist gap follows `near`/`far`/`contact_frames`;
    `robot_gap=(near, far, contact_frames)` overrides the robot's gap to make a
    mismatching robot (e.g. a robot that never reaches)."""
    hg = wrist_gap(T, contact_frames, near, far)
    if robot_gap is None:
        rg = hg
    else:
        rn, rf, rc = robot_gap
        rg = wrist_gap(T, rc, rn, rf)

    pos_r1, pos_r2 = _agent(ROBOT_LINKS, rg, -1), _agent(ROBOT_LINKS, rg, +1)

    # Human: 22 SMPL-X body joints. Joints not listed in HUMAN_KEYPOINTS sit on the pelvis;
    # the right wrist follows the human gap, the rest use the same rest pose as the robot.
    def human(sign):
        h = np.zeros((T, HUMAN_N_JOINTS, 3))
        x, y, z = _REST["pelvis"]
        h[:] = (x + sign * 0.6, y, z * human_scale)
        for role, idx in HUMAN_KEYPOINTS.items():
            x, y, z = _REST[role]
            h[:, idx] = (x + sign * 0.6, y * (-sign), z * human_scale)
        h[:, HUMAN_R_WRIST, 0] = sign * 0.5 * hg
        h[:, HUMAN_R_WRIST, 1] = 0.0
        return h

    qpos = np.zeros((T, 7 + N_DOF))
    qpos[:, 3] = 1.0  # identity quaternion, wxyz
    q1, q2 = qpos.copy(), qpos.copy()
    q1[:, :3] = pos_r1[:, 0]
    q2[:, :3] = pos_r2[:, 0]

    ank = [ROBOT_LINKS.index("left_ankle"), ROBOT_LINKS.index("right_ankle")]
    return ClipData(
        sole_z_r1=pos_r1[:, ank, 2] - 0.035,
        sole_z_r2=pos_r2[:, ank, 2] - 0.035,
        fps=fps,
        link_names=ROBOT_LINKS,
        pos_r1=pos_r1,
        pos_r2=pos_r2,
        qpos_r1=q1,
        qpos_r2=q2,
        pos_h1=human(-1),
        pos_h2=human(+1),
        clip_id=clip_id,
        method=method,
        robot=robot,
        source=source,
    )
