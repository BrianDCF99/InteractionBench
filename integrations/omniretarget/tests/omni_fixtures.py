"""Generated G1-layout models and a fake solver worker for OmniRetarget tests."""

from __future__ import annotations

from pathlib import Path

G1_JOINTS = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)


def g1_layout_xml(
    *,
    joints: tuple[str, ...] = G1_JOINTS,
    ranges: dict[str, tuple[float, float]] | None = None,
    angle: str = "radian",
    actuators: bool = False,
) -> str:
    """A free pelvis with 29 named hinges in canonical qpos order (nq=36, nv=35)."""
    ranges = ranges or {}
    bodies = []
    for index, joint in enumerate(joints):
        limit = ""
        if joint in ranges:
            limit = f' limited="true" range="{ranges[joint][0]} {ranges[joint][1]}"'
        bodies.append(
            f'<body name="{joint}_link" pos="{0.05 * (index + 1):.3f} 0 0">'
            f'<joint name="{joint}" type="hinge" axis="0 1 0"{limit}/>'
            '<geom type="sphere" size="0.02" mass="0.1"/></body>'
        )
    motors = ""
    if actuators:
        motors = (
            "<actuator>"
            + "".join(
                f'<motor name="{joint}" joint="{joint}" forcelimited="true" forcerange="-1 1"/>'
                for joint in joints
            )
            + "</actuator>"
        )
    return f"""
<mujoco>
  <compiler angle="{angle}"/>
  <worldbody>
    <body name="pelvis" pos="0 0 0.8">
      <freejoint name="floating_base_joint"/>
      <geom type="sphere" size="0.1" mass="5"/>
      {"".join(bodies)}
    </body>
  </worldbody>
  {motors}
</mujoco>
"""


SMPLX_JOINTS = (
    "Pelvis", "L_Hip", "R_Hip", "Spine1", "L_Knee", "R_Knee", "Spine2", "L_Ankle",
    "R_Ankle", "Spine3", "L_Foot", "R_Foot", "Neck", "L_Collar", "R_Collar", "Head",
    "L_Shoulder", "R_Shoulder", "L_Elbow", "R_Elbow", "L_Wrist", "R_Wrist",
)  # fmt: skip

UPSTREAM_MODEL = "src/holosoma_retargeting/holosoma_retargeting/models/g1/g1_29dof.xml"

# Stand-in holosoma modules with the names and call signatures the worker uses. The
# file ``modes.txt`` in the checkout root lists one comma-separated behaviour per
# constructed retargeter (one per actor), and ``height.txt`` sets ROBOT_HEIGHT.
_FAKE_HOLOSOMA = {
    "__init__.py": "",
    "config_types/__init__.py": "",
    "config_types/data_type.py": f"""
SMPLX_DEMO_JOINTS = {list(SMPLX_JOINTS)!r}
JOINTS_MAPPINGS = {{("smplx", "g1"): {{}}}}
TOE_NAMES_BY_FORMAT = {{"smplx": ["L_Foot", "R_Foot"]}}
""",
    "config_types/robot.py": """
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[4]


class RobotConfig:
    def __init__(self, robot_type):
        assert robot_type == "g1"
        self.ROBOT_DOF = 29
        self.ROBOT_HEIGHT = float((_ROOT / "height.txt").read_text())
        self.MANUAL_LB = {}
        self.MANUAL_UB = {}
        self.MANUAL_COST = {}
        self.NOMINAL_TRACKING_INDICES = []
        self.FOOT_STICKING_LINKS = []
""",
    "src/__init__.py": "",
    "src/utils.py": """
def extract_foot_sticking_sequence_velocity(joints, demo_joints, toe_names, velocity_threshold):
    return [{"L_Foot": True, "R_Foot": False} for _ in range(len(joints))]
""",
    "src/interaction_mesh_retargeter.py": f"""
from pathlib import Path

import mujoco
import numpy as np

_ROOT = Path(__file__).resolve().parents[4]
_CONSTRUCTED = []


class InteractionMeshRetargeter:
    def __init__(self, task_constants, **kwargs):
        modes = (_ROOT / "modes.txt").read_text().strip().split(",")
        self.mode = modes[len(_CONSTRUCTED)]
        _CONSTRUCTED.append(self.mode)
        if self.mode == "construct_error":
            raise ValueError("bad retargeter configuration")
        self.robot_model = mujoco.MjModel.from_xml_path(str(_ROOT / {UPSTREAM_MODEL!r}))
        self.nq = self.robot_model.nq

    def _build_transform_qdot_to_qvel_fast(self):
        if self.mode == "patch_check_error":
            raise IndexError("transform construction failed")
        m = self.robot_model
        transform = np.zeros((m.nv, m.nq))
        for j in range(m.njnt):
            if int(m.jnt_type[j]) in (2, 3):
                transform[m.jnt_dofadr[j], m.jnt_qposadr[j]] = 1.0
        if self.mode == "unpatched":
            transform[m.jnt_dofadr[1], m.jnt_qposadr[1]] = 0.0
        return transform

    def retarget_motion(self, human_joint_motions, q_a_init, **kwargs):
        if self.mode == "solve_error":
            raise ValueError("QP infeasible")
        if self.mode == "interrupt":
            raise KeyboardInterrupt
        return (np.tile(q_a_init, (len(human_joint_motions), 1)),)
""",
}

SOURCE_MODEL_XML = """
<mujoco>
  <worldbody>
    <body name="p1_torso"><geom type="capsule" fromto="0 0 0.1 0 0 1.6" size="0.05"/></body>
    <body name="p2_torso" pos="1 0 0">
      <geom type="capsule" fromto="0 0 0.1 0 0 1.5" size="0.05"/>
    </body>
  </worldbody>
</mujoco>
"""


def install_fake_holosoma(root: Path, modes: str, height: float = 1.32) -> None:
    """Write the stand-in holosoma package and a G1-layout upstream model below root."""
    package = root / "src" / "holosoma_retargeting" / "holosoma_retargeting"
    for relative, text in _FAKE_HOLOSOMA.items():
        path = package / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    model = root / UPSTREAM_MODEL
    model.parent.mkdir(parents=True, exist_ok=True)
    model.write_text(g1_layout_xml(ranges={G1_JOINTS[0]: (-2.0, 2.0)}))
    (root / "modes.txt").write_text(modes)
    (root / "height.txt").write_text(repr(height))


def write_worker_request(work: Path, holosoma: Path, frames: int = 3) -> None:
    """A protocol-2 request for two actors sharing the generated source model."""
    import json

    import numpy as np
    from interactionbench_omni.worker import SOURCE_TO_SMPLX

    work.mkdir(parents=True, exist_ok=True)
    source_model = work / "source.xml"
    source_model.write_text(SOURCE_MODEL_XML)
    physical = {}
    for actor in ("a", "b"):
        path = work / f"{actor}.xml"
        path.write_text(g1_layout_xml(ranges={G1_JOINTS[0]: (-1.0, 1.0)}))
        physical[actor] = str(path)
    names = list(SOURCE_TO_SMPLX)
    positions = np.zeros((frames, len(names), 3))
    for index in range(len(names)):
        positions[:, index] = (0.01 * index, 0.0, 0.05 * index)
    positions[:, names.index("left_hip")] = (0.0, 0.1, 0.85)
    positions[:, names.index("right_hip")] = (0.0, -0.1, 0.85)
    positions[:, :, 0] += np.arange(frames)[:, None] * 0.01
    request = {
        "protocol_version": 2,
        "actor_ids": ["a", "b"],
        "actor_prefixes": {"a": "p1_", "b": "p2_"},
        "source_model_path": str(source_model),
        "upstream_model_path": str(holosoma / UPSTREAM_MODEL),
        "physical_model_paths": physical,
        "holosoma_root": str(holosoma),
        "channel_joint_names": names,
    }
    (work / "request.json").write_text(json.dumps(request))
    np.savez(
        work / "request.npz",
        times=np.arange(frames) / 30.0,
        positions_0=positions,
        positions_1=positions + (1.0, 0.0, 0.0),
    )


FAKE_WORKER = """
import json, sys, time
from pathlib import Path
import numpy as np

work = Path(sys.argv[sys.argv.index("--work-dir") + 1])
req = json.loads((work / "request.json").read_text())
mode = Path(__file__).with_name("mode.txt").read_text().strip()
if mode == "sleep":
    time.sleep(5)
with np.load(work / "request.npz") as npz:
    frames = len(npz["times"])
print("progress line", flush=True)
print("warning line", file=sys.stderr, flush=True)
actor_ids = req["actor_ids"]
meta = {
    "protocol_version": req.get("protocol_version"),
    "status": "ok",
    "actor_ids": actor_ids,
    "actor_errors": {},
    "patch_verified": True,
    "actor_meta": {a: {"status": "ok", "elapsed_s": 0.1} for a in actor_ids},
    "normalization": {"smpl_scale": 1.0},
}
if mode == "partial":
    meta["status"] = "failed"
    meta["actor_errors"] = {actor_ids[1]: "solver diverged"}
if mode == "bad_status":
    meta["status"] = "weird"
if mode == "no_patch":
    meta["patch_verified"] = False
if mode == "fatal":
    fatal = {"protocol_version": 2, "status": "fatal", "error": "cannot import holosoma"}
    (work / "result.json").write_text(json.dumps(fatal))
    sys.exit(2)
if mode == "wrong_protocol":
    meta["protocol_version"] = 1
(work / "result.json").write_text(json.dumps(meta))
if mode == "malformed_arrays":
    np.savez(work / "result.npz", qpos_0=np.zeros((frames, 5)), qpos_1=np.zeros((frames, 36)))
elif mode == "missing_arrays":
    pass
else:
    base = np.zeros((frames, 36)); base[:, 3] = 1.0; base[:, 2] = 0.8
    np.savez(work / "result.npz", qpos_0=base, qpos_1=base + 0.0)
sys.exit(1 if mode == "partial" else 0)
"""
