"""YAHMP observation, model staging, and demo setup on generated fixtures."""

from __future__ import annotations

import math
import shutil
from pathlib import Path

import numpy as np
import pytest

from interactionbench.api import InteractionBenchError
from interactionbench.files import read_json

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

# Effort limits by channel from mjlab 1.2, mirrored from stage_g1.MOTORS.
EXPECTED_LIMITS = {
    "hip_pitch": 88,
    "hip_yaw": 88,
    "waist_yaw": 88,
    "hip_roll": 139,
    "knee": 139,
    "ankle_pitch": 50,
    "ankle_roll": 50,
    "waist_pitch": 50,
    "waist_roll": 50,
    "shoulder_pitch": 25,
    "shoulder_roll": 25,
    "shoulder_yaw": 25,
    "elbow": 25,
    "wrist_roll": 25,
    "wrist_pitch": 5,
    "wrist_yaw": 5,
}


def _mjlab_like_xml() -> str:
    bodies = "".join(
        f'<body name="{joint}_link" pos="{0.03 * (index + 1):.3f} 0 0">'
        f'<joint name="{joint}" type="hinge" axis="0 1 0"/>'
        '<geom class="collision" type="sphere" size="0.02" mass="0.1"/></body>'
        for index, joint in enumerate(G1_JOINTS)
    )
    return f"""
<mujoco>
  <default>
    <default class="collision"><geom contype="0" conaffinity="0"/></default>
    <default class="foot_capsule"><geom type="capsule" size="0.02 0.05"/></default>
  </default>
  <worldbody>
    <body name="pelvis" pos="0 0 0.8">
      <freejoint name="floating_base_joint"/>
      <geom type="sphere" size="0.1" mass="5"/>
      <geom name="left_foot_capsule" class="foot_capsule" pos="0 0 -0.7" mass="0.3"/>
      {bodies}
    </body>
  </worldbody>
</mujoco>
"""


def _stage(tmp_path: Path) -> Path:
    from interactionbench_yahmp.stage_g1 import stage

    source = tmp_path / "xmls"
    (source / "assets").mkdir(parents=True)
    (source / "g1.xml").write_text(_mjlab_like_xml())
    # A minimal binary STL so the asset directory round-trips.
    (source / "assets" / "pelvis.stl").write_bytes(b"\0" * 80 + (0).to_bytes(4, "little"))
    return stage(source, tmp_path / "models" / "g1")


def test_physical_g1_profile_has_declared_motor_limits(tmp_path: Path) -> None:
    mujoco = pytest.importorskip("mujoco")
    staged = _stage(tmp_path)
    assert staged == tmp_path / "models" / "g1" / "g1.xml"
    assert (tmp_path / "models" / "g1" / "assets" / "pelvis.stl").is_file()
    model = mujoco.MjModel.from_xml_path(str(staged))
    assert model.nu == 29
    for motor in range(model.nu):
        name = model.actuator(motor).name
        channel = name.removeprefix("left_").removeprefix("right_").removesuffix("_joint")
        limit = EXPECTED_LIMITS[channel]
        assert bool(model.actuator_forcelimited[motor])
        assert model.actuator_forcerange[motor].tolist() == [-limit, limit], name
        assert int(model.actuator_biastype[motor]) == int(mujoco.mjtBias.mjBIAS_NONE)
    joint = model.joint("left_knee_joint").id
    assert model.dof_armature[model.jnt_dofadr[joint]] == pytest.approx(0.025101924999999997)


def test_requests_above_the_configured_limit_are_clamped(tmp_path: Path) -> None:
    pytest.importorskip("mujoco")
    from interactionbench.api import Effort
    from interactionbench.mujoco_simulation import MujocoSimulation
    from interactionbench.setup import Actor

    staged = _stage(tmp_path)
    simulation = MujocoSimulation({"g1": Actor(staged, (0.0, 0.0, 0.0))}, 5_000_000)
    joints = {joint.name: joint for joint in simulation.models["g1"].joints}
    assert joints["left_knee_joint"].effort_limit == (-139.0, 139.0)
    assert joints["left_wrist_yaw_joint"].effort_limit == (-5.0, 5.0)
    simulation.reset({})
    commands = {name: Effort(0.0) for name in joints}
    commands["left_wrist_yaw_joint"] = Effort(10.0)
    step = simulation.advance({"g1": commands})
    receipt = step.efforts["g1"]["left_wrist_yaw_joint"]
    assert (receipt.requested, receipt.accepted, receipt.measured) == (10.0, 5.0, 5.0)


def test_stage_rejects_unexpected_models(tmp_path: Path) -> None:
    from interactionbench_yahmp.stage_g1 import stage

    source = tmp_path / "xmls"
    (source / "assets").mkdir(parents=True)
    (source / "g1.xml").write_text("<mujoco><worldbody/></mujoco>")
    with pytest.raises(InteractionBenchError, match="unactuated G1"):
        stage(source, tmp_path / "out")


def test_observation_block_uses_body_frame_gravity_and_reference_terms() -> None:
    from interactionbench_yahmp.observation import observation_block

    half = math.sqrt(0.5)
    ref_q = np.zeros(36)
    ref_q[3:7] = (half, 0.0, 0.0, half)  # 90 degrees about z
    ref_q[2] = 0.75
    ref_v = np.zeros(35)
    ref_v[:3] = (1.0, 0.0, 0.0)
    actual_q = np.zeros(36)
    actual_q[3:7] = (half, 0.0, half, 0.0)  # 90 degrees about y
    actual_v = np.zeros(35)
    positions = list(range(7, 36))
    velocities = list(range(6, 35))
    default = np.full(29, 0.1)
    previous = np.arange(29, dtype=np.float32)
    block = observation_block(
        actual_q, actual_v, ref_q, ref_v, positions, velocities, default, previous
    )
    assert block.dtype == np.float32 and block.shape == (
        29 + 29 + 2 + 1 + 1 + 2 + 3 + 3 + 29 + 29 + 29,
    )
    body_velocity = block[58:60]
    assert body_velocity == pytest.approx((0.0, -1.0), abs=1e-6)
    assert block[61] == pytest.approx(0.75)
    gravity = block[67:70]
    assert gravity == pytest.approx((1.0, 0.0, 0.0), abs=1e-6)
    assert block[70:99] == pytest.approx(np.full(29, -0.1))
    assert block[128:157] == pytest.approx(previous)


def test_setup_demo_writes_reference_with_provenance(tmp_path: Path) -> None:
    pytest.importorskip("mujoco")
    from interactionbench_yahmp.setup_demo import setup

    _stage(tmp_path)
    (tmp_path / "policies").mkdir()
    (tmp_path / "policies" / "g1_yahmp.onnx").write_bytes(b"not a real policy")
    frames = 11
    root_quat = np.tile([1.0, 0.0, 0.0, 0.0], (frames, 1))
    motion = tmp_path / "clip.npz"
    np.savez(
        motion,
        fps=np.array([50.0]),
        root_pos=np.column_stack(
            (np.linspace(0, 1, frames), np.zeros(frames), np.full(frames, 0.8))
        ),
        root_quat_w=root_quat,
        joint_pos=np.zeros((frames, 29)),
    )
    setup_file = setup(tmp_path, motion, "models/g1/g1.xml", "policies/g1_yahmp.onnx", "walk")
    assert setup_file == tmp_path / "walk.json"
    document = read_json(setup_file)
    assert document["schema"] == "interactionbench.setup.v1"
    assert document["controller"] == {
        "name": "yahmp",
        "settings": {"model": "policies/g1_yahmp.onnx"},
    }
    assert document["grouping"] == "per_actor"
    assert document["simulation"] == {"timestep_ns": 5_000_000, "ticks": 40, "sample_every": 4}
    reference = read_json(tmp_path / "walk-reference.json")
    assert len(reference["times_ns"]) == frames
    provenance = reference["provenance"]
    assert provenance["kind"] == "converted"
    assert provenance["source"]["sha256"]
    assert provenance["converter"]["fps"] == 50.0
    assert provenance["converter"]["identity"]["module_sha256"]
    assert str(tmp_path) not in str(provenance)
    assert provenance["targets"]["g1"] == reference["actors"]["g1"]["model_sha256"]
    with pytest.raises(InteractionBenchError, match="already exists"):
        setup(tmp_path, motion, "models/g1/g1.xml", "policies/g1_yahmp.onnx", "walk")
    shutil.rmtree(tmp_path / "policies")
    with pytest.raises(InteractionBenchError, match="Missing YAHMP policy"):
        setup(tmp_path, motion, "models/g1/g1.xml", "policies/g1_yahmp.onnx", "other")


@pytest.mark.external_assets
def test_released_walk_turn_runs_upright(tmp_path: Path) -> None:
    """Installed-path check on the released clip; not a parity test against upstream."""
    import os

    pytest.importorskip("mujoco")
    pytest.importorskip("onnxruntime")
    assets = os.environ.get("YAHMP_ASSET_DIR")
    if not assets:
        pytest.skip("set YAHMP_ASSET_DIR to a folder with models/a/g1.xml, policies, source-npz")
    from interactionbench_yahmp.setup_demo import setup

    from interactionbench.execution import execute, prepare
    from interactionbench.files import file_hash
    from interactionbench.outcomes import OutcomeReader

    source = Path(assets)
    shutil.copytree(source / "models" / "a", tmp_path / "models" / "g1")
    (tmp_path / "policies").mkdir()
    shutil.copyfile(source / "policies" / "g1_yahmp.onnx", tmp_path / "policies" / "g1_yahmp.onnx")
    motion = source / "source-npz" / "accad_B9____Walk_turn_left_90.npz"
    setup_file = setup(tmp_path, motion, "models/g1/g1.xml", "policies/g1_yahmp.onnx", "walk")
    with prepare(setup_file) as prepared:
        outcome, result = execute(prepared, "walk-turn")
    ticks = read_json(setup_file)["simulation"]["ticks"]
    assert result["status"] == "completed", result
    assert result["last_verified_tick"] == ticks
    manifest, _ = OutcomeReader(outcome).metadata()
    (group,) = manifest["controllers"]
    # g1_yahmp.onnx at hucebot/yahmp 7953a1f4; a different file must fail this gate.
    assert group["provenance"]["policy_sha256"] == (
        "59f02e2aa6408a006f6af672b78b71858f32c234756e3fb47a98c1e1a77861f6"
    )
    assert manifest["reference_provenance"]["source"]["sha256"] == file_hash(motion)
    limits = {
        name: joint["effort_limit"] for name, joint in manifest["models"]["g1"]["joints"].items()
    }
    heights = []
    for row in OutcomeReader(outcome).intervals():
        if row["tick"] == 0:
            continue
        receipts = row["efforts"]["g1"]
        assert set(receipts) == set(limits)
        for name, receipt in receipts.items():
            lower, upper = limits[name]
            assert lower - 1e-9 <= receipt["accepted"] <= upper + 1e-9
            assert all(math.isfinite(receipt[key]) for key in ("requested", "measured"))
        if row["state"] is not None:
            heights.append(row["state"]["actors"]["g1"]["configuration"][2])
    assert min(heights) > 0.5, f"pelvis dropped to {min(heights):.3f} m"


@pytest.mark.parametrize("profile", ["position-servo", "duplicate-motor"])
def test_setup_rejects_wrong_actuation_before_reading_motion(tmp_path: Path, profile: str) -> None:
    import xml.etree.ElementTree as ET

    from interactionbench_yahmp.setup_demo import setup

    model = _stage(tmp_path)
    tree = ET.parse(model)
    motors = list(tree.getroot().iter("motor"))
    assert len(motors) == 29
    if profile == "position-servo":
        motors[0].tag = "position"
        motors[0].set("kp", "20")
    else:
        motors[-1].set("joint", motors[0].get("joint"))
    tree.write(model, encoding="unicode")
    policy = tmp_path / "policy.onnx"
    policy.write_bytes(b"not consumed during model validation")
    with pytest.raises(InteractionBenchError, match="unit-gear torque motor"):
        setup(tmp_path, tmp_path / "unread-motion.npz", "models/g1/g1.xml", "policy.onnx")
    assert not (tmp_path / "reference.json").exists()
    assert not (tmp_path / "setup.json").exists()
