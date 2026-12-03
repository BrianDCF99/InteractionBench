"""GMR adapter: kinematic compatibility is separate from actuation identity."""

from __future__ import annotations

from pathlib import Path

import pytest

from interactionbench.api import InteractionBenchError

mujoco = pytest.importorskip("mujoco")

from interactionbench_gmr.adapter import (  # noqa: E402
    check_kinematic_equivalence,
    kinematic_signature,
    signature_hash,
)

# The tiny actuator limits belong to a solver fixture; they do not establish tracking quality.
SOLVER_XML = """
<mujoco>
  <worldbody>
    <body name="pelvis" pos="0 0 0.8">
      <freejoint name="floating_base_joint"/>
      <geom type="sphere" size="0.1" mass="5"/>
      <body name="left_hip_pitch_link" pos="0 0.06 -0.1">
        <joint name="left_hip_pitch_joint" type="hinge" axis="0 1 0" range="-2.5 2.5"/>
        <geom type="capsule" size="0.03 0.1" mass="1"/>
        <body name="left_knee_link" pos="0 0 -0.3">
          <joint name="left_knee_joint" type="hinge" axis="0 1 0"/>
          <geom type="capsule" size="0.03 0.1" mass="1"/>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="left_hip_pitch_joint" joint="left_hip_pitch_joint"
           forcelimited="true" forcerange="-1 1"/>
    <motor name="left_knee_joint" joint="left_knee_joint"
           forcelimited="true" forcerange="-1 1"/>
  </actuator>
</mujoco>
"""


def _write(path: Path, text: str) -> Path:
    path.write_text(text)
    return path


def test_gmr_accepts_kinematically_equivalent_actuation_variant(tmp_path: Path) -> None:
    solver = _write(tmp_path / "solver.xml", SOLVER_XML)
    physical = _write(
        tmp_path / "physical.xml",
        SOLVER_XML.replace('forcerange="-1 1"', 'forcerange="-88 88"')
        .replace('mass="5"', 'mass="12"')
        .replace('range="-2.5 2.5"', 'range="-2.0 2.0"'),
    )
    identity = check_kinematic_equivalence(solver, physical, "g1")
    assert identity["byte_identical"] is False
    assert identity["solver_model_sha256"] != identity["target_model_sha256"]
    assert identity["kinematic_signature_sha256"] == signature_hash(kinematic_signature(solver))


@pytest.mark.parametrize(
    ("label", "edit", "match"),
    [
        ("geometry", ('pos="0 0 -0.3"', 'pos="0 0 -0.31"'), "left_knee_link"),
        ("axis", ('axis="0 1 0" range', 'axis="1 0 0" range'), "axis"),
        ("joint_name", ("left_knee_joint", "left_knee_pitch_joint"), "order joints differently"),
        (
            "rest_pose",
            ('<body name="pelvis" pos="0 0 0.8">', '<body name="pelvis" pos="0 0 0.9">'),
            "pelvis",
        ),
    ],
)
def test_gmr_rejects_changed_kinematics(
    tmp_path: Path, label: str, edit: tuple[str, str], match: str
) -> None:
    solver = _write(tmp_path / "solver.xml", SOLVER_XML)
    changed = _write(tmp_path / f"{label}.xml", SOLVER_XML.replace(*edit))
    with pytest.raises(InteractionBenchError, match=match):
        check_kinematic_equivalence(solver, changed, "g1")


def test_gmr_rejects_an_extra_joint(tmp_path: Path) -> None:
    solver = _write(tmp_path / "solver.xml", SOLVER_XML)
    extra_joint = SOLVER_XML.replace(
        '<joint name="left_hip_pitch_joint" type="hinge" axis="0 1 0" range="-2.5 2.5"/>',
        '<joint name="left_hip_pitch_joint" type="hinge" axis="0 1 0" range="-2.5 2.5"/>'
        '<joint name="left_hip_roll_joint" type="hinge" axis="1 0 0"/>',
    )
    changed = _write(tmp_path / "extra-joint.xml", extra_joint)
    with pytest.raises(InteractionBenchError, match="nq|nv|count"):
        check_kinematic_equivalence(solver, changed, "g1")


def test_gmr_rejects_reordered_joints_with_unchanged_dimensions(tmp_path: Path) -> None:
    pitch = '<joint name="left_hip_pitch_joint" type="hinge" axis="0 1 0" range="-2.5 2.5"/>'
    roll = '<joint name="left_hip_roll_joint" type="hinge" axis="1 0 0"/>'
    original = SOLVER_XML.replace(pitch, pitch + roll)
    solver = _write(tmp_path / "solver.xml", original)
    changed = _write(tmp_path / "reordered.xml", original.replace(pitch + roll, roll + pitch))
    before = mujoco.MjModel.from_xml_path(str(solver))
    after = mujoco.MjModel.from_xml_path(str(changed))
    assert (before.nq, before.nv) == (after.nq, after.nv)
    with pytest.raises(InteractionBenchError, match="order joints differently"):
        check_kinematic_equivalence(solver, changed, "g1")


def _g1_like(
    *,
    root: str = "pelvis",
    markers: bool = True,
    motors: str = "-1 1",
    mass: str = "5",
    wrap_hip: bool = False,
) -> str:
    """A G1-shaped pair: GMR's solver names the free root after the pelvis and adds
    jointless marker bodies (one of them a mocap body listed first); the physical
    model names the root differently, has no markers and carries other actuation."""

    def marker(name: str, pos: str) -> str:
        if not markers:
            return ""
        return (
            f'<body name="{name}" pos="{pos}"><geom type="sphere" size="0.01" mass="0.01" '
            'contype="0" conaffinity="0"/></body>'
        )

    mocap = (
        '<body name="head_mocap" mocap="true" pos="0 0 1.5">'
        '<geom type="sphere" size="0.02" contype="0" conaffinity="0"/></body>'
        if markers
        else ""
    )
    hip_open, hip_close = ('<body name="hip_mount">', "</body>") if wrap_hip else ("", "")
    motor_lines = "".join(
        f'<motor name="{joint}" joint="{joint}" forcelimited="true" forcerange="{motors}"/>'
        for joint in ("left_hip_pitch_joint", "left_knee_joint", "left_shoulder_joint")
    )
    return f"""
<mujoco>
  <worldbody>
    {mocap}
    <body name="pelvis" pos="0 0 0.8">
      <freejoint name="{root}"/>
      <geom type="sphere" size="0.1" mass="{mass}"/>
      {marker("pelvis_contour_link", "0 0 -0.05")}
      {hip_open}
      <body name="left_hip_pitch_link" pos="0 0.06 -0.1">
        <joint name="left_hip_pitch_joint" type="hinge" axis="0 1 0" range="-2.5 2.5"/>
        <geom type="capsule" size="0.03 0.1" mass="1"/>
        <body name="left_knee_link" pos="0 0 -0.3">
          <joint name="left_knee_joint" type="hinge" axis="0 1 0" pos="0 0 0.01"/>
          <geom type="capsule" size="0.03 0.1" mass="1"/>
          {marker("left_toe_link", "0.1 0 -0.3")}
        </body>
      </body>
      {hip_close}
      <body name="torso_link" pos="0 0 0.2">
        <geom type="box" size="0.1 0.1 0.15" mass="8"/>
        <body name="logo_link" pos="0.1 0 0.05">
          <geom type="box" size="0.01 0.03 0.03" mass="0.01" contype="0" conaffinity="0"/>
        </body>
        {marker("imu_in_torso", "0 0 0.05")}
        <body name="left_shoulder_link" pos="0 0.15 0.1">
          <joint name="left_shoulder_joint" type="hinge" axis="0 1 0"/>
          <geom type="capsule" size="0.03 0.1" mass="1"/>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>{motor_lines}</actuator>
</mujoco>
"""


GMR_SOLVER = _g1_like()
PHYSICAL = _g1_like(root="floating_base_joint", markers=False, motors="-88 88", mass="12")
MARKERS = ["head_mocap", "imu_in_torso", "left_toe_link", "pelvis_contour_link"]


def test_gmr_accepts_free_root_label_and_jointless_markers(tmp_path: Path) -> None:
    from interactionbench.files import file_hash

    solver = _write(tmp_path / "solver.xml", GMR_SOLVER)
    physical = _write(tmp_path / "physical.xml", PHYSICAL)
    before = (solver.read_bytes(), physical.read_bytes())
    identity = check_kinematic_equivalence(solver, physical, "g1")
    assert (solver.read_bytes(), physical.read_bytes()) == before
    assert identity["free_joint_aliases"] == [
        {
            "type": "free",
            "body": "pelvis",
            "qposadr": 0,
            "solver_name": "pelvis",
            "target_name": "floating_base_joint",
        }
    ]
    extras = identity["solver_only_jointless_bodies"]
    assert sorted(item["name"] for item in extras) == MARKERS
    assert {item["name"]: item["mocap"] for item in extras}["head_mocap"] is True
    assert identity["target_only_jointless_bodies"] == []
    assert identity["solver_model_sha256"] == file_hash(solver)
    assert identity["target_model_sha256"] == file_hash(physical)
    assert identity["kinematic_signature_sha256"] == signature_hash(kinematic_signature(physical))
    assert identity["solver_kinematic_signature_sha256"] == signature_hash(
        kinematic_signature(solver)
    )
    assert identity["kinematic_signature_sha256"] != identity["solver_kinematic_signature_sha256"]
    reverse = check_kinematic_equivalence(physical, solver, "g1")
    assert sorted(item["name"] for item in reverse["target_only_jointless_bodies"]) == MARKERS
    assert reverse["controlled_skeleton_sha256"] == identity["controlled_skeleton_sha256"]


KNEE = 'axis="0 1 0" pos="0 0 0.01"'


def _knee_on_extra_body(xml: str) -> str:
    joint = f'<joint name="left_knee_joint" type="hinge" {KNEE}/>'
    return xml.replace(
        joint,
        f'<body name="knee_marker">{joint}<geom type="sphere" size="0.01" mass="0.1"/></body>',
    )


@pytest.mark.parametrize(
    ("label", "target", "match"),
    [
        (
            "hinge_label",
            PHYSICAL.replace("left_knee_joint", "left_knee_pitch_joint"),
            "order joints differently",
        ),
        (
            "free_root_rest",
            PHYSICAL.replace('name="pelvis" pos="0 0 0.8"', 'name="pelvis" pos="0 0 0.9"'),
            "body 'pelvis' pos",
        ),
        (
            "free_root_body",
            PHYSICAL.replace('<body name="pelvis"', '<body name="base_link"'),
            "joint 'pelvis' body",
        ),
        ("hinge_rest", PHYSICAL.replace(KNEE, f'{KNEE} ref="0.2"'), "qpos0"),
        (
            "hinge_anchor",
            PHYSICAL.replace(KNEE, KNEE.replace("0.01", "0.02")),
            "joint 'left_knee_joint' pos",
        ),
        (
            "hinge_axis",
            PHYSICAL.replace('axis="0 1 0" range', 'axis="1 0 0" range'),
            "joint 'left_hip_pitch_joint' axis",
        ),
        (
            "jointless_ancestor_transform",
            PHYSICAL.replace(
                '<body name="torso_link" pos="0 0 0.2">',
                '<body name="torso_link" pos="0 0 0.2" quat="0.9998 0.0175 0 0">',
            ),
            "body 'torso_link' quat",
        ),
        (
            "unnamed_ancestor",
            PHYSICAL.replace('<body name="torso_link" pos="0 0 0.2">', '<body pos="0 0 0.2">'),
            "unnamed body",
        ),
        (
            "extra_ancestor_reparents_chain",
            _g1_like(root="floating_base_joint", markers=False, wrap_hip=True),
            "hip_mount",
        ),
        ("joint_on_extra_body", _knee_on_extra_body(PHYSICAL), "joint 'left_knee_joint' body"),
        (
            "extra_jointed_body",
            PHYSICAL.replace(
                '<body name="logo_link"',
                '<body name="finger"><joint name="finger_joint" axis="1 0 0"/>'
                '<geom type="sphere" size="0.01" mass="0.1"/></body><body name="logo_link"',
            ),
            "nq",
        ),
        (
            "shared_jointless_body",
            PHYSICAL.replace('"logo_link" pos="0.1 0 0.05"', '"logo_link" pos="0.1 0 0"'),
            "jointless body 'logo_link' pos",
        ),
    ],
)
def test_gmr_alias_and_markers_do_not_relax_the_skeleton(
    tmp_path: Path, label: str, target: str, match: str
) -> None:
    solver = _write(tmp_path / "solver.xml", GMR_SOLVER)
    changed = _write(tmp_path / f"{label}.xml", target)
    before = solver.read_bytes()
    with pytest.raises(InteractionBenchError, match=match):
        check_kinematic_equivalence(solver, changed, "g1")
    assert solver.read_bytes() == before


FAKE_GMR = '''
from pathlib import Path

import mujoco

CONSTRUCTED = []


class GeneralMotionRetargeting:
    """Stand-in solver: follows the source pelvis x position from the rest pose."""

    def __init__(self, src_human, tgt_robot, actual_human_height, verbose):
        CONSTRUCTED.append(tgt_robot)
        if tgt_robot != "toy":
            raise KeyError(tgt_robot)
        self.xml_file = str(Path(__file__).with_name("solver.xml"))
        self.model = mujoco.MjModel.from_xml_path(self.xml_file)

    def retarget(self, inputs):
        q = self.model.qpos0.copy()
        q[0] = inputs["pelvis"][0][0]
        return q
'''


def _install_fake_gmr(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, solver_xml: str) -> Path:
    import sys

    package = tmp_path / "solver_pkg" / "general_motion_retargeting"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text(FAKE_GMR)
    _write(package / "solver.xml", solver_xml)
    monkeypatch.syspath_prepend(str(package.parent))
    monkeypatch.delitem(sys.modules, "general_motion_retargeting", raising=False)
    return package


@pytest.fixture
def fake_gmr(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    return _install_fake_gmr(tmp_path, monkeypatch, SOLVER_XML)


def _request(tmp_path: Path, target_xml: str):
    import json
    from types import MappingProxyType

    from interactionbench.api import Model, RetargetRequest
    from interactionbench.files import directory_hash

    model_dir = tmp_path / "target"
    model_dir.mkdir()
    target = _write(model_dir / "g1.xml", target_xml)
    native = mujoco.MjModel.from_xml_path(str(target))
    model = Model(target, directory_hash(target), native.nq, native.nv, (), (), (), (3,))
    frames = 4
    source = tmp_path / "source.json"
    source.write_text(
        json.dumps(
            {
                "schema": "interactionbench.joint-motion.v1",
                "times_ns": [i * 20_000_000 for i in range(frames)],
                "actors": {
                    "g1": {
                        "joints": ["pelvis"],
                        "positions": [[[0.1 * i, 0.0, 0.9]] for i in range(frames)],
                        "rotations_wxyz": [[[1.0, 0.0, 0.0, 0.0]] for _ in range(frames)],
                    }
                },
            }
        )
    )
    return RetargetRequest(source, MappingProxyType({"g1": model}))


def test_gmr_prepare_records_both_model_identities(tmp_path: Path, fake_gmr: Path) -> None:
    from interactionbench_gmr.adapter import UPSTREAM_COMMIT, prepare

    from interactionbench.files import file_hash

    physical = SOLVER_XML.replace('forcerange="-1 1"', 'forcerange="-88 88"')
    request = _request(tmp_path, physical)
    reference = prepare(request, {"robot": "toy"}, tmp_path)
    track = reference.tracks["g1"]
    assert [round(target.qpos[0], 9) for target in track] == [0.0, 0.1, 0.2, 0.3]
    assert track[0].qvel[0] == pytest.approx(5.0)
    provenance = dict(reference.provenance)
    assert provenance["upstream"]["expected_revision"] == UPSTREAM_COMMIT
    assert provenance["upstream"]["revision_check"] == "unavailable"
    assert provenance["upstream"]["verified_revision"] is None
    assert provenance["upstream"]["package"]["source_sha256"]
    assert provenance["solver_model"] == {
        "path": "general_motion_retargeting/solver.xml",
        "relative_to": "upstream checkout",
        "sha256": file_hash(fake_gmr / "solver.xml"),
    }
    identity = provenance["target_models"]["g1"]
    assert identity["byte_identical"] is False
    assert identity["target_model_sha256"] == file_hash(request.models["g1"].path)
    assert provenance["settings"]["robot"] == "toy"


def test_gmr_prepare_records_free_root_alias_and_leaves_both_models_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from interactionbench_gmr.adapter import COMPATIBILITY, prepare

    from interactionbench.files import file_hash

    package = _install_fake_gmr(tmp_path, monkeypatch, GMR_SOLVER)
    solver_xml = package / "solver.xml"
    request = _request(tmp_path, PHYSICAL)
    target_xml = request.models["g1"].path
    before = (solver_xml.read_bytes(), target_xml.read_bytes())
    reference = prepare(request, {"robot": "toy"}, tmp_path)
    assert (solver_xml.read_bytes(), target_xml.read_bytes()) == before

    rest = mujoco.MjModel.from_xml_path(str(solver_xml)).qpos0.tolist()
    for index, target in enumerate(reference.tracks["g1"]):
        expected = [0.1 * index, *rest[1:]]
        assert list(target.qpos) == pytest.approx(expected, abs=1e-12)
    provenance = dict(reference.provenance)
    assert provenance["model_compatibility"] == COMPATIBILITY
    assert provenance["solver_model"]["sha256"] == file_hash(solver_xml)
    identity = provenance["target_models"]["g1"]
    assert identity["solver_model_sha256"] == file_hash(solver_xml)
    assert identity["target_model_sha256"] == file_hash(target_xml)
    assert identity["byte_identical"] is False
    [alias] = identity["free_joint_aliases"]
    assert (alias["solver_name"], alias["target_name"], alias["body"]) == (
        "pelvis",
        "floating_base_joint",
        "pelvis",
    )
    assert sorted(item["name"] for item in identity["solver_only_jointless_bodies"]) == MARKERS


def test_gmr_prepare_rejects_a_kinematically_different_target(
    tmp_path: Path, fake_gmr: Path
) -> None:
    from interactionbench_gmr.adapter import prepare

    request = _request(tmp_path, SOLVER_XML.replace('pos="0 0 -0.3"', 'pos="0 0 -0.35"'))
    with pytest.raises(InteractionBenchError, match="left_knee_link"):
        prepare(request, {"robot": "toy"}, tmp_path)


def test_gmr_rejects_a_checkout_at_another_revision_before_solving(
    tmp_path: Path, fake_gmr: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    from interactionbench_gmr import adapter

    other = "0" * 40
    seen: list[Path] = []

    def revision(root: Path) -> str:
        seen.append(root)
        return other

    monkeypatch.setattr(adapter, "git_revision", revision)
    request = _request(tmp_path, SOLVER_XML)
    with pytest.raises(InteractionBenchError, match=f"{other}.*{adapter.UPSTREAM_COMMIT}"):
        adapter.prepare(request, {"robot": "toy"}, tmp_path)
    assert seen == [fake_gmr.parent.resolve()]
    assert sys.modules["general_motion_retargeting"].CONSTRUCTED == []


def test_gmr_records_a_verified_pinned_revision(
    tmp_path: Path, fake_gmr: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from interactionbench_gmr import adapter

    monkeypatch.setattr(adapter, "git_revision", lambda root: adapter.UPSTREAM_COMMIT)
    reference = adapter.prepare(_request(tmp_path, SOLVER_XML), {"robot": "toy"}, tmp_path)
    upstream = dict(reference.provenance)["upstream"]
    assert upstream["verified_revision"] == adapter.UPSTREAM_COMMIT
    assert upstream["revision_check"] == "git"


def test_gmr_rejects_a_real_git_checkout_at_another_revision(
    tmp_path: Path, fake_gmr: Path
) -> None:
    import shutil
    import subprocess
    import sys

    from interactionbench_gmr.adapter import prepare

    git = shutil.which("git")
    if git is None:
        pytest.skip("git is not installed")
    checkout = fake_gmr.parent
    subprocess.run([git, "-C", str(checkout), "init", "-q"], capture_output=True, check=True)
    subprocess.run([git, "-C", str(checkout), "add", "."], capture_output=True, check=True)
    subprocess.run(
        [
            git,
            "-C",
            str(checkout),
            "-c",
            "user.name=test",
            "-c",
            "user.email=test@example.invalid",
            "-c",
            "commit.gpgsign=false",
            "commit",
            "-q",
            "-m",
            "stand-in",
        ],
        capture_output=True,
        check=True,
    )
    with pytest.raises(InteractionBenchError, match="not the pinned"):
        prepare(_request(tmp_path, SOLVER_XML), {"robot": "toy"}, tmp_path)
    assert sys.modules["general_motion_retargeting"].CONSTRUCTED == []


def test_gmr_solver_model_identity_is_upstream_relative(tmp_path: Path) -> None:
    from interactionbench_gmr.adapter import solver_model_identity

    from interactionbench.files import file_hash

    checkout = tmp_path / "GMR"
    model = _write_nested(checkout / "assets" / "unitree_g1" / "g1_mocap_29dof.xml", SOLVER_XML)
    identity = solver_model_identity(model, checkout)
    assert identity == {
        "path": "assets/unitree_g1/g1_mocap_29dof.xml",
        "relative_to": "upstream checkout",
        "sha256": file_hash(model),
    }
    assert str(tmp_path) not in repr(identity)
    outside = _write(tmp_path / "elsewhere.xml", SOLVER_XML)
    with pytest.raises(InteractionBenchError, match="outside the upstream checkout"):
        solver_model_identity(outside, checkout)


def _write_nested(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True)
    return _write(path, text)


BALL_XML = """
<mujoco>
  <worldbody>
    <body name="pelvis" pos="0 0 0.8">
      <freejoint name="floating_base_joint"/>
      <geom type="sphere" size="0.1" mass="5"/>
      <body name="left_hip_link" pos="0 0.06 -0.1">
        <joint name="left_hip_joint" type="ball"/>
        <geom type="capsule" size="0.03 0.1" mass="1"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""


def test_gmr_ball_joint_names_must_match(tmp_path: Path) -> None:
    ball = BALL_XML
    solver = _write(tmp_path / "solver.xml", ball)
    renamed = _write(
        tmp_path / "renamed.xml", ball.replace("left_hip_joint", "left_hip_ball_joint")
    )
    with pytest.raises(InteractionBenchError, match="order joints differently"):
        check_kinematic_equivalence(solver, renamed, "g1")
