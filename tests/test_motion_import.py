"""Raw InterHuman PKL import: security, timing, placement, kinematics and compatibility."""

import hashlib
import json
import math
import os
import pickle
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
import pytest
from core_fixtures import HINGE_XML
from motion_import_fixtures import (
    BONES,
    PERSON2_OFFSET,
    REST,
    RX90,
    clip_document,
    fake_blender,
    pose_person,
    rest_positions,
    rest_quaternions,
    write_pkl,
)

from interactionbench.api import InteractionBenchError, Target
from interactionbench.files import file_hash, read_json
from interactionbench.motion_import import (
    RECEIPT_SCHEMA,
    Extracted,
    MotionImportError,
    convert,
    find_blender,
    import_interhuman,
    import_lineage,
    load_interhuman,
    pipeline,
    read_receipt,
    skeleton,
    validate_joint_motion,
    write_retarget_setup,
)
from interactionbench.motion_import.interhuman import validate_interhuman
from interactionbench.motion_import.setups import RETARGETERS
from interactionbench.reference import Reference
from interactionbench.setup import SETUP_SCHEMA, Plugin

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


@pytest.mark.external_assets
def test_real_blender_import_preserves_frames_and_checks_generated_model(tmp_path: Path) -> None:
    path = os.environ.get("INTERHUMAN_PKL")
    if not path:
        pytest.skip("INTERHUMAN_PKL must name a locally obtained InterHuman clip")
    source = Path(path)
    original_hash = file_hash(source)
    clip = load_interhuman(source)
    result = import_interhuman(source, tmp_path / "imported", blender=os.environ.get("BLENDER"))
    receipt = read_receipt(result.receipt)
    motion = read_json(result.joint_motion)
    assert file_hash(source) == original_hash == receipt["source"]["sha256"]
    assert motion["times_ns"] == clip.times_ns()
    assert set(motion["actors"]) == {"person1", "person2"}
    assert all(len(actor["positions"]) == clip.frames for actor in motion["actors"].values())
    assert receipt["transforms"]["fk_check"]["passed"]
    assert receipt["transforms"]["mujoco_check"]["passed"]
    assert receipt["timing"]["frames"] == clip.frames
    assert receipt["timing"]["resampled"] is False
    assert receipt["addon"]["model_files"]


def _quat(vector: tuple[float, float, float]) -> np.ndarray:
    angle = math.sqrt(sum(v * v for v in vector))
    if angle == 0:
        return np.array([1.0, 0, 0, 0])
    axis = np.array(vector) / angle
    return np.array([math.cos(angle / 2), *(math.sin(angle / 2) * axis)])


def _extracted(document: dict[str, Any]) -> Extracted:
    """Pose the synthetic skeleton exactly as the stand-in Blender does."""
    clip = validate_interhuman(document)
    rest, rest_q = rest_positions(), rest_quaternions()
    posed = [
        pose_person(rest[i], rest_q[i], person.trans, person.smplh_poses())
        for i, person in enumerate(clip.persons)
    ]
    return Extracted(
        rest,
        rest_q,
        np.stack([p[0] for p in posed], axis=1),
        np.stack([p[1] for p in posed], axis=1),
        1,
    )


def _same_rotation(a: Any, b: Any) -> bool:
    return abs(abs(float(np.dot(np.asarray(a), np.asarray(b)))) - 1.0) < 1e-9


@pytest.fixture
def blender(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("FAKE_BLENDER_MODE", "ok")
    tools = tmp_path / "tools"
    tools.mkdir()
    return fake_blender(tools)


@pytest.fixture
def source(tmp_path: Path) -> Path:
    data = tmp_path / "data"
    data.mkdir()
    return write_pkl(data / "clip.pkl", clip_document())


@pytest.fixture
def imported(tmp_path: Path, source: Path, blender: Path) -> Path:
    pytest.importorskip("mujoco")
    result = import_interhuman(source, tmp_path / "out" / "clip", blender=blender, progress=print)
    return result.directory


# ---------------------------------------------------------------------------
# PKL schema and security
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("protocol", [2, 4, 5])
@pytest.mark.parametrize("scalar_types", [False, True])
def test_valid_pkl_loads_with_numpy_scalars_and_protocols(
    tmp_path: Path, protocol: int, scalar_types: bool
) -> None:
    path = write_pkl(
        tmp_path / "clip.pkl", clip_document(scalar_types=scalar_types), protocol=protocol
    )
    clip = load_interhuman(path)
    assert (clip.frames, clip.fps) == (5, 30.0)
    assert [p.key for p in clip.persons] == ["person1", "person2"]
    assert clip.persons[0].gender == "female"
    poses = clip.persons[0].smplh_poses()
    assert poses.shape == (5, 156)
    assert not poses[:, 66:].any(), "unrecorded finger channels must be explicit zeros"


class _Exploit:
    def __init__(self, marker: Path) -> None:
        self.marker = marker

    def __reduce__(self) -> tuple[Any, ...]:
        return (os.mkdir, (str(self.marker),))


@pytest.mark.parametrize("where", ["top", "nested"])
def test_executable_pickle_globals_are_rejected_before_running(tmp_path: Path, where: str) -> None:
    marker = tmp_path / "pwned"
    document: Any = clip_document()
    if where == "top":
        document = _Exploit(marker)
    else:
        document["person1"]["gender"] = _Exploit(marker)
    path = write_pkl(tmp_path / "evil.pkl", document)
    with pytest.raises(MotionImportError, match="Refusing pickled global"):
        load_interhuman(path)
    assert not marker.exists()


def test_builtin_eval_global_is_rejected(tmp_path: Path) -> None:
    # GLOBAL 'builtins eval', a string argument, REDUCE, STOP.
    payload = b"cbuiltins\neval\n(V1+1\ntR."
    path = tmp_path / "eval.pkl"
    path.write_bytes(payload)
    with pytest.raises(MotionImportError, match=r"builtins\.eval"):
        load_interhuman(path)


def test_truncated_pkl_is_reported(tmp_path: Path) -> None:
    data = pickle.dumps(clip_document())
    path = tmp_path / "short.pkl"
    path.write_bytes(data[: len(data) // 2])
    with pytest.raises(MotionImportError, match="Unreadable motion PKL"):
        load_interhuman(path)


def _edit(document: dict[str, Any], path: tuple[str, ...], value: Any) -> dict[str, Any]:
    target = document
    for key in path[:-1]:
        target = target[key]
    if value is KeyError:
        del target[path[-1]]
    else:
        target[path[-1]] = value
    return document


@pytest.mark.parametrize(
    ("path", "value", "match"),
    [
        (("frames",), KeyError, "missing"),
        (("person1", "pose_hand"), np.zeros((5, 90)), "unsupported"),
        (("extra",), 1, "unsupported"),
        (("frames",), 0, "positive"),
        (("frames",), 5.0, "integer"),
        (("frames",), True, "boolean"),
        (("frames",), 6, "expected shape"),
        (("mocap_framerate",), 0.0, "mocap_framerate"),
        (("mocap_framerate",), -30.0, "mocap_framerate"),
        (("mocap_framerate",), float("nan"), "mocap_framerate"),
        (("mocap_framerate",), float("inf"), "mocap_framerate"),
        (("mocap_framerate",), 5000.0, "mocap_framerate"),
        (("mocap_framerate",), "30", "real number"),
        (("mocap_framerate",), False, "boolean"),
        (("person1", "trans"), np.zeros((5, 2)), "expected shape"),
        (("person1", "pose_body"), np.zeros((5, 66)), "expected shape"),
        (("person1", "betas"), np.zeros(16), "expected shape"),
        (("person1", "trans"), [[0.0, 0.0, 0.0]] * 5, "NumPy array"),
        (("person1", "trans"), np.full((5, 3), np.nan), "non-finite"),
        (("person1", "trans"), np.zeros((5, 3), dtype=bool), "real numbers"),
        (("person1", "trans"), np.zeros((5, 3), dtype=complex), "real numbers"),
        (("person1", "trans"), np.array([[0.0, 0.0, 0.0]] * 5, dtype=object), "real numbers"),
        (("person1", "gender"), "robot", "gender"),
        (("person1", "gender"), 1, "string"),
        (("person2",), [], "dictionary"),
    ],
)
def test_invalid_documents_are_rejected(
    tmp_path: Path, path: tuple[str, ...], value: Any, match: str
) -> None:
    document = _edit(clip_document(), path, value)
    pkl = write_pkl(tmp_path / "bad.pkl", document)
    with pytest.raises(MotionImportError, match=match):
        load_interhuman(pkl)


def test_non_dictionary_document_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(MotionImportError, match="dictionary"):
        load_interhuman(write_pkl(tmp_path / "list.pkl", [1, 2, 3]))


@pytest.mark.parametrize(
    ("fps", "expected"),
    [
        (30.0, [0, 33_333_333, 66_666_667, 100_000_000, 133_333_333]),
        (20, [0, 50_000_000, 100_000_000, 150_000_000, 200_000_000]),
        (29.97, [0, 33_366_700, 66_733_400, 100_100_100, 133_466_800]),
    ],
)
def test_timestamps_follow_the_source_rate(fps: float, expected: list[int]) -> None:
    clip = validate_interhuman(clip_document(fps=fps))
    assert clip.times_ns() == expected


# ---------------------------------------------------------------------------
# Conversion conventions and kinematics
# ---------------------------------------------------------------------------


def test_rest_frame_placement_and_rotation_convention() -> None:
    pytest.importorskip("mujoco")
    document = clip_document()
    conversion = convert(validate_interhuman(document), _extracted(document))
    a = conversion.joint_motion["actors"]["person1"]
    b = conversion.joint_motion["actors"]["person2"]
    rotations_a = np.array(a["rotations_wxyz"])
    rotations_b = np.array(b["rotations_wxyz"])
    # Frame 0 of person 1 is the rest pose: every exported joint reads Rx(+90 deg).
    for rotation in rotations_a[0]:
        assert _same_rotation(rotation, RX90)
    # After turning 90 degrees about world z: Rz(90) * Rx(90) at the pelvis.
    turned = skeleton.qmul(_quat((0, 0, math.pi / 2)), np.array(RX90))
    assert _same_rotation(rotations_a[1, 0], turned)
    # Person 2 faces person 1: Rz(180) * Rx(90).
    facing = skeleton.qmul(_quat((0, 0, math.pi)), np.array(RX90))
    assert _same_rotation(rotations_b[0, 0], facing)

    # One shared floor shift: the lowest primitive (person 1's foot sphere) touches z=0.
    floor = conversion.transforms["floor_offset_z_m"]
    assert floor == pytest.approx(skeleton.LEAF_RADIUS_M - REST["left_foot"][2], abs=1e-9)
    positions_a = np.array(a["positions"])
    positions_b = np.array(b["positions"])
    assert positions_a[0, 0] == pytest.approx(np.add(REST["pelvis"], (0, 0, floor)))
    # Recorded translations are kept: the pelvis offset between persons is the source's.
    rest = rest_positions()
    expected = np.add(PERSON2_OFFSET, rest[1, 0] - rest[0, 0])
    for frame in range(positions_a.shape[0]):
        assert positions_b[frame, 0] - positions_a[frame, 0] == pytest.approx(expected)
    # Person 2 is 5 % larger, so its head stands higher.
    assert positions_b[0, BONES.index("head"), 2] > positions_a[0, BONES.index("head"), 2]


def test_fk_matches_blender_heads_and_mujoco() -> None:
    pytest.importorskip("mujoco")
    document = clip_document(frames=6)
    extracted = _extracted(document)
    conversion = convert(validate_interhuman(document), extracted)
    fk = conversion.transforms["fk_check"]
    assert fk["max_error_m"] < 1e-5
    mujoco_report = conversion.transforms["mujoco_check"]
    assert mujoco_report["passed"] is True
    assert (mujoco_report["nq"], mujoco_report["nv"]) == (182, 138)
    assert mujoco_report["max_position_error_m"] < 1e-9
    # The bent knee moves the ankle: FK is exercised, not just the rest pose.
    a = np.array(conversion.joint_motion["actors"]["person1"]["positions"])
    ankle = BONES.index("left_ankle")
    assert np.linalg.norm(a[-1, ankle] - a[0, ankle]) > 0.05


def test_source_model_puts_lowest_geom_on_the_floor() -> None:
    mujoco = pytest.importorskip("mujoco")
    document = clip_document()
    extracted = _extracted(document)
    conversion = convert(validate_interhuman(document), extracted)
    model = mujoco.MjModel.from_xml_string(conversion.source_xml)
    data = mujoco.MjData(model)
    deltas = skeleton.world_deltas(extracted.quaternions, extracted.rest_quaternions)
    for person, prefix in enumerate(("p1_", "p2_")):
        positions = conversion.joint_motion["actors"][f"person{person + 1}"]["positions"]
        root = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}root")
        address = model.jnt_qposadr[root]
        data.qpos[address : address + 3] = positions[0][0]
        data.qpos[address + 3 : address + 7] = deltas[0, person, 0]
    mujoco.mj_forward(model, data)
    lowest = math.inf
    capsule = int(mujoco.mjtGeom.mjGEOM_CAPSULE)
    for geom in range(model.ngeom):
        kind = int(model.geom_type[geom])
        if kind == int(mujoco.mjtGeom.mjGEOM_PLANE):
            continue
        rotation = data.geom_xmat[geom].reshape(3, 3)
        half = model.geom_size[geom][1] if kind == capsule else 0.0
        reach = abs(rotation[2, 2]) * half + model.geom_size[geom][0]
        lowest = min(lowest, data.geom_xpos[geom][2] - reach)
    # Frame 0 of person 2 differs from rest only by a yaw, so its joints stay at qpos0.
    assert lowest == pytest.approx(0.0, abs=1e-9)


def test_fk_disagreement_is_an_error() -> None:
    pytest.importorskip("mujoco")
    document = clip_document()
    extracted = _extracted(document)
    positions = extracted.positions.copy()
    positions[2, 1, BONES.index("left_wrist"), 0] += 0.005
    broken = Extracted(
        extracted.rest_positions, extracted.rest_quaternions, positions, extracted.quaternions, 1
    )
    with pytest.raises(MotionImportError, match="Forward kinematics"):
        convert(validate_interhuman(document), broken)


def test_rest_skeleton_in_another_frame_is_rejected() -> None:
    document = clip_document()
    extracted = _extracted(document)
    lying = Extracted(
        extracted.rest_positions[..., [0, 2, 1]],
        extracted.rest_quaternions,
        extracted.positions,
        extracted.quaternions,
        1,
    )
    with pytest.raises(MotionImportError, match="upright"):
        convert(validate_interhuman(document), lying)


# ---------------------------------------------------------------------------
# End-to-end import with a stand-in Blender
# ---------------------------------------------------------------------------


def test_import_writes_complete_outputs_and_receipt(imported: Path, source: Path) -> None:
    names = sorted(p.relative_to(imported).as_posix() for p in imported.rglob("*") if p.is_file())
    assert names == [
        "blender.log",
        "extracted.npz",
        "import-receipt.json",
        "inputs/person1.npz",
        "inputs/person2.npz",
        "joint-motion.json",
        "source-model.xml",
    ]
    receipt = read_receipt(imported / "import-receipt.json")
    assert receipt["source"]["sha256"] == file_hash(source)
    assert receipt["source"]["name"] == "clip.pkl"
    assert str(source.parent) not in json.dumps(receipt), "receipt must stay portable"
    for name, entry in receipt["outputs"].items():
        assert file_hash(imported / name) == entry["sha256"]
    timing = receipt["timing"]
    assert (timing["frames"], timing["source_fps"], timing["resampled"]) == (5, 30.0, False)
    assert timing["last_time_ns"] == 133_333_333
    assert receipt["hands"]["recorded"] is False
    body = receipt["actors"]["person1"]["blender_body"]
    assert body["shape"] == "source betas copied onto the add-on's body shape keys"
    assert "female" in body["gender"]
    assert receipt["actors"]["person2"]["body_prefix"] == "p2_"
    assert receipt["addon"]["model_files"] == ["data/model.blend"]
    assert receipt["blender"]["version_output"].startswith("Blender 0.0.0")
    assert receipt["blender"]["extraction_script_sha256"] == file_hash(pipeline.BLENDER_SCRIPT)
    assert "blender_extract.py" in receipt["converter"]["files_sha256"]
    assert any("SMPL+H" in note for note in receipt["body_model"]["limitations"])

    motion = read_json(imported / "joint-motion.json")
    validate_joint_motion(motion, ("person1", "person2"))
    assert motion["times_ns"] == [0, 33_333_333, 66_666_667, 100_000_000, 133_333_333]
    for person in ("person1", "person2"):
        with np.load(imported / "inputs" / f"{person}.npz", allow_pickle=False) as data:
            assert int(data["mocap_framerate"]) == 60
            assert float(data["source_mocap_framerate"]) == 30.0
            assert not data["poses"][:, 66:].any()


def test_import_leaves_the_source_unchanged(imported: Path, source: Path) -> None:
    assert pickle.dumps(clip_document(), protocol=4) == source.read_bytes()


def test_existing_output_is_never_overwritten(tmp_path: Path, source: Path, blender: Path) -> None:
    target = tmp_path / "taken"
    target.mkdir()
    with pytest.raises(MotionImportError, match="overwrite"):
        import_interhuman(source, target, blender=blender)
    assert list(target.iterdir()) == []


def test_output_created_concurrently_is_never_overwritten(
    tmp_path: Path, source: Path, blender: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An empty directory that appears after the early check survives publication."""
    pytest.importorskip("mujoco")
    parent = tmp_path / "out"
    target = parent / "clip"
    real = pipeline.publish_directory
    published: list[Path] = []

    def other_process_first(staging: Path, destination: Path) -> None:
        destination.mkdir()  # deterministic stand-in for a concurrent creator
        published.append(staging)
        real(staging, destination)

    monkeypatch.setattr(pipeline, "publish_directory", other_process_first)
    with pytest.raises(MotionImportError, match="appeared meanwhile"):
        import_interhuman(source, target, blender=blender)
    assert published, "the import reached publication"
    assert target.is_dir() and list(target.iterdir()) == [], "the other owner's directory stays"
    assert [p.name for p in parent.iterdir()] == ["clip"], "the staging directory is removed"


@pytest.mark.parametrize(
    ("mode", "match"),
    [
        ("crash", "Blender extraction failed"),
        ("no-report", "report"),
        ("short", "frames"),
        ("nan", "non-finite"),
        ("tilted", "upright"),
    ],
)
def test_failed_imports_leave_nothing_behind(
    tmp_path: Path,
    source: Path,
    blender: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    match: str,
) -> None:
    monkeypatch.setenv("FAKE_BLENDER_MODE", mode)
    parent = tmp_path / "out"
    with pytest.raises(MotionImportError, match=match):
        import_interhuman(source, parent / "clip", blender=blender)
    assert list(parent.iterdir()) == []
    assert source.read_bytes() == pickle.dumps(clip_document(), protocol=4)


def test_crash_reports_blender_log_tail(
    tmp_path: Path, source: Path, blender: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_BLENDER_MODE", "crash")
    with pytest.raises(MotionImportError, match="add-on not found"):
        import_interhuman(source, tmp_path / "clip", blender=blender)


def test_cli_import_motion(
    tmp_path: Path,
    source: Path,
    blender: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pytest.importorskip("mujoco")
    from interactionbench import cli

    output = tmp_path / "cli-out"
    argv = ["interactionbench", "import-motion", str(source), str(output)]
    argv += ["--blender", str(blender), "--actors", "lead", "follow"]
    monkeypatch.setattr("sys.argv", argv)
    assert cli.main() == 0
    assert capsys.readouterr().out.strip() == str(output.absolute())
    assert set(read_json(output / "joint-motion.json")["actors"]) == {"lead", "follow"}
    monkeypatch.setattr("sys.argv", argv)
    assert cli.main() == 2
    assert "overwrite" in capsys.readouterr().err


def test_blender_discovery(tmp_path: Path, blender: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert find_blender(blender) == blender
    with pytest.raises(MotionImportError, match="not found"):
        find_blender(tmp_path / "missing")
    monkeypatch.setattr(pipeline.shutil, "which", lambda name: str(blender))
    assert find_blender() == blender
    monkeypatch.setattr(pipeline.shutil, "which", lambda name: None)
    monkeypatch.setattr(pipeline.sys, "platform", "darwin")
    monkeypatch.setattr(pipeline, "MAC_BLENDER_LOCATIONS", (tmp_path / "nope", blender))
    assert find_blender() == blender
    monkeypatch.setattr(pipeline, "MAC_BLENDER_LOCATIONS", ())
    with pytest.raises(MotionImportError, match="--blender PATH"):
        find_blender()


def test_blender_script_ships_with_the_package() -> None:
    from importlib.resources import files

    script = files("interactionbench.motion_import") / "blender_extract.py"
    assert script.is_file()
    assert "smplx_add_animation" in script.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Compatibility with the current retargeters
# ---------------------------------------------------------------------------


def test_joint_motion_parses_in_the_gmr_adapter(imported: Path) -> None:
    gmr = pytest.importorskip("interactionbench_gmr.adapter")
    motion = read_json(imported / "joint-motion.json")
    for actor in ("person1", "person2"):
        joints, positions, rotations = gmr._human_track(
            motion["actors"][actor], len(motion["times_ns"]), actor
        )
        assert joints == BONES
        assert positions.shape == (5, 22, 3) and rotations.shape == (5, 22, 4)


def test_joint_motion_and_source_model_work_with_omniretarget(imported: Path) -> None:
    adapter = pytest.importorskip("interactionbench_omni.adapter")
    worker = pytest.importorskip("interactionbench_omni.worker")
    motion = read_json(imported / "joint-motion.json")
    receipt = read_receipt(imported / "import-receipt.json")
    prefixes = receipt["transforms"]["source_model"]["body_prefixes"]
    demo = list(worker.SOURCE_TO_SMPLX.values())
    for actor in ("person1", "person2"):
        joints, positions = adapter._positions(motion["actors"][actor], 5, actor)
        mapped = worker._extract_smplx_positions(positions, joints, demo)
        assert mapped.shape == (5, 22, 3)
    stature = worker._measure_source_stature(
        str(imported / "source-model.xml"), [prefixes["person1"], prefixes["person2"]]
    )
    short, tall = stature["actor_heights_m"]
    assert 1.5 < short < 2.0
    assert tall == pytest.approx(short * 1.05, rel=0.02)


# ---------------------------------------------------------------------------
# Generated setups and raw-input lineage after retargeting
# ---------------------------------------------------------------------------


def _stage_joint_model(setup_dir: Path) -> str:
    model = setup_dir / "models" / "joint_model" / "joint_model.xml"
    model.parent.mkdir(parents=True)
    model.write_text(HINGE_XML, encoding="utf-8")
    return "models/joint_model/joint_model.xml"


def test_retarget_setup_writes_loadable_setups(imported: Path, tmp_path: Path) -> None:
    from interactionbench.setup import load_setup

    root = tmp_path / "setup"
    model = _stage_joint_model(root)
    retarget, tracking = write_retarget_setup(
        imported,
        root,
        retargeter="omni",
        model=model,
        venv_python="solver-venv/bin/python",
        holosoma_root="upstream/holosoma",
        timestep_ns=5_000_000,
    )
    loaded = load_setup(retarget)
    assert loaded.retargeter is not None
    settings = loaded.retargeter.settings
    assert settings["actor_prefixes"] == {"person1": "p1_", "person2": "p2_"}
    assert settings["source_model"] == "source/source-model.xml"
    assert (root / settings["source_model"]).is_file()
    assert loaded.ticks == math.ceil(133_333_333 / 5_000_000)
    assert set(loaded.actors) == {"person1", "person2"}
    assert tracking.name == "setup.json" and retarget.name == "retarget.json"
    for document in (read_json(retarget), read_json(tracking)):
        assert document["schema"] == SETUP_SCHEMA
        assert document["simulation"] == {"timestep_ns": 5_000_000, "ticks": loaded.ticks}
    assert read_json(tracking)["reference"] == "reference.json"
    for name in ("joint-motion.json", "source-model.xml", "import-receipt.json"):
        assert file_hash(root / "source" / name) == file_hash(imported / name)
    with pytest.raises(MotionImportError, match="overwrite"):
        write_retarget_setup(imported, root, retargeter="gmr", model=model)


def test_retarget_setup_refuses_unstaged_model_and_edited_motion(
    imported: Path, tmp_path: Path
) -> None:
    with pytest.raises(MotionImportError, match="Stage the target model"):
        write_retarget_setup(imported, tmp_path / "e1", retargeter="gmr", model="g1/g1.xml")
    with pytest.raises(MotionImportError, match="venv_python"):
        write_retarget_setup(
            imported, tmp_path / "e2", retargeter="omni", model=_stage_joint_model(tmp_path / "e2")
        )
    motion = imported / "joint-motion.json"
    motion.write_text(motion.read_text() + " ")
    with pytest.raises(MotionImportError, match="differs from the import receipt"):
        write_retarget_setup(
            imported, tmp_path / "e3", retargeter="gmr", model=_stage_joint_model(tmp_path / "e3")
        )


def test_raw_input_lineage_survives_retargeting(
    imported: Path,
    tmp_path: Path,
    source: Path,
    monkeypatch: pytest.MonkeyPatch,
    mock_identity: None,
) -> None:
    from interactionbench import cli
    from interactionbench.execution import prepare

    root = tmp_path / "setup"
    retarget, tracking = write_retarget_setup(
        imported, root, retargeter="gmr", model=_stage_joint_model(root)
    )

    def fake_retargeter(plugin: Plugin) -> Any:
        def solve(request: Any, settings: Any, directory: Path) -> Reference:
            tracks = {actor: (Target((0.1,), (0.0,)),) for actor in request.models}
            return Reference((0,), MappingProxyType(tracks), {"solver": "fake"})

        return solve

    monkeypatch.setattr("interactionbench.execution.retargeter", fake_retargeter)
    with prepare(retarget) as prepared:
        assert prepared.reference is not None
        lineage = dict(prepared.reference.provenance)["source"]["import"]
    assert lineage["status"] == "matched"
    assert lineage["raw_source"]["sha256"] == file_hash(source)
    assert lineage["receipt_sha256"] == file_hash(root / "source" / "import-receipt.json")

    reference = root / "reference.json"
    monkeypatch.setattr("sys.argv", ["interactionbench", "prepare", str(retarget), str(reference)])
    assert cli.main() == 0
    with prepare(tracking) as tracked:
        assert tracked.reference is not None
        kept = dict(tracked.reference.provenance)["source"]["import"]
    assert kept["raw_source"]["sha256"] == file_hash(source)

    motion = root / "source" / "joint-motion.json"
    motion.write_text(motion.read_text() + " ")
    with prepare(retarget) as edited:
        assert edited.reference is not None
        stale = dict(edited.reference.provenance)["source"]["import"]
    assert stale["status"] == "source_differs_from_receipt"
    assert "raw_source" not in stale


def _receipt_for(motion: Path, raw_sha256: str) -> bytes:
    document = {
        "schema": RECEIPT_SCHEMA,
        "status": "complete",
        "source": {"name": "clip.pkl", "sha256": raw_sha256},
        "outputs": {motion.name: {"sha256": file_hash(motion)}},
    }
    return (json.dumps(document, sort_keys=True) + "\n").encode()


def test_lineage_hash_and_contents_come_from_one_receipt_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    motion = tmp_path / "joint-motion.json"
    motion.write_text("{}", encoding="utf-8")
    receipt = tmp_path / "import-receipt.json"
    first, second = _receipt_for(motion, "a" * 64), _receipt_for(motion, "b" * 64)
    receipt.write_bytes(first)
    reads: list[str] = []
    read_bytes, read_text = Path.read_bytes, Path.read_text

    def swap_after(read: Any) -> Any:
        def wrapped(self: Path, *args: Any, **kwargs: Any) -> Any:
            content = read(self, *args, **kwargs)
            if self == receipt:
                reads.append(read.__name__)
                receipt.write_bytes(second)  # another writer replaces the receipt meanwhile
            return content

        return wrapped

    monkeypatch.setattr(Path, "read_bytes", swap_after(read_bytes))
    monkeypatch.setattr(Path, "read_text", swap_after(read_text))
    lineage = import_lineage(motion, file_hash(motion))
    monkeypatch.undo()
    assert len(reads) == 1, f"the receipt is read once, not {reads}"
    assert lineage is not None and lineage["status"] == "matched"
    assert lineage["receipt_sha256"] == hashlib.sha256(first).hexdigest()
    assert lineage["raw_source"]["sha256"] == "a" * 64
    assert lineage["import"] == json.loads(first)


@pytest.mark.parametrize(
    ("payload", "match"),
    [
        (b'{"schema": "\xff"}', "not UTF-8 text .*offset 12.*import the motion again"),
        (b'{"schema": ', "not valid JSON.*import the motion again"),
        (b'{"schema": 1, "schema": 2}', "duplicate key"),
    ],
)
def test_malformed_receipts_are_reported_with_a_remedy(
    tmp_path: Path, payload: bytes, match: str
) -> None:
    motion = tmp_path / "joint-motion.json"
    motion.write_text("{}", encoding="utf-8")
    (tmp_path / "import-receipt.json").write_bytes(payload)
    with pytest.raises(InteractionBenchError, match=match):
        import_lineage(motion, file_hash(motion))
    with pytest.raises(InteractionBenchError, match=match):
        read_receipt(tmp_path / "import-receipt.json")


# ---------------------------------------------------------------------------
# Controller selection is independent of import and retargeting
# ---------------------------------------------------------------------------

YAHMP_SETTINGS = {"model": "policies/g1_yahmp.onnx"}
OMNI_PATHS = {"venv_python": "solver-venv/bin/python", "holosoma_root": "upstream/holosoma"}


def _write(imported: Path, root: Path, retargeter: str, **options: Any) -> tuple[Any, Any]:
    paths = write_retarget_setup(
        imported,
        root,
        retargeter=retargeter,
        model=_stage_joint_model(root),
        **(OMNI_PATHS if retargeter == "omni" else {}),
        **options,
    )
    return read_json(paths[0]), read_json(paths[1])


def test_retarget_setup_default_pd_is_backward_compatible(imported: Path, tmp_path: Path) -> None:
    from interactionbench.setup import load_setup

    retarget, tracking = _write(imported, tmp_path / "default", "omni")
    for document in (retarget, tracking):
        assert document["controller"] == {"name": "pd", "settings": {"kp": 30.0, "kd": 2.0}}
        assert "grouping" not in document
    # setup.json needs the prepared reference.json, which does not exist yet; the
    # retargeting setup carries the same controller and grouping fields and loads now.
    shared = {k: v for k, v in retarget.items() if k != "retargeter"}
    assert shared == {k: v for k, v in tracking.items() if k != "reference"}
    loaded = load_setup(tmp_path / "default" / "retarget.json")
    assert loaded.grouping == "together"
    assert (loaded.controller.name, loaded.controller.settings) == ("pd", {"kp": 30.0, "kd": 2.0})

    retarget, tracking = _write(imported, tmp_path / "gains", "gmr", kp=12.5, kd=0.5)
    for document in (retarget, tracking):
        assert document["controller"] == {"name": "pd", "settings": {"kp": 12.5, "kd": 0.5}}
    _, partial = _write(imported, tmp_path / "kp-only", "gmr", kp=7.0)
    assert partial["controller"]["settings"] == {"kp": 7.0, "kd": 2.0}
    with pytest.raises(MotionImportError, match="finite and nonnegative"):
        _write(imported, tmp_path / "bad-gain", "gmr", kd=-1.0)


@pytest.mark.parametrize(
    ("gains", "expected"),
    [
        ({"kp": 12, "kd": 0}, {"kp": 12, "kd": 0}),
        ({"kp": 0.0}, {"kp": 0.0, "kd": 2.0}),
        ({"kd": 1e6}, {"kp": 30.0, "kd": 1e6}),
        ({"kp": np.float64(4.5)}, {"kp": 4.5, "kd": 2.0}),
    ],
)
def test_valid_int_and_float_pd_gains_are_written_as_given(
    imported: Path, tmp_path: Path, gains: dict[str, Any], expected: dict[str, Any]
) -> None:
    from interactionbench.setup import load_setup

    root = tmp_path / "setup"
    retarget, tracking = _write(imported, root, "gmr", **gains)
    for document in (retarget, tracking):
        assert document["controller"] == {"name": "pd", "settings": expected}
        for key, value in expected.items():
            assert type(document["controller"]["settings"][key]) is type(value)
    loaded = load_setup(root / "retarget.json")
    assert (loaded.controller.name, loaded.controller.settings) == ("pd", expected)


BAD_GAINS = [
    True,
    False,
    "10",
    "",
    b"1",
    object(),
    [1.0],
    {"value": 1.0},
    1 + 0j,
    np.int64(3),
    np.bool_(True),
    float("nan"),
    float("inf"),
    -math.inf,
    10**400,
    -1,
    -0.5,
    -1e-12,
]


@pytest.mark.parametrize("key", ["kp", "kd"])
@pytest.mark.parametrize("value", BAD_GAINS, ids=lambda value: type(value).__name__)
def test_invalid_default_pd_gains_are_rejected_before_any_output(
    imported: Path, tmp_path: Path, key: str, value: Any
) -> None:
    root = tmp_path / "setup"
    with pytest.raises(MotionImportError, match="kp and kd must be finite and nonnegative"):
        write_retarget_setup(imported, root, retargeter="gmr", model="g1/g1.xml", **{key: value})
    assert not root.exists()
    # The same check applies when the model is staged and output would otherwise be written.
    staged = tmp_path / "staged"
    model = _stage_joint_model(staged)
    with pytest.raises(MotionImportError, match="kp and kd must be finite and nonnegative"):
        write_retarget_setup(imported, staged, retargeter="gmr", model=model, **{key: value})
    assert sorted(p.name for p in staged.iterdir()) == ["models"]


@pytest.mark.parametrize("value", [True, "10", float("nan"), -1.0], ids=str)
def test_invalid_gains_never_reach_another_controller(
    imported: Path, tmp_path: Path, value: Any
) -> None:
    root = tmp_path / "setup"
    model = _stage_joint_model(root)
    for options in (
        {"controller": "yahmp", "controller_settings": YAHMP_SETTINGS},
        {"controller": "pd", "controller_settings": {"kp": 5}},
    ):
        with pytest.raises(MotionImportError, match="kp and kd"):
            write_retarget_setup(imported, root, retargeter="gmr", model=model, kp=value, **options)
    assert sorted(p.name for p in root.iterdir()) == ["models"]


@pytest.mark.parametrize("retargeter", RETARGETERS)
@pytest.mark.parametrize(
    ("controller", "settings"),
    [
        ("yahmp", YAHMP_SETTINGS),
        ("lab_tracker", {"gains": {"hip": [1, 2.5]}, "enabled": True, "note": None}),
        ("constant", {}),
    ],
)
def test_any_controller_tracks_the_same_retargeting_recipe(
    imported: Path, tmp_path: Path, retargeter: str, controller: str, settings: dict[str, Any]
) -> None:
    from interactionbench.setup import load_setup

    pd_retarget, pd_tracking = _write(imported, tmp_path / "pd", retargeter)
    root = tmp_path / controller
    retarget, tracking = _write(
        imported,
        root,
        retargeter,
        controller=controller,
        controller_settings=settings,
        grouping="per_actor",
    )
    # Settings pass through unchanged; PD gains are never injected.
    for document in (retarget, tracking):
        assert document["controller"] == {"name": controller, "settings": settings}
        assert document["grouping"] == "per_actor"
    # Retargeting and source data do not depend on the controller.
    assert retarget["retargeter"] == pd_retarget["retargeter"]
    assert retarget["source"] == pd_retarget["source"] == "source/joint-motion.json"
    for name in ("joint-motion.json", "source-model.xml", "import-receipt.json"):
        assert file_hash(root / "source" / name) == file_hash(tmp_path / "pd" / "source" / name)
    without_controller = {"controller", "grouping"}
    shared = {k: v for k, v in tracking.items() if k not in without_controller}
    assert shared == {k: v for k, v in pd_tracking.items() if k not in without_controller}
    loaded = load_setup(root / "retarget.json")
    assert (loaded.controller.name, loaded.controller.settings) == (controller, settings)
    assert loaded.grouping == "per_actor"


def test_controller_settings_are_detached_from_the_caller(imported: Path, tmp_path: Path) -> None:
    settings: dict[str, Any] = {"model": "policies/g1_yahmp.onnx", "extra": {"a": 1}}
    _, tracking = _write(
        imported, tmp_path / "e", "omni", controller="yahmp", controller_settings=settings
    )
    settings["extra"]["a"] = 2
    expected = {"model": "policies/g1_yahmp.onnx", "extra": {"a": 1}}
    assert tracking["controller"] == {"name": "yahmp", "settings": expected}
    assert "grouping" not in tracking


def test_explicit_pd_settings_are_written_without_defaults(imported: Path, tmp_path: Path) -> None:
    _, tracking = _write(
        imported, tmp_path / "e", "gmr", controller="pd", controller_settings={"kp": 5}
    )
    assert tracking["controller"] == {"name": "pd", "settings": {"kp": 5}}


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"controller": "yahmp", "kp": 10.0}, "kp and kd only set"),
        ({"controller": "yahmp", "controller_settings": YAHMP_SETTINGS, "kd": 1.0}, "kp and kd"),
        ({"controller_settings": {"kp": 1.0}, "kp": 2.0}, "kp and kd only set"),
        ({"controller": "yahmp", "controller_settings": [1, 2]}, "must be a JSON object"),
        ({"controller": "yahmp", "controller_settings": "{}"}, "must be a JSON object"),
        ({"controller": "x", "controller_settings": {"g": float("nan")}}, "finite JSON"),
        ({"controller": "x", "controller_settings": {"g": [float("inf")]}}, "finite JSON"),
        ({"controller": "x", "controller_settings": {"g": {"h": -math.inf}}}, "finite JSON"),
        ({"controller": "x", "controller_settings": {1: "one"}}, "string keys"),
        ({"controller": "x", "controller_settings": {"g": (1, 2)}}, "string keys"),
        ({"controller": "x", "controller_settings": {"g": {1, 2}}}, "finite JSON"),
        ({"controller": "x", "controller_settings": {"g": object()}}, "finite JSON"),
        ({"controller": ""}, "controller.name must be a short identifier"),
        ({"controller": "../yahmp"}, "controller.name must be a short identifier"),
        ({"controller": "two words"}, "controller.name must be a short identifier"),
        ({"controller": None}, "controller.name must be a short identifier"),
        ({"grouping": "pairs"}, "grouping must be together or per_actor"),
        ({"grouping": ""}, "grouping must be together or per_actor"),
    ],
)
def test_invalid_controller_options_are_rejected_before_any_output(
    imported: Path, tmp_path: Path, options: dict[str, Any], message: str
) -> None:
    from interactionbench.api import InteractionBenchError

    root = tmp_path / "setup"
    with pytest.raises(InteractionBenchError, match=message):
        write_retarget_setup(
            imported, root, retargeter="omni", model="g1/g1.xml", **OMNI_PATHS, **options
        )
    assert not root.exists()


def test_one_prepared_reference_is_shared_by_pd_and_another_controller(
    imported: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mock_identity: None
) -> None:
    import shutil

    from interactionbench import cli
    from interactionbench.execution import prepare

    def fake_retargeter(plugin: Plugin) -> Any:
        def solve(request: Any, settings: Any, directory: Path) -> Reference:
            tracks = {actor: (Target((0.1,), (0.0,)),) for actor in request.models}
            return Reference((0,), MappingProxyType(tracks), {"solver": "fake"})

        return solve

    monkeypatch.setattr("interactionbench.execution.retargeter", fake_retargeter)
    pd_root, other_root = tmp_path / "pd", tmp_path / "yahmp"
    _write(imported, pd_root, "omni")
    _write(
        imported,
        other_root,
        "omni",
        controller="yahmp",
        controller_settings=YAHMP_SETTINGS,
        grouping="per_actor",
    )
    # Preparing either retarget.json yields the same reference: controller choice is
    # not an input to retargeting.
    documents = []
    for root in (pd_root, other_root):
        with prepare(root / "retarget.json") as prepared:
            assert prepared.reference is not None
            documents.append(prepared.reference.serialize(prepared.simulation.models))
    assert documents[0] == documents[1]

    # Prepare once, copy the identical bytes, and load it under both controllers.
    reference = pd_root / "reference.json"
    argv = ["interactionbench", "prepare", str(pd_root / "retarget.json"), str(reference)]
    monkeypatch.setattr("sys.argv", argv)
    assert cli.main() == 0
    shutil.copyfile(reference, other_root / "reference.json")
    assert file_hash(other_root / "reference.json") == file_hash(reference)
    tracked = []
    for root in (pd_root, other_root):
        with prepare(root / "setup.json") as prepared:
            assert prepared.reference is not None
            models = prepared.simulation.models
            tracked.append((prepared.setup.controller.name, prepared.reference.serialize(models)))
    assert [name for name, _ in tracked] == ["pd", "yahmp"]
    assert tracked[0][1] == tracked[1][1] == documents[0]


def _cli(monkeypatch: pytest.MonkeyPatch, *argv: str) -> int:
    from interactionbench import cli

    monkeypatch.setattr("sys.argv", ["interactionbench", "retarget-setup", *argv])
    return cli.main()


def test_cli_retarget_setup_selects_controller_and_grouping(
    imported: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root = tmp_path / "yahmp"
    model = _stage_joint_model(root)
    options = {
        "--retargeter": "omni",
        "--model": model,
        "--venv-python": "solver-venv/bin/python",
        "--holosoma-root": "upstream/holosoma",
        "--controller": "yahmp",
        "--controller-settings": '{"model":"policies/g1_yahmp.onnx"}',
        "--grouping": "per_actor",
    }
    flags = [item for pair in options.items() for item in pair]
    assert _cli(monkeypatch, str(imported), str(root), *flags) == 0
    printed = capsys.readouterr().out.split()
    assert printed == [str(root.resolve() / name) for name in ("retarget.json", "setup.json")]
    for name in ("retarget.json", "setup.json"):
        document = read_json(root / name)
        assert document["controller"] == {"name": "yahmp", "settings": YAHMP_SETTINGS}
        assert document["grouping"] == "per_actor"
    assert read_json(root / "retarget.json")["retargeter"]["name"] == "omni"


def test_cli_retarget_setup_defaults_and_pd_gains(
    imported: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "default"
    argv = [str(imported), str(root), "--retargeter", "gmr", "--model", _stage_joint_model(root)]
    assert _cli(monkeypatch, *argv) == 0
    document = read_json(root / "setup.json")
    assert document["controller"] == {"name": "pd", "settings": {"kp": 30.0, "kd": 2.0}}
    assert "grouping" not in document

    root = tmp_path / "gains"
    model = _stage_joint_model(root)
    argv = [str(imported), str(root), "--retargeter", "gmr", "--model", model]
    assert _cli(monkeypatch, *argv, "--kp", "12", "--kd", "0.5", "--grouping", "together") == 0
    document = read_json(root / "setup.json")
    assert document["controller"] == {"name": "pd", "settings": {"kp": 12.0, "kd": 0.5}}
    assert document["grouping"] == "together"


YAHMP_WITH = ["--controller", "yahmp", "--controller-settings"]


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ([*YAHMP_WITH, '{"model": NaN}'], "--controller-settings is not valid JSON"),
        ([*YAHMP_WITH, '{"g": 1e999}'], "--controller-settings is not valid JSON"),
        ([*YAHMP_WITH, '{"a": 1, "a": 2}'], "duplicate key"),
        ([*YAHMP_WITH, "{model:"], "--controller-settings is not valid JSON"),
        ([*YAHMP_WITH, "[1]"], "controller settings must be a JSON object"),
        (["--controller", "yahmp", "--kp", "10"], "kp and kd only set"),
        (["--controller", "bad/name"], "short identifier"),
        (["--kp", "nan"], "kp and kd must be finite and nonnegative; kp=nan"),
        (["--kd", "inf"], "kp and kd must be finite and nonnegative; kd=inf"),
        (["--kp", "1e999"], "kp and kd must be finite and nonnegative; kp=inf"),
        (["--kd=-inf"], "kp and kd must be finite and nonnegative; kd=-inf"),
        (["--kp=-1"], "kp and kd must be finite and nonnegative; kp=-1.0"),
        (["--kd", "-0.25"], "kp and kd must be finite and nonnegative; kd=-0.25"),
        (["--controller", "yahmp", "--kp", "nan"], "kp and kd must be finite"),
    ],
)
def test_cli_rejects_invalid_controller_options_without_output(
    imported: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    extra: list[str],
    message: str,
) -> None:
    root = tmp_path / "setup"
    argv = [str(imported), str(root), "--retargeter", "gmr", "--model", "g1/g1.xml"]
    assert _cli(monkeypatch, *argv, *extra) == 2
    assert message in capsys.readouterr().err
    assert not root.exists()


@pytest.mark.parametrize("value", ["true", "False", "ten", "", "[1]"])
def test_cli_non_numeric_gains_are_rejected_without_output(
    imported: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    value: str,
) -> None:
    root = tmp_path / "setup"
    model = _stage_joint_model(root)
    argv = [str(imported), str(root), "--retargeter", "gmr", "--model", model]
    for flag in ("--kp", "--kd"):
        with pytest.raises(SystemExit) as raised:
            _cli(monkeypatch, *argv, f"{flag}={value}")
        assert raised.value.code == 2
        assert "invalid float value" in capsys.readouterr().err
    assert sorted(p.name for p in root.iterdir()) == ["models"]


def test_cli_grouping_choices_are_the_setup_schema(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from interactionbench.cli import _parser
    from interactionbench.setup import GROUPINGS, grouping_name

    base = ["retarget-setup", "in", "out", "--retargeter", "gmr", "--model", "m.xml"]
    for value in GROUPINGS:
        assert grouping_name(_parser().parse_args([*base, "--grouping", value]).grouping) == value
    parsed = _parser().parse_args(base)
    assert (parsed.controller, parsed.controller_settings, parsed.grouping) == ("pd", None, None)
    assert (parsed.kp, parsed.kd) == (None, None)
    argv = [str(tmp_path / "in"), str(tmp_path / "out"), "--retargeter", "gmr", "--model", "m.xml"]
    with pytest.raises(SystemExit) as raised:
        _cli(monkeypatch, *argv, "--grouping", "pairs")
    assert raised.value.code == 2
    assert "per_actor" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()
