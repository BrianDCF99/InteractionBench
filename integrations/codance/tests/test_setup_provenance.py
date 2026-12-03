"""Generate a complete export-shaped fixture; no licensed clip or policy is needed."""

import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
import pytest
from codance_fixtures import robot_xml
from interactionbench_codance.setup_demo import CONVENTIONS, setup

from interactionbench.api import InteractionBenchError
from interactionbench.files import directory_hash, file_hash, read_json


def _export(root: Path) -> Path:
    root.mkdir()
    models = {}
    for actor in ("robot", "partner"):
        folder = root / "models" / actor
        folder.mkdir(parents=True)
        path = folder / "model.xml"
        path.write_text(robot_xml(joints=("left_wrist_yaw", "right_wrist_yaw")))
        model = mujoco.MjModel.from_xml_path(str(path))
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        names = [model.body(i).name for i in range(1, model.nbody)]
        models[actor] = {
            "xml": path.relative_to(root).as_posix(),
            "initial_q": model.qpos0.tolist(),
            "initial_v": [0.0] * model.nv,
            "joint_names": ["left_wrist_yaw", "right_wrist_yaw"],
            "body_names": names,
            "directory_sha256": directory_hash(path),
        }
    (root / "motion").mkdir()
    files = {"checkpoint": "policy.onnx"}
    (root / "policy.onnx").write_bytes(b"setup copies policy bytes without evaluating them")
    for name in ("free_motion", "robot_motion", "human_motion"):
        member = f"motion/{name}.npz"
        files[name + "_file"] = member
        np.savez_compressed(
            root / member,
            fps=np.array([50]),
            joint_pos=np.zeros((487, 2)),
            joint_vel=np.zeros((487, 2)),
            body_pos_w=np.tile(data.xpos[1:], (487, 1, 1)),
            body_quat_w=np.tile(data.xquat[1:], (487, 1, 1)),
            body_lin_vel_w=np.zeros((487, len(names), 3)),
            body_ang_vel_w=np.zeros((487, len(names), 3)),
        )
    files["contact_file"] = "motion/contact.npz"
    np.savez_compressed(
        root / files["contact_file"],
        slot_link_names=np.array(["left_wrist_yaw_link", "right_wrist_yaw_link"]),
        robot_stiffness=np.ones((487, 2)),
        robot_rot_stiffness=np.ones((487, 2)),
        event_link_name=np.array(["left_wrist_yaw_link"]),
        event_f_start=np.array([1]),
        event_f_end=np.array([486]),
        event_k_ff=np.array([1.0]),
        event_k_rot_ff=np.array([1.0]),
        setpoint_pos=np.zeros((487, 2, 3)),
        setpoint_quat=np.tile([1.0, 0.0, 0.0, 0.0], (487, 2, 1)),
    )
    (root / "UPSTREAM_LICENSE").write_text("synthetic test license")
    manifest = {
        "schema": "interactionbench.codance_export.v3",
        "clip_name": "ml_human_fwd_s3",
        "upstream_commit": "a" * 40,
        "placement_offset": [0.0, 0.0, 0.0],
        "models": models,
        "files": files,
        "file_sha256": {key: file_hash(root / name) for key, name in files.items()},
        "license_sha256": file_hash(root / "UPSTREAM_LICENSE"),
        "exporter": {"file": "fixture-exporter.py", "sha256": "b" * 64},
        "checkpoint_source": {"relationship": "synthetic fixture, no policy correspondence claim"},
        "mujoco_options": {
            "timestep": 0.005,
            "solver": "newton",
            "tolerance": 1e-8,
            "ls_tolerance": 0.01,
            "ccd_iterations": 50,
            "disableflags": [],
            "enableflags": [],
            "integrator": "implicitfast",
            "iterations": 20,
            "ls_iterations": 20,
            "cone": "elliptic",
            "jacobian": "auto",
            "impratio": 1.0,
        },
    }
    (root / "export.json").write_text(json.dumps(manifest))
    return root


def test_generated_reference_identifies_every_consumed_source_and_converter(tmp_path: Path):
    source = _export(tmp_path / "export")
    destination = setup(source, tmp_path / "demo").parent
    reference = read_json(destination / "reference.json")
    provenance = reference["provenance"]
    assert provenance["source"]["manifest"]["sha256"] == file_hash(source / "export.json")
    assert provenance["source"]["upstream_commit"] == "a" * 40
    assert provenance["source"]["export_hash_verification"] == "verified"
    for item in provenance["source"]["files"].values():
        assert item["sha256"] == file_hash(source / item["path"])
    for actor, item in provenance["source"]["models"].items():
        assert item["directory_sha256"] == reference["actors"][actor]["model_sha256"]
    assert provenance["converter"]["identity"]["module_sha256"]
    assert provenance["converter"]["identity"]["source_sha256"]
    assert provenance["converter"]["conventions"] == CONVENTIONS
    for name, item in provenance["generated_assets"].items():
        assert item["sha256"] == file_hash(destination / name)
    assert str(tmp_path) not in json.dumps(provenance), "generated lineage is path-independent"
    assert len(reference["times_ns"]) == 487
    assert read_json(destination / "setup.json")["simulation"]["ticks"] == 1940


@pytest.mark.parametrize("kind", ["motion", "checkpoint", "model", "license"])
def test_changed_export_input_is_rejected_and_partial_setup_is_removed(tmp_path: Path, kind: str):
    source = _export(tmp_path / "export")
    if kind == "motion":
        path = source / "motion/free_motion.npz"
    elif kind == "checkpoint":
        path = source / "policy.onnx"
    elif kind == "license":
        path = source / "UPSTREAM_LICENSE"
    else:
        path = source / "models/robot/model.xml"
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(InteractionBenchError, match="recorded in export"):
        setup(source, tmp_path / "demo")
    assert not (tmp_path / "demo").exists()


def test_previous_export_has_honest_captured_lineage_without_fabricated_exporter(tmp_path: Path):
    source = _export(tmp_path / "export")
    manifest = read_json(source / "export.json")
    manifest["schema"] = "interactionbench.codance_export.v2"
    manifest.pop("exporter")
    manifest.pop("file_sha256")
    (source / "export.json").write_text(json.dumps(manifest))
    first = read_json(setup(source, tmp_path / "first").parent / "reference.json")["provenance"]
    assert first["source"]["exporter"] is None
    assert first["source"]["export_hash_verification"] == "not_recorded_by_export"
    path = source / "policy.onnx"
    path.write_bytes(path.read_bytes() + b"changed")
    second = read_json(setup(source, tmp_path / "second").parent / "reference.json")["provenance"]
    assert first["source"]["files"]["checkpoint"] != second["source"]["files"]["checkpoint"]
    assert (
        second["source"]["files"]["checkpoint"]["sha256"]
        == hashlib.sha256(path.read_bytes()).hexdigest()
    )
