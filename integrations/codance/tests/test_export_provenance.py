"""Real export code and setup conversion with generated upstream configuration."""

import importlib.util
import sys
from dataclasses import make_dataclass
from pathlib import Path
from types import ModuleType, SimpleNamespace

from interactionbench_codance.setup_demo import setup
from test_setup_provenance import _export

from interactionbench.files import file_hash, read_json


def test_exporter_to_reference_preserves_the_whole_generated_source_chain(tmp_path, monkeypatch):
    """The upstream config loader is a test double; MuJoCo export and conversion are real."""
    source = _export(tmp_path / "upstream")
    (source / "LICENSE").write_bytes((source / "UPSTREAM_LICENSE").read_bytes())
    original = read_json(source / "export.json")
    (source / "src/mjlab/asset_zoo").mkdir(parents=True)
    checkpoint = source / "released.pt"
    checkpoint.write_bytes(b"synthetic frozen-run checkpoint")
    checkpoint.with_suffix(".onnx").write_bytes((source / "policy.onnx").read_bytes())
    Motion = make_dataclass("Motion", [("motions", object)])
    Options = make_dataclass("Options", [(name, object) for name in original["mujoco_options"]])
    clip = SimpleNamespace(
        **{
            name: source / original["files"][name]
            for name in (
                "free_motion_file",
                "robot_motion_file",
                "human_motion_file",
                "contact_file",
            )
        },
        placement_offset=original["placement_offset"],
    )

    class Entity:
        joint_names = original["models"]["robot"]["joint_names"]
        body_names = original["models"]["robot"]["body_names"]

        def build(self):
            return self

        def write_xml(self, target):
            target.write_bytes((source / "models/robot/model.xml").read_bytes())

    run = SimpleNamespace(
        exec=SimpleNamespace(motion=Motion([{"name": "ml_human_fwd_s3"}])),
        env_cfg=SimpleNamespace(
            scene=SimpleNamespace(entities={"robot": Entity(), "g1_human": Entity()}),
            sim=SimpleNamespace(mujoco=Options(**original["mujoco_options"])),
        ),
    )
    names = [
        "mjlab",
        "mjlab.tasks",
        "mjlab.tasks.codancing",
        "mjlab.tasks.codancing.config",
        "mjlab.tasks.codancing.config.freeze",
        "mjlab.tasks.codancing.mdp",
        "mjlab.tasks.codancing.mdp.commands",
        "mjlab.tasks.codancing.run_exec",
        "yaml",
    ]
    for name in names:
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    sys.modules["mjlab"].__file__ = str(source / "src/mjlab/__init__.py")
    sys.modules["mjlab.tasks.codancing.config.freeze"].load_frozen_run = lambda *a, **k: run
    sys.modules["mjlab.tasks.codancing.run_exec"]._resolve_motion = lambda *a: None
    sys.modules["mjlab.tasks.codancing.mdp.commands"].get_codancing_command_cfg = lambda cfg: (
        SimpleNamespace(clips=[clip])
    )
    script = Path(__file__).resolve().parents[1] / "export_waltz.py"
    spec = importlib.util.spec_from_file_location("codance_export_probe", script)
    exporter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(exporter)
    monkeypatch.chdir(source)
    destination = tmp_path / "exported"
    with monkeypatch.context() as upstream_git:
        upstream_git.setattr(
            exporter.subprocess,
            "check_output",
            lambda command, **kwargs: exporter.REVISION if command[1] == "rev-parse" else "",
        )
        upstream_git.setattr(exporter.subprocess, "run", lambda *a, **k: None)
        exporter.export(checkpoint, destination)
    manifest = read_json(destination / "export.json")
    assert manifest["checkpoint_source"]["checkpoint_sha256"] == file_hash(checkpoint)
    assert manifest["exporter"]["sha256"] == file_hash(script)
    reference = read_json(setup(destination, tmp_path / "demo").parent / "reference.json")
    lineage = reference["provenance"]["source"]
    assert lineage["exporter"] == manifest["exporter"]
    assert lineage["checkpoint_source"] == manifest["checkpoint_source"]
    assert lineage["manifest"]["sha256"] == file_hash(destination / "export.json")
    assert lineage["export_hash_verification"] == "verified"


def _exporter_module():
    path = Path(__file__).resolve().parents[1] / "export_waltz.py"
    spec = importlib.util.spec_from_file_location("codance_export_asset_check", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_export_rejects_untracked_source_before_loading_upstream(tmp_path, monkeypatch):
    import pytest

    exporter = _exporter_module()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        exporter.subprocess,
        "check_output",
        lambda cmd, **kw: exporter.REVISION if cmd[1] == "rev-parse" else "?? src/untracked.py\n",
    )
    with pytest.raises(ValueError, match="untracked"):
        exporter.export(tmp_path / "policy.pt", tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_export_records_each_copied_model_asset_origin(tmp_path):
    exporter = _exporter_module()
    source = tmp_path / "checkout"
    assets = source / "src/mjlab/asset_zoo"
    assets.mkdir(parents=True)
    mesh = assets / "tetra.obj"
    mesh.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nf 1 3 2\nf 1 2 4\nf 1 4 3\nf 2 3 4\n")

    class Entity:
        joint_names = []
        body_names = ["part"]

        def write_xml(self, target):
            target.write_text(
                '<mujoco><asset><mesh name="m" file="tetra.obj"/></asset>'
                '<worldbody><body name="part"><geom type="mesh" mesh="m" mass="1"/>'
                "</body></worldbody></mujoco>"
            )

    target = tmp_path / "model"
    metadata = exporter.export_model(Entity(), assets, target, checkout=source)
    assert metadata["asset_origins"] == {
        "assets/tetra.obj": {"source": "src/mjlab/asset_zoo/tetra.obj", "sha256": file_hash(mesh)}
    }
    assert file_hash(target / "assets/tetra.obj") == file_hash(mesh)
