"""The human-bodied CoDance partner keeps the setup and changes only the body."""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from codance_fixtures import (
    G1_COLLIDING,
    TIMESTEP_NS,
    g1_partner_frame,
    g1_partner_xml,
    robot_xml,
)

from interactionbench.api import Impedance, InteractionBenchError
from interactionbench.files import directory_hash, file_hash, read_json, write_json
from interactionbench.reference import REFERENCE_SCHEMA
from interactionbench.setup import SETUP_SCHEMA

mujoco = pytest.importorskip("mujoco")

from interactionbench_codance.human_partner import (  # noqa: E402
    avatar_rig,
    build_human_partner,
    derive,
    kinematic_signature,
)


def _partner(tmp_path: Path, **kwargs) -> Path:
    path = tmp_path / "partner" / "model.xml"
    path.parent.mkdir(parents=True)
    path.write_text(g1_partner_xml(**kwargs))
    return path


def test_human_partner_keeps_the_skeleton_and_collision_coverage(tmp_path: Path) -> None:
    source = _partner(tmp_path)
    human = build_human_partner(source, tmp_path / "human")
    original = mujoco.MjModel.from_xml_path(str(source))
    model = mujoco.MjModel.from_xml_path(str(human))
    assert kinematic_signature(mujoco, model) == kinematic_signature(mujoco, original)
    assert model.nmesh == 0 and model.nu == 0
    assert np.allclose(model.body_mass, original.body_mass)
    assert np.allclose(model.body_inertia, original.body_inertia)
    colliding = {
        model.body(int(model.geom_bodyid[g])).name
        for g in range(model.ngeom)
        if model.geom_conaffinity[g] or model.geom_contype[g]
    }
    assert colliding == G1_COLLIDING
    visual = {
        model.body(int(model.geom_bodyid[g])).name
        for g in range(model.ngeom)
        if not (model.geom_conaffinity[g] or model.geom_contype[g])
    }
    assert {"torso_link", "left_elbow_link", "right_wrist_yaw_link"} <= visual
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    feet = [
        data.geom_xpos[g][2] - model.geom_size[g][0]
        for g in range(model.ngeom)
        if model.body(int(model.geom_bodyid[g])).name.endswith("ankle_roll_link")
    ]
    assert min(feet) == pytest.approx(0.0, abs=1e-3), "feet must rest on the floor"
    head = max(data.geom_xpos[g][2] + model.geom_size[g][0] for g in range(model.ngeom))
    assert 1.25 < head < 1.45


def test_human_partner_rejects_actuated_or_foreign_skeletons(tmp_path: Path) -> None:
    with pytest.raises(InteractionBenchError, match="kinematic"):
        build_human_partner(_partner(tmp_path / "a", actuated=True), tmp_path / "out-a")
    other = tmp_path / "b" / "model.xml"
    other.parent.mkdir(parents=True)
    other.write_text(
        '<mujoco><worldbody><body name="pelvis"><freejoint/>'
        '<geom size="0.1"/></body></worldbody></mujoco>'
    )
    with pytest.raises(InteractionBenchError, match="lacks the G1 bodies"):
        build_human_partner(other, tmp_path / "out-b")


def test_avatar_rig_describes_every_driving_body(tmp_path: Path) -> None:
    rig = avatar_rig(_partner(tmp_path), "assets/avatar.glb")
    assert rig["schema"] == "interactionbench.avatar-rig.v1"
    assert rig["glb"] == "assets/avatar.glb"
    bodies = {segment["body"] for segment in rig["segments"]}
    assert {"pelvis", "torso_link", "left_knee_link", "right_wrist_yaw_link"} <= bodies
    for segment in rig["segments"]:
        assert segment["body"] in rig["rest"]
        assert segment["bone"].startswith("Bip01") and segment["child"].startswith("Bip01")
        if isinstance(segment["source"], list):
            assert all(body in rig["rest"] for body in segment["source"])
    for frame in rig["rest"].values():
        assert np.linalg.norm(frame["orientation"]) == pytest.approx(1.0)
    assert rig["rest"]["left_knee_link"]["position"] == pytest.approx([0.0, 0.119, 0.354])


def _staged_waltz(root: Path) -> Path:
    """A minimal CoDance setup whose partner stands 1.5 m from the robot."""
    (root / "assets" / "robot").mkdir(parents=True)
    (root / "assets" / "partner").mkdir(parents=True)
    robot = root / "assets" / "robot" / "model.xml"
    robot.write_text(robot_xml(pelvis_z=0.3))
    partner = root / "assets" / "partner" / "model.xml"
    partner.write_text(g1_partner_xml())
    frames = [g1_partner_frame(1.5), g1_partner_frame(1.6, yaw=0.3, knee=0.4)]
    np.savez_compressed(
        root / "assets" / "partner-replay.npz",
        times_s=np.array([0.0, 1.0]),
        configurations=np.array(frames),
        velocities=np.zeros((2, 35)),
    )
    write_json(
        root / "reference.json",
        {
            "schema": REFERENCE_SCHEMA,
            "times_ns": [0, 1_000_000_000],
            "actors": {
                "robot": {
                    "model_sha256": directory_hash(robot),
                    "qpos": [[0, 0, 0.3, 1, 0, 0, 0, 0.0]] * 2,
                    "qvel": [[0.0] * 7] * 2,
                },
                "partner": {
                    "model_sha256": directory_hash(partner),
                    "qpos": frames,
                    "qvel": [[0.0] * 35] * 2,
                },
            },
        },
    )
    setup_file = root / "setup.json"
    write_json(
        setup_file,
        {
            "schema": SETUP_SCHEMA,
            "actors": {
                "robot": {"model": "assets/robot/model.xml"},
                "partner": {"model": "assets/partner/model.xml"},
            },
            "controller": {"name": "probe"},
            "reference": "reference.json",
            "simulation": {
                "timestep_ns": TIMESTEP_NS,
                "ticks": 60,
                "sample_every": 4,
                "name": "codance-mujoco",
                "settings": {"partner_replay": "assets/partner-replay.npz"},
            },
        },
    )
    return setup_file


def _run(setup_file: Path, run_id: str, monkeypatch: pytest.MonkeyPatch):
    from interactionbench.execution import execute, prepare
    from interactionbench.outcomes import OutcomeReader
    from interactionbench.plugins import plugin_identity

    def controller(context, settings):
        def step(observation):
            swing = 0.4 * math.sin(observation.state.time_ns / 1e8)
            return {"robot": {"elbow": Impedance(swing, 0.0, 10.0, 0.5)}, "partner": {}}

        return SimpleNamespace(period_ticks=4, reset=lambda state: None, step=step)

    monkeypatch.setattr(
        "interactionbench.environment.controller_factory", lambda plugin: controller
    )
    monkeypatch.setattr(
        "interactionbench.execution.plugin_identity",
        lambda group, name: (
            {"name": name, "mocked": True}
            if group == "controllers"
            else plugin_identity(group, name)
        ),
    )
    with prepare(setup_file) as prepared:
        outcome, result = execute(prepared, run_id)
    assert result["status"] == "completed", result
    return OutcomeReader(outcome)


def test_derive_swaps_only_the_partner_body(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _staged_waltz(tmp_path / "waltz")
    source_reference = source.parent / "reference.json"
    parent = read_json(source_reference)
    parent["provenance"] = {
        "schema": "interactionbench.reference-provenance.v1",
        "kind": "converted",
        "source": {"sha256": "a" * 64},
    }
    source_reference.write_text(json.dumps(parent))
    avatar = tmp_path / "avatar.glb"
    avatar.write_bytes(b"glTF placeholder")
    derived = derive(source, tmp_path / "human", avatar)
    root = derived.parent

    document = read_json(derived)
    assert derived.name == "setup.json"
    assert document["actors"]["partner"]["model"] == "assets/partner-human/model.xml"
    assert document["actors"]["robot"] == read_json(source)["actors"]["robot"]
    assert document["simulation"] == read_json(source)["simulation"]
    assert not (root / "assets" / "partner").exists()
    assert file_hash(root / "assets" / "partner-replay.npz") == file_hash(
        source.parent / "assets" / "partner-replay.npz"
    )
    reference = read_json(root / "reference.json")
    original = read_json(source.parent / "reference.json")
    assert reference["actors"]["robot"] == original["actors"]["robot"]
    assert reference["actors"]["partner"]["qpos"] == original["actors"]["partner"]["qpos"]
    assert reference["actors"]["partner"]["model_sha256"] == directory_hash(
        root / "assets" / "partner-human" / "model.xml"
    )
    assert reference["provenance"]["kind"] == "embodiment_swap"
    assert reference["provenance"]["previous_provenance"] == parent["provenance"]
    assert reference["provenance"]["converter"]["identity"]["module_sha256"]
    assert reference["provenance"]["source"]["path"] == "reference.json"
    assert (
        reference["provenance"]["source"]["partner_model_sha256"]
        == (original["actors"]["partner"]["model_sha256"])
    )
    geometry = read_json(root / "partner-geometry.json")["partner"]
    assert len(geometry) == 30, "every partner body is listed, shaped or deliberately empty"
    assert all(geometry[body] for body in ("pelvis", "torso_link", "left_knee_link"))
    assert geometry["left_hip_pitch_link"] == []
    assert all(
        shape["kind"] in ("capsule", "sphere") and len(shape["pose"]) == 7
        for shapes in geometry.values()
        for shape in shapes
    )
    rig = read_json(root / "partner-avatar.json")
    assert rig["glb"] == "assets/partner-avatar.glb"
    assert (root / "assets" / "partner-avatar.glb").read_bytes() == b"glTF placeholder"

    g1 = _run(source, "g1", monkeypatch)
    human = _run(derived, "human", monkeypatch)
    g1_rows, human_rows = list(g1.intervals()), list(human.intervals())
    assert len(g1_rows) == len(human_rows) == 61
    for a, b in zip(g1_rows, human_rows, strict=True):
        assert a["commands"] == b["commands"] and a["efforts"] == b["efforts"]
        if a["state"] is not None:
            assert a["state"]["actors"]["robot"] == b["state"]["actors"]["robot"]
            assert (
                a["state"]["actors"]["partner"]["configuration"]
                == b["state"]["actors"]["partner"]["configuration"]
            )
            for body in ("pelvis", "left_knee_link", "right_knee_link"):
                assert a["state"]["actors"]["partner"]["body_poses"][body] == pytest.approx(
                    b["state"]["actors"]["partner"]["body_poses"][body]
                )
    human_manifest, _ = human.metadata()
    assert (
        human_manifest["models"]["partner"]["sha256"]
        != g1.metadata()[0]["models"]["partner"]["sha256"]
    )


def test_derive_refuses_mismatched_or_foreign_setups(tmp_path: Path) -> None:
    source = _staged_waltz(tmp_path / "waltz")
    with pytest.raises(InteractionBenchError, match="outside the source setup"):
        derive(source, source.parent / "nested")
    (source.parent / "assets" / "partner" / "model.xml").write_text(g1_partner_xml() + "\n")
    with pytest.raises(InteractionBenchError, match="does not match its partner model"):
        derive(source, tmp_path / "stale")
    assert not (tmp_path / "stale").exists()
    document = read_json(source)
    document["simulation"]["name"] = "mujoco"
    other = tmp_path / "other" / "setup.json"
    other.parent.mkdir()
    write_json(other, document)
    with pytest.raises(InteractionBenchError, match="codance-mujoco"):
        derive(other, tmp_path / "other-out")


@pytest.mark.external_assets
@pytest.mark.godot
def test_rocketbox_avatar_follows_the_released_partner(tmp_path: Path) -> None:
    """The skinned avatar stays aligned with the partner's segments over the waltz."""
    demo = os.environ.get("CODANCE_DEMO_DIR")
    glb = os.environ.get("AVATAR_GLB")
    godot = os.environ.get("GODOT") or shutil.which("godot")
    if not demo or not glb or not godot:
        pytest.skip("set CODANCE_DEMO_DIR, AVATAR_GLB (a Biped-rigged GLB) and GODOT")
    derived = derive(Path(demo) / "setup.json", tmp_path / "human", Path(glb))
    root = derived.parent
    model = mujoco.MjModel.from_xml_path(str(root / "assets" / "partner-human" / "model.xml"))
    data = mujoco.MjData(model)
    with np.load(root / "assets" / "partner-replay.npz") as replay:
        configurations = replay["configurations"]
    frames = []
    for index in range(0, len(configurations), 8):
        data.qpos[:] = configurations[index]
        mujoco.mj_kinematics(model, data)
        poses = {
            model.body(b).name: [*map(float, data.xpos[b]), *map(float, data.xquat[b])]
            for b in range(1, model.nbody)
        }
        frames.append(
            {
                "tick": index,
                "time_s": index * 0.02,
                "actors": {"partner": {"configuration": [], "body_poses": poses}},
            }
        )
    replay_file = tmp_path / "partner-replay.json"
    replay_file.write_text(
        json.dumps(
            {
                "schema": "interactionbench.replay.v1",
                "run_id": "avatar",
                "execution_status": "completed",
                "coordinates": "right_handed_z_up_metres",
                "pose_layout": "xyz_qw_qx_qy_qz",
                "frames": frames,
            }
        )
    )
    probe = tmp_path / "probe.gd"
    probe.write_text(
        """extends SceneTree

func _initialize() -> void:
	var viewer = load("res://viewer.tscn").instantiate()
	root.add_child.call_deferred(viewer)
	await process_frame
	await process_frame
	if not viewer.avatars.has("partner") or not viewer.degraded.is_empty():
		print("FAILED ", viewer.degraded)
		quit(1)
		return
	var worst := 0.0
	for frame in viewer.frames:
		viewer._seek(float(frame.time_s))
		var avatar = viewer.avatars.partner
		var errors: Dictionary = avatar.segment_errors(frame.actors.partner.body_poses)
		for bone in errors:
			worst = maxf(worst, errors[bone])
	print("WORST=%.2f" % worst)
	quit(0)
"""
    )
    project = Path(__file__).resolve().parents[3] / "src" / "interactionbench" / "godot"
    process = subprocess.run(
        [godot, "--headless", "--path", str(project), "--script", str(probe), "--",
         "--source", str(replay_file),
         "--actor-avatar", f"partner={root / 'partner-avatar.json'}"],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )  # fmt: skip
    assert process.returncode == 0, process.stdout + process.stderr
    assert "SCRIPT ERROR" not in process.stderr
    worst = float(process.stdout.split("WORST=")[1].split()[0])
    assert worst < 10.0, f"avatar bone strayed {worst:.1f} degrees from its segment"


def test_derivation_copies_declared_inputs_without_old_outputs_or_notes(tmp_path: Path) -> None:
    source = _staged_waltz(tmp_path / "source")
    for name in ("g1.glb", "old-replay.json", "private-notes.txt"):
        (source.parent / name).write_text("unrelated previous output")
    (source.parent / "custom-outcomes").mkdir()
    (source.parent / "custom-outcomes" / "old.sqlite3").write_bytes(b"old outcome")
    doc = read_json(source)
    doc["runs"] = "custom-outcomes"
    source.write_text(json.dumps(doc))
    destination = derive(source, tmp_path / "derived")
    for name in ("g1.glb", "old-replay.json", "private-notes.txt", "custom-outcomes"):
        assert not (destination.parent / name).exists()
    assert read_json(destination)["runs"] == "custom-outcomes"
    for name in ("assets/robot/model.xml", "assets/partner-replay.npz"):
        assert (destination.parent / name).read_bytes() == (source.parent / name).read_bytes()


def test_derivation_preserves_a_shared_actor_model_bundle(tmp_path: Path) -> None:
    source = _staged_waltz(tmp_path / "source")
    shared = source.parent / "models"
    shared.mkdir()
    shutil.copyfile(source.parent / "assets/robot/model.xml", shared / "robot.xml")
    shutil.copyfile(source.parent / "assets/partner/model.xml", shared / "partner.xml")
    document = read_json(source)
    reference = read_json(source.parent / "reference.json")
    for actor in ("robot", "partner"):
        document["actors"][actor]["model"] = f"models/{actor}.xml"
        reference["actors"][actor]["model_sha256"] = directory_hash(shared / f"{actor}.xml")
    source.write_text(json.dumps(document))
    (source.parent / "reference.json").write_text(json.dumps(reference))
    derived = derive(source, tmp_path / "derived")
    assert directory_hash(derived.parent / "models/robot.xml") == directory_hash(
        shared / "robot.xml"
    )
    assert (derived.parent / "models/partner.xml").is_file()


def test_derivation_materializes_independent_scene_providers(tmp_path: Path) -> None:
    from interactionbench.scenes import resolve_scene
    from interactionbench.setup import load_setup

    source = _staged_waltz(tmp_path / "source")
    document = read_json(source)
    document["scene"] = {
        "physical": {"name": "walled-room", "settings": {}},
        "visual": {"name": "dance-studio", "settings": {}},
    }
    source.write_text(json.dumps(document))
    original = resolve_scene(load_setup(source).scene, source.parent)
    derived = derive(source, tmp_path / "derived")
    generated = load_setup(derived)
    materialized = resolve_scene(generated.scene, derived.parent)
    assert original is not None and materialized is not None
    assert original.identity() == materialized.identity()
    assert generated.scene.physical.name == generated.scene.visual.name == "file"
    shutil.rmtree(source.parent)
    assert resolve_scene(generated.scene, derived.parent).identity() == original.identity()


def test_human_geometry_preserves_custom_source_contact_parameters(tmp_path: Path) -> None:
    source = _partner(tmp_path)
    spec = mujoco.MjSpec.from_file(str(source))
    for body in spec.bodies:
        for geom in body.geoms:
            if geom.contype or geom.conaffinity:
                geom.friction = [0.25, 0.01, 0.001]
                geom.solref = [0.04, 0.8]
                geom.priority = 2
    spec.compile()
    source.write_text(spec.to_xml())
    human = build_human_partner(source, tmp_path / "human")
    from interactionbench_codance.human_partner import body_contacts

    assert body_contacts(mujoco.MjModel.from_xml_path(str(source))) == body_contacts(
        mujoco.MjModel.from_xml_path(str(human))
    )


def test_derivation_preserves_file_scene_assets_after_source_removal(tmp_path: Path) -> None:
    import hashlib
    import struct

    from interactionbench.scenes import VisualAsset, VisualScene, resolve_scene
    from interactionbench.setup import load_setup

    source = _staged_waltz(tmp_path / "source")
    payload = json.dumps(
        {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": []}]}
    ).encode()
    payload += b" " * (-len(payload) % 4)
    glb = struct.pack("<III", 0x46546C67, 2, 20 + len(payload))
    glb += struct.pack("<II", len(payload), 0x4E4F534A) + payload
    asset = source.parent / "room.glb"
    asset.write_bytes(glb)
    visual = VisualScene(
        assets=(
            VisualAsset(
                id="room",
                file="room.glb",
                source=asset,
                license="CC0-1.0",
                attribution="Generated empty glTF test scene",
                sha256=hashlib.sha256(glb).hexdigest(),
                up_axis="y",
            ),
        )
    )
    write_json(source.parent / "visual.json", visual.document())
    document = read_json(source)
    document["scene"] = {"visual": {"name": "file", "settings": {"file": "visual.json"}}}
    source.write_text(json.dumps(document))
    original = resolve_scene(load_setup(source).scene, source.parent)
    derived = derive(source, tmp_path / "derived")
    shutil.rmtree(source.parent)
    scene = resolve_scene(load_setup(derived).scene, derived.parent)
    assert scene.identity() == original.identity()
    assert list(scene.assets.values())[0][1] == hashlib.sha256(glb).hexdigest()


def test_derivation_supports_an_outcome_parent_at_the_setup_root(tmp_path: Path) -> None:
    source = _staged_waltz(tmp_path / "source")
    document = read_json(source)
    document["runs"] = "."
    source.write_text(json.dumps(document))
    (source.parent / "old-outcome").mkdir()
    (source.parent / "old-outcome/attempt.json").write_text("{}")
    derived = derive(source, tmp_path / "derived")
    assert read_json(derived)["runs"] == "."
    assert not (derived.parent / "old-outcome").exists()
    assert (derived.parent / "assets/robot/model.xml").is_file()


def test_human_geometry_keeps_source_hip_roll_colliders(tmp_path: Path) -> None:
    from interactionbench_codance.human_partner import body_contacts

    source = _partner(tmp_path)
    spec = mujoco.MjSpec.from_file(str(source))
    for side in ("left", "right"):
        spec.body(f"{side}_hip_roll_link").add_geom(
            name=f"{side}_hip_collision",
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=[0.03, 0, 0],
            mass=0.001,
            contype=0,
            conaffinity=1,
            condim=1,
        )
    spec.compile()
    source.write_text(spec.to_xml())
    human = build_human_partner(source, tmp_path / "human")
    original = body_contacts(mujoco.MjModel.from_xml_path(str(source)))
    generated = body_contacts(mujoco.MjModel.from_xml_path(str(human)))
    assert original == generated
    assert {"left_hip_roll_link", "right_hip_roll_link"} <= set(generated)
