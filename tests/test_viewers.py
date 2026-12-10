import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest
from scene_fixtures import (
    box,
    glb_bytes,
    physical_document,
    room_asset,
    scene_folder,
    visual_document,
    with_scene,
)

from interactionbench.execution import Prepared, execute, prepare
from interactionbench.files import write_json
from interactionbench.live import LiveStream
from interactionbench.outcomes import OutcomeReader
from interactionbench.scenes import BUNDLE_SCHEMA
from interactionbench.viewer import export_replay, launch

PROJECT = Path(__file__).resolve().parents[1] / "src" / "interactionbench" / "godot"


def _godot() -> str:
    pytest.importorskip("mujoco")
    godot = os.environ.get("GODOT") or shutil.which("godot")
    if not godot:
        pytest.skip("Godot desktop executable is unavailable")
    return godot


def test_launcher_passes_paths_as_arguments(tmp_path: Path) -> None:
    import sys

    script = tmp_path / "receiver.py"
    script.write_text("import pathlib, sys\npathlib.Path('received').write_text(sys.argv[1])\n")
    source = tmp_path / "replay & copy.json"
    source.touch()
    registry = tmp_path / "viewers.toml"
    argv = json.dumps([sys.executable, "{registry_dir}/receiver.py", "{source}"])
    registry.write_text("[viewers.test]\nargv = " + argv)
    assert launch(str(source), "test", registry) == 0
    assert (tmp_path / "received").read_text() == str(source.resolve())


def test_stream_uses_latest_frame_and_keeps_terminal_message() -> None:
    pytest.importorskip("websockets")
    from websockets.sync.client import connect

    with LiveStream("example", 0) as stream:
        stream.announce_scene({"scene": None, "scene_assets": None})
        for tick in range(10):
            stream.publish({"tick": tick})
        with connect(f"ws://127.0.0.1:{stream.port}") as receiver:
            scene = json.loads(receiver.recv(timeout=2))
            assert scene["type"] == "scene" and scene["scene"] is None
            message = json.loads(receiver.recv(timeout=2))
            assert message["frame"] == {"tick": 9}
            assert message["sequence"] == 10
            assert isinstance(message["published_monotonic_ns"], int)
            stream.complete({"status": "completed", "last_verified_tick": 9})
            terminal = json.loads(receiver.recv(timeout=2))
            assert terminal["type"] == "terminal"
            assert terminal["last_verified_tick"] == 9
            assert terminal["frames_published"] == 10


def test_run_launches_registered_viewer_that_receives_terminal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import sys
    import time

    pytest.importorskip("websockets")
    from interactionbench import cli

    script = tmp_path / "receiver.py"
    script.write_text(
        "import json, pathlib, sys\n"
        "from websockets.sync.client import connect\n"
        "with connect(sys.argv[1]) as ws:\n"
        "    messages = [json.loads(m) for m in ws]\n"
        "pathlib.Path('partial').write_text(json.dumps(messages))\n"
        "pathlib.Path('partial').rename('received')\n"
    )
    registry = tmp_path / "viewers.toml"
    argv = json.dumps([sys.executable, "{registry_dir}/receiver.py", "{source}"])
    registry.write_text("[viewers.test]\nargv = " + argv)

    def fake_attempt(
        path: Path, run_id: str, *, scene, publish, announce_scene
    ) -> tuple[Path, dict]:
        assert scene is None, "without --scene the setup's own scene is used"
        announce_scene({"scene": None, "scene_assets": None})
        publish({"tick": 1})
        return tmp_path, {"status": "completed", "last_verified_tick": 1}

    monkeypatch.setattr(cli, "run_attempt", fake_attempt)
    monkeypatch.setattr(
        sys,
        "argv",
        ["interactionbench", "run", "x", "--viewer", "test", "--registry", str(registry)],
    )
    assert cli.main() == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["result"]["status"] == "completed"
    assert printed["outcome"] == str(tmp_path)
    received = tmp_path / "received"
    deadline = time.monotonic() + 10
    while not received.exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    messages = json.loads(received.read_text())
    assert [m["type"] for m in messages] == ["scene", "frame", "terminal"]
    assert messages[-1]["execution_status"] == "completed"


@pytest.mark.godot
def test_godot_can_read_a_generated_replay(tmp_path: Path, setup_file: Path) -> None:
    godot = _godot()
    outcome, result = execute(prepare(setup_file), "viewer")
    assert result["status"] == "completed"
    replay = tmp_path / "poses.json"
    export_replay(outcome, replay)
    project = PROJECT
    probe = tmp_path / "probe.gd"
    probe.write_text(
        """extends SceneTree

func _initialize() -> void:
	var viewer = load("res://viewer.tscn").instantiate()
	root.add_child.call_deferred(viewer)
	await process_frame
	await process_frame
	if viewer.frames.size() != 101 or viewer.actor_bodies.size() != 2:
		quit(1)
		return
	# A replay without a scene keeps the built-in world: environment, sun, and floor.
	if viewer.scene_identity != "default" or viewer.world_root.get_child_count() != 3:
		quit(1)
		return
	viewer._seek(2.0)
	quit(0 if viewer.last_tick == 1000 else 1)
"""
    )
    process = subprocess.run(
        [
            godot,
            "--headless",
            "--path",
            str(project),
            "--script",
            str(probe),
            "--",
            "--source",
            str(replay),
        ],
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert process.returncode == 0, process.stdout + process.stderr
    assert "SCRIPT ERROR" not in process.stderr


@pytest.mark.godot
def test_godot_live_follows_a_simulated_trial(tmp_path: Path, setup_file: Path) -> None:
    pytest.importorskip("mujoco")
    pytest.importorskip("websockets")
    godot = os.environ.get("GODOT") or shutil.which("godot")
    if not godot:
        pytest.skip("Godot desktop executable is unavailable")
    project = PROJECT
    probe = tmp_path / "live_probe.gd"
    probe.write_text(
        """extends SceneTree

func _initialize() -> void:
	var viewer = load("res://viewer.tscn").instantiate()
	root.add_child.call_deferred(viewer)
	for unused in range(240):
		if viewer.terminal:
			print(viewer.status.text)
			var live_ok = viewer.mode == "live" and viewer.play.disabled
			live_ok = live_ok and not viewer.timeline.editable
			live_ok = live_ok and viewer.last_tick == 1000 and viewer.actor_bodies.size() == 2
			live_ok = live_ok and viewer.scene_identity == "default"
			quit(0 if live_ok else 1)
			return
		await create_timer(0.025).timeout
	quit(2)
"""
    )
    with (
        LiveStream("simulated", 0) as stream,
        subprocess.Popen(
            [
                godot,
                "--headless",
                "--path",
                str(project),
                "--script",
                str(probe),
                "--",
                "--source",
                f"ws://127.0.0.1:{stream.port}",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        ) as viewer,
    ):
        try:
            directory, result = execute(
                prepare(setup_file),
                "simulated",
                publish=stream.publish,
                announce_scene=stream.announce_scene,
            )
            stream.complete(result)
            stdout, stderr = viewer.communicate(timeout=10)
        finally:
            if viewer.poll() is None:
                viewer.kill()
    assert result["status"] == "completed"
    assert directory.is_dir()
    assert viewer.returncode == 0, stdout + stderr
    assert "SCRIPT ERROR" not in stderr


@pytest.mark.godot
def test_godot_missing_glb_reports_degraded_rendering(tmp_path: Path, setup_file: Path) -> None:
    """A requested mesh that cannot be loaded leaves markers and a visible warning."""
    godot = _godot()
    outcome, result = execute(prepare(setup_file), "degraded")
    assert result["status"] == "completed"
    replay = tmp_path / "poses.json"
    export_replay(outcome, replay)
    project = PROJECT
    probe = tmp_path / "probe.gd"
    probe.write_text(
        """extends SceneTree

func _initialize() -> void:
	var viewer = load("res://viewer.tscn").instantiate()
	root.add_child.call_deferred(viewer)
	await process_frame
	await process_frame
	print(viewer.warning.text)
	var ok = viewer.actor_bodies.size() == 2 and viewer.degraded.size() >= 1
	ok = ok and viewer.warning.visible and viewer.warning.text.contains("missing.glb")
	ok = ok and viewer.mode == "replay"
	quit(0 if ok else 1)
"""
    )
    process = subprocess.run(
        [
            godot,
            "--headless",
            "--path",
            str(project),
            "--script",
            str(probe),
            "--",
            "--source",
            str(replay),
            "--g1-glb",
            str(tmp_path / "missing.glb"),
        ],
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert process.returncode == 0, process.stdout + process.stderr
    assert "WARNING" in process.stdout


@pytest.mark.godot
def test_godot_marker_mode_is_explicit(tmp_path: Path, setup_file: Path) -> None:
    godot = _godot()
    outcome, result = execute(prepare(setup_file), "markers")
    replay = tmp_path / "poses.json"
    export_replay(outcome, replay)
    project = PROJECT
    probe = tmp_path / "probe.gd"
    probe.write_text(
        """extends SceneTree

func _initialize() -> void:
	var viewer = load("res://viewer.tscn").instantiate()
	root.add_child.call_deferred(viewer)
	await process_frame
	await process_frame
	quit(0 if viewer.degraded.is_empty() and viewer.markers_requested else 1)
"""
    )
    process = subprocess.run(
        [godot, "--headless", "--path", str(project), "--script", str(probe), "--",
         "--source", str(replay), "--markers"],
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )  # fmt: skip
    assert process.returncode == 0, process.stdout + process.stderr


def _gltf(path: Path, node: str) -> Path:
    """A one-triangle glTF whose single mesh node is named `node`."""
    import base64
    import struct

    data = struct.pack("<9f", 0, 0, 0, 0.1, 0, 0, 0, 0.1, 0)
    path.write_text(
        json.dumps(
            {
                "asset": {"version": "2.0"},
                "scene": 0,
                "scenes": [{"nodes": [0]}],
                "nodes": [{"name": node, "mesh": 0}],
                "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
                "buffers": [
                    {
                        "byteLength": len(data),
                        "uri": "data:application/octet-stream;base64,"
                        + base64.b64encode(data).decode(),
                    }
                ],
                "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": len(data)}],
                "accessors": [
                    {
                        "bufferView": 0,
                        "componentType": 5126,
                        "count": 3,
                        "type": "VEC3",
                        "min": [0, 0, 0],
                        "max": [0.1, 0.1, 0],
                    }
                ],
            }
        )
    )
    return path


@pytest.mark.godot
@pytest.mark.parametrize(
    ("case", "expect_warning"),
    [("corrupt", True), ("unmapped", True), ("mapped", False)],
)
def test_godot_mesh_mapping_cases(
    tmp_path: Path, setup_file: Path, case: str, expect_warning: bool
) -> None:
    godot = _godot()
    outcome, result = execute(prepare(setup_file), case)
    replay = tmp_path / "poses.json"
    export_replay(outcome, replay)
    if case == "corrupt":
        mesh = tmp_path / "corrupt.glb"
        mesh.write_bytes(b"glTF not really a binary container")
    else:
        mesh = _gltf(
            tmp_path / "joint_model.gltf",
            "link__visual0" if case == "mapped" else "unmatched__visual0",
        )
    project = PROJECT
    probe = tmp_path / "probe.gd"
    probe.write_text(
        """extends SceneTree

func _initialize() -> void:
	var viewer = load("res://viewer.tscn").instantiate()
	root.add_child.call_deferred(viewer)
	await process_frame
	await process_frame
	print("DEGRADED=%d" % viewer.degraded.size())
	quit(0 if viewer.actor_bodies.size() == 2 else 1)
"""
    )
    process = subprocess.run(
        [godot, "--headless", "--path", str(project), "--script", str(probe), "--",
         "--source", str(replay), "--g1-glb", str(mesh)],
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )  # fmt: skip
    assert process.returncode == 0, process.stdout + process.stderr
    assert "SCRIPT ERROR" not in process.stderr
    degraded = "DEGRADED=0" not in process.stdout
    assert degraded is expect_warning, process.stdout + process.stderr


@pytest.mark.godot
def test_godot_actor_specific_assets(tmp_path: Path, setup_file: Path) -> None:
    """One actor gets its own mesh; a failing avatar for another warns and falls back."""
    godot = _godot()
    outcome, result = execute(prepare(setup_file), "per-actor")
    replay = tmp_path / "poses.json"
    export_replay(outcome, replay)
    mesh = _gltf(tmp_path / "joint_model.gltf", "link__visual0")
    project = PROJECT
    probe = tmp_path / "probe.gd"
    probe.write_text(
        """extends SceneTree

func _initialize() -> void:
	var viewer = load("res://viewer.tscn").instantiate()
	root.add_child.call_deferred(viewer)
	await process_frame
	await process_frame
	print("STATUS=" + viewer.status.text)
	print("DEGRADED=" + "|".join(viewer.degraded))
	print("BODIES=%d" % viewer.actor_bodies.size())
	quit(0)
"""
    )

    def run_viewer(*options: str) -> str:
        process = subprocess.run(
            [godot, "--headless", "--path", str(project), "--script", str(probe), "--",
             "--source", str(replay), *options],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )  # fmt: skip
        assert process.returncode == 0, process.stdout + process.stderr
        assert "SCRIPT ERROR" not in process.stderr
        return process.stdout

    output = run_viewer(
        "--actor-glb", f"a={mesh}", "--actor-avatar", f"b={tmp_path / 'missing-rig.json'}"
    )
    degraded = output.split("DEGRADED=")[1].splitlines()[0]
    assert "Avatar for actor b failed" in degraded and "missing-rig.json" in degraded
    assert "actor a" not in degraded
    assert "BODIES=2" in output
    assert "needs ACTOR=PATH" in run_viewer("--actor-glb", "a")
    assert "already has an asset" in run_viewer(
        "--actor-glb", f"a={mesh}", "--actor-avatar", f"a={tmp_path / 'rig.json'}"
    )
    assert "cannot be combined" in run_viewer("--markers", "--actor-glb", f"a={mesh}")


# ---------------------------------------------------------------------------
# Static scenes in Godot
# ---------------------------------------------------------------------------


def _scene_block(root: Path) -> dict:
    """A wall proxy, a lit room, a rail, and a generated GLB room under `root/scene`."""
    return scene_folder(
        root,
        physical=physical_document(objects=[box("wall", [1.0, 2.0, 0.5], [0.05, 1.0, 0.5])]),
        visual=visual_document(assets=[room_asset()]),
        glb=glb_bytes(),
    )


def _scene_setup(setup_file: Path) -> Path:
    """The joint test fixture with the scene of `_scene_block` in its own `scene` block."""
    return with_scene(setup_file, _scene_block(setup_file.parent))


def _prepared_scene(setup_file: Path, tmp_path: Path, origin: str) -> tuple[Prepared, Path]:
    """The same scene chosen by the setup, or by an external bundle at run time.

    Returns the prepared trial and the folder holding the scene's source files.
    """
    if origin == "setup":
        return prepare(_scene_setup(setup_file)), setup_file.parent / "scene"
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    block = _scene_block(bundle)
    write_json(bundle / "bundle.json", {"schema": BUNDLE_SCHEMA, "name": "godot_room", **block})
    return prepare(setup_file, scene=bundle), bundle


def _identity(outcome: Path) -> str:
    manifest, _ = OutcomeReader(outcome).metadata()
    return f"{manifest['scene']['physical_sha256']}|{manifest['scene']['visual_sha256']}"


# Checks shared by the replay and live probes. Expected Godot placements follow
# C: (x, y, z) -> (x, z, -y) applied once to every Z-up value.
SCENE_CHECKS = """
func scene_ok(viewer) -> bool:
	print("IDENTITY=" + viewer.scene_identity)
	print("ERROR=" + viewer.scene_error)
	var wall = viewer.scene_nodes.get("physical:wall")
	var room = viewer.scene_nodes.get("asset:room")
	var rail = viewer.scene_nodes.get("visual:rail")
	if not viewer.scene_error.is_empty() or wall == null or room == null or rail == null:
		return false
	var ok: bool = viewer.actor_bodies.size() == 2
	ok = ok and wall.global_position.is_equal_approx(Vector3(1.0, 0.5, -2.0))
	ok = ok and wall.mesh.size.is_equal_approx(Vector3(0.1, 1.0, 2.0))
	ok = ok and room.global_position.is_equal_approx(Vector3(0.0, 0.0, -3.0))
	ok = ok and room.global_transform.basis.get_scale().is_equal_approx(Vector3(2, 2, 2))
	# The rail turns 90 degrees about +X: its Z-up axis points along -Y, Godot +Z.
	ok = ok and rail.global_transform.basis.y.normalized().is_equal_approx(Vector3(0, 0, 1))
	var link_mesh = viewer.actor_bodies["a"]["link"][0]
	print("LINK=%s" % str(link_mesh.global_position))
	# Actor poses keep the same conversion: actor a's link stands at (-0.5, 0, 0.3) in Z-up.
	ok = ok and link_mesh.global_position.is_equal_approx(Vector3(-0.5, 0.3, 0.0))
	return ok
"""


@pytest.mark.godot
@pytest.mark.parametrize("origin", ["setup", "bundle"])
def test_godot_replay_draws_the_saved_scene_after_it_moves(
    tmp_path: Path, setup_file: Path, origin: str
) -> None:
    godot = _godot()
    prepared, sources = _prepared_scene(setup_file, tmp_path, origin)
    with prepared:
        outcome, result = execute(prepared, "scene-replay")
    assert result["status"] == "completed"
    export_replay(outcome, tmp_path / "export" / "poses.json")
    # The replay and its asset folder move together; the scene's source folder (the
    # setup's scene folder or the bundle) disappears, and nothing selects it again.
    shutil.move(tmp_path / "export", tmp_path / "moved")
    shutil.rmtree(sources)
    probe = tmp_path / "probe.gd"
    probe.write_text(
        "extends SceneTree\n"
        + SCENE_CHECKS
        + """

func _initialize() -> void:
	var viewer = load("res://viewer.tscn").instantiate()
	root.add_child.call_deferred(viewer)
	await process_frame
	await process_frame
	var ok = viewer.frames.size() == 101 and viewer.mode == "replay"
	viewer._seek(0.0)
	quit(0 if scene_ok(viewer) and ok else 1)
"""
    )
    process = subprocess.run(
        [godot, "--headless", "--path", str(PROJECT), "--script", str(probe), "--",
         "--source", str(tmp_path / "moved" / "poses.json")],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )  # fmt: skip
    assert process.returncode == 0, process.stdout + process.stderr
    assert "SCRIPT ERROR" not in process.stderr
    assert f"IDENTITY={_identity(outcome)}" in process.stdout


@pytest.mark.godot
@pytest.mark.parametrize("origin", ["setup", "bundle"])
def test_godot_live_draws_the_same_scene_as_the_replay(
    tmp_path: Path, setup_file: Path, origin: str
) -> None:
    godot = _godot()
    pytest.importorskip("websockets")
    probe = tmp_path / "live_probe.gd"
    probe.write_text(
        "extends SceneTree\n"
        + SCENE_CHECKS
        + """

func _initialize() -> void:
	var viewer = load("res://viewer.tscn").instantiate()
	root.add_child.call_deferred(viewer)
	for unused in range(400):
		if viewer.terminal:
			var ok = viewer.mode == "live" and viewer.last_tick == 1000
			quit(0 if scene_ok(viewer) and ok else 1)
			return
		await create_timer(0.025).timeout
	quit(2)
"""
    )
    command = [godot, "--headless", "--path", str(PROJECT), "--script", str(probe), "--"]
    with (
        LiveStream("scene-live", 0) as stream,
        subprocess.Popen(
            [*command, "--source", f"ws://127.0.0.1:{stream.port}"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        ) as viewer,
    ):
        try:
            stream.wait_for_client(10)
            prepared, _ = _prepared_scene(setup_file, tmp_path, origin)
            with prepared:
                outcome, result = execute(
                    prepared,
                    "scene-live",
                    publish=stream.publish,
                    announce_scene=stream.announce_scene,
                )
            stream.complete(result)
            stdout, stderr = viewer.communicate(timeout=20)
        finally:
            if viewer.poll() is None:
                viewer.kill()
    assert result["status"] == "completed"
    assert viewer.returncode == 0, stdout + stderr
    assert "SCRIPT ERROR" not in stderr
    assert f"IDENTITY={_identity(outcome)}" in stdout


@pytest.mark.godot
@pytest.mark.parametrize("damage", ["corrupt", "missing"])
def test_godot_refuses_a_damaged_scene_without_falling_back(
    tmp_path: Path, setup_file: Path, damage: str
) -> None:
    godot = _godot()
    with prepare(_scene_setup(setup_file)) as prepared:
        outcome, _ = execute(prepared, f"scene-{damage}")
    replay = tmp_path / "poses.json"
    export_replay(outcome, replay)
    asset = tmp_path / "poses.assets" / "room" / "room.glb"
    if damage == "corrupt":
        asset.write_bytes(glb_bytes(width=7.0))
    else:
        asset.unlink()
    probe = tmp_path / "probe.gd"
    probe.write_text(
        """extends SceneTree

func _initialize() -> void:
	var viewer = load("res://viewer.tscn").instantiate()
	root.add_child.call_deferred(viewer)
	await process_frame
	await process_frame
	print("ERROR=" + viewer.scene_error)
	var ok = viewer.frames.is_empty() and viewer.actor_bodies.is_empty()
	ok = ok and viewer.world_root.get_child_count() == 0 and not viewer.scene_ready
	ok = ok and viewer.warning.visible and viewer.status.text.begins_with("Scene failed")
	quit(0 if ok else 1)
"""
    )
    process = subprocess.run(
        [godot, "--headless", "--path", str(PROJECT), "--script", str(probe), "--",
         "--source", str(replay)],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )  # fmt: skip
    assert process.returncode == 0, process.stdout + process.stderr
    assert f"ERROR=Scene asset room (room/room.glb) is {damage}" in process.stdout


@pytest.mark.godot
def test_malformed_avatar_rigs_report_errors_and_viewer_fallback(tmp_path: Path) -> None:
    """Malformed rig inputs fail before mesh loading and never cause script errors."""
    import copy

    rig = {
        "schema": "interactionbench.avatar-rig.v1",
        "glb": "not-installed.glb",
        "rest": {
            "a": {"position": [0, 0, 0], "orientation": [1, 0, 0, 0]},
            "b": {"position": [0, 0, 1], "orientation": [1, 0, 0, 0]},
            "c": {"position": [1, 0, 0], "orientation": [1, 0, 0, 0]},
        },
        "anchor": {"bodies": ["a", "c"], "bones": ["A", "C"]},
        "scale": {"bodies": ["a", "b"], "bones": ["A", "B"]},
        "left": {"bodies": ["a", "c"], "bones": ["A", "C"]},
        "segments": [
            {"bone": "A", "child": "B", "body": "a", "source": ["a", "b"], "hint": "left"}
        ],
    }
    cases = []

    def add(value, expected):
        path = tmp_path / f"rig-{len(cases)}.json"
        write_json(path, value)
        cases.append({"file": str(path), "expected": expected})

    add(rig, "avatar mesh unavailable")  # complete structure reaches the asset check
    for key in ("rest", "segments", "anchor", "scale", "left"):
        value = copy.deepcopy(rig)
        del value[key]
        add(value, "avatar rig")
    for source, expected in (
        (["a"], "at least two"),
        (["a", "absent"], "source rest frame"),
        ({"vector": [0, 0, 0]}, "degenerate"),
        (4, "source needs"),
    ):
        value = copy.deepcopy(rig)
        value["segments"][0]["source"] = source
        add(value, expected)
    value = copy.deepcopy(rig)
    value["segments"][0]["hint"] = "diagonal"
    add(value, "hint")
    value = copy.deepcopy(rig)
    value["rest"]["a"]["orientation"] = [0, 0, 0, 0]
    add(value, "unit quaternion")
    value = copy.deepcopy(rig)
    value["rest"]["a"]["position"] = ["bad", 0, 0]
    add(value, "finite position")
    value = copy.deepcopy(rig)
    value["anchor"]["bodies"] = []
    add(value, "exactly two")
    write_json(tmp_path / "cases.json", cases)
    replay = tmp_path / "replay.json"
    write_json(
        replay,
        {
            "schema": "interactionbench.replay.v1",
            "run_id": "rig-errors",
            "execution_status": "completed",
            "coordinates": "right_handed_z_up_metres",
            "pose_layout": "xyz_qw_qx_qy_qz",
            "frames": [
                {
                    "tick": 0,
                    "time_s": 0,
                    "actors": {
                        "a": {"configuration": [], "body_poses": {"pelvis": [0, 0, 1, 1, 0, 0, 0]}}
                    },
                }
            ],
        },
    )
    probe = tmp_path / "probe.gd"
    result = tmp_path / "result.json"
    probe.write_text(
        """extends SceneTree
func _initialize() -> void:
    var cases = JSON.parse_string(FileAccess.get_file_as_string(CASES_PATH))
    for item in cases:
        var avatar = load("res://avatar.gd").new()
        var ok = avatar.setup(item.file)
        assert(not ok and item.expected in avatar.error, str(item) + avatar.error)
        avatar.free()
    var viewer = load("res://viewer.tscn").instantiate()
    root.add_child.call_deferred(viewer)
    await process_frame
    await process_frame
    var report = {"actors": viewer.actor_bodies.size(), "warnings": viewer.degraded}
    var output = FileAccess.open(RESULT_PATH, FileAccess.WRITE)
    output.store_string(JSON.stringify(report))
    output.close()
    quit()
""".replace("CASES_PATH", json.dumps(str(tmp_path / "cases.json"))).replace(
            "RESULT_PATH", json.dumps(str(result))
        )
    )
    completed = subprocess.run(
        [
            _godot(),
            "--headless",
            "--path",
            str(PROJECT),
            "--script",
            str(probe),
            "--",
            "--source",
            str(replay),
            "--actor-avatar",
            f"a={cases[1]['file']}",
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "SCRIPT ERROR" not in completed.stdout + completed.stderr
    report = json.loads(result.read_text())
    assert report["actors"] == 1
    assert any("Avatar for actor a failed" in warning for warning in report["warnings"])
