import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from interactionbench.demo import make_demo
from interactionbench.experiment import execute, prepare
from interactionbench.live import LiveStream
from interactionbench.viewer import export_replay, launch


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
        for tick in range(10):
            stream.publish({"tick": tick})
        with connect(f"ws://127.0.0.1:{stream.port}") as receiver:
            assert json.loads(receiver.recv(timeout=2))["frame"] == {"tick": 9}
            stream.complete({"status": "completed", "last_verified_tick": 9})
            terminal = json.loads(receiver.recv(timeout=2))
            assert terminal["type"] == "terminal"
            assert terminal["last_verified_tick"] == 9


def test_run_launches_registered_viewer_that_receives_terminal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import contextlib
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

    def fake_execute(prepared: object, run_id: str, publish) -> tuple[Path, dict]:
        publish({"tick": 1})
        return tmp_path, {"status": "completed", "last_verified_tick": 1}

    monkeypatch.setattr(cli, "prepare", lambda path: contextlib.nullcontext())
    monkeypatch.setattr(cli, "execute", fake_execute)
    monkeypatch.setattr(
        sys,
        "argv",
        ["interactionbench", "run", "x", "--viewer", "test", "--registry", str(registry)],
    )
    assert cli.main() == 0
    assert json.loads(capsys.readouterr().out)["result"]["status"] == "completed"
    received = tmp_path / "received"
    deadline = time.monotonic() + 10
    while not received.exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    messages = json.loads(received.read_text())
    assert [m["type"] for m in messages] == ["frame", "terminal"]
    assert messages[-1]["execution_status"] == "completed"


def test_godot_can_read_a_generated_replay(tmp_path: Path) -> None:
    pytest.importorskip("mujoco")
    godot = os.environ.get("GODOT") or shutil.which("godot")
    if not godot:
        pytest.skip("Godot desktop executable is unavailable")
    experiment = make_demo(tmp_path / "example")
    run, result = execute(prepare(experiment), "viewer")
    assert result["status"] == "completed"
    replay = tmp_path / "poses.json"
    export_replay(run, replay)
    project = Path(__file__).resolve().parents[1] / "integrations" / "godot"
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


def test_godot_live_follows_a_physical_run(tmp_path: Path) -> None:
    pytest.importorskip("mujoco")
    pytest.importorskip("websockets")
    godot = os.environ.get("GODOT") or shutil.which("godot")
    if not godot:
        pytest.skip("Godot desktop executable is unavailable")
    experiment = make_demo(tmp_path / "example")
    project = Path(__file__).resolve().parents[1] / "integrations" / "godot"
    probe = tmp_path / "live_probe.gd"
    probe.write_text(
        """extends SceneTree

func _initialize() -> void:
	var viewer = load("res://viewer.tscn").instantiate()
	root.add_child.call_deferred(viewer)
	for unused in range(240):
		if viewer.terminal:
			print(viewer.status.text)
			quit(0 if viewer.last_tick == 1000 and viewer.actor_bodies.size() == 2 else 1)
			return
		await create_timer(0.025).timeout
	quit(2)
"""
    )
    with (
        LiveStream("physical", 0) as stream,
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
            directory, result = execute(prepare(experiment), "physical", publish=stream.publish)
            stream.complete(result)
            stdout, stderr = viewer.communicate(timeout=10)
        finally:
            if viewer.poll() is None:
                viewer.kill()
    assert result["status"] == "completed"
    assert directory.is_dir()
    assert viewer.returncode == 0, stdout + stderr
    assert "SCRIPT ERROR" not in stderr
