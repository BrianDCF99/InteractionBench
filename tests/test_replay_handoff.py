"""Live view to saved replay: the stream offers the finalized replay once, after the terminal
message, and the native Godot viewer switches to it with working playback controls."""

import json
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from interactionbench import cli
from interactionbench.api import InteractionBenchError
from interactionbench.execution import execute, prepare
from interactionbench.files import read_json
from interactionbench.handoff import REPLAY_DIRECTORY, deliver_replay, saved_replay
from interactionbench.outcomes import ATTEMPT_FILE, OUTCOME_FILE

PROJECT = Path(__file__).resolve().parents[1] / "src" / "interactionbench" / "godot"

HANDOFF_PROBE = """extends SceneTree

func _initialize() -> void:
	print("HANDOFF_PROBE_START " + JSON.stringify(OS.get_cmdline_user_args()))
	var viewer = load("res://viewer.tscn").instantiate()
	print("HANDOFF_PROBE_LOADED")
	root.add_child.call_deferred(viewer)
	var saw_terminal_live := false
	var previous_status := ""
	for unused in range(800):
		if viewer.status != null and viewer.status.text != previous_status:
			previous_status = viewer.status.text
			print("HANDOFF_PROBE_STATUS " + previous_status + " mode=" + viewer.mode)
		# The terminal message and the replay offer may arrive in one poll, so the live mode with
		# its terminal message can last less than one probe step; the hand-off itself is only
		# accepted after a terminal message (`terminal` stays set) of the run it watched live.
		if viewer.terminal and (viewer.mode == "live" or not viewer.handoff_replay.is_empty()):
			saw_terminal_live = true
		if viewer.mode == "replay" and not viewer.frames.is_empty():
			break
		await create_timer(0.025).timeout
	if viewer.mode != "replay":
		print("NO_HANDOFF " + viewer.status.text)
		quit(2)
		return
	var first: float = viewer.playhead
	for unused in range(20):
		await create_timer(0.025).timeout
	var advanced: bool = viewer.playhead != first or viewer.index != 0
	var end := float(viewer.frames.back().time_s)
	viewer._seek(end * 0.5)
	var seek_index: int = viewer.index
	viewer._set_playing(false)
	var paused_at: float = viewer.playhead
	for unused in range(10):
		await create_timer(0.025).timeout
	var stayed_paused: bool = viewer.playhead == paused_at
	viewer._seek(end)
	viewer._set_playing(true)
	for unused in range(20):
		await create_timer(0.025).timeout
	var looped: bool = viewer.playing and viewer.playhead < end
	print("HANDOFF=" + JSON.stringify({
		"saw_terminal_live": saw_terminal_live,
		"frames": viewer.frames.size(),
		"replay": viewer.handoff_replay,
		"play_enabled": not viewer.play.disabled,
		"loop": viewer.loop.button_pressed,
		"timeline": viewer.timeline.editable,
		"advanced": advanced,
		"seek_index": seek_index,
		"stayed_paused": stayed_paused,
		"looped": looped,
		"identity": viewer.scene_identity,
		"bodies": viewer.actor_bodies.size(),
		"caption": viewer.caption.text,
	}))
	quit(0)
"""


def _godot() -> str:
    godot = os.environ.get("GODOT") or shutil.which("godot")
    if not godot:
        pytest.skip("Godot desktop executable is unavailable")
    return godot


class RecordingStream:
    def __init__(self) -> None:
        self.offers: list[tuple[str | None, int | None, str | None]] = []

    def offer_replay(
        self, replay: str | None, *, frames: int | None = None, reason: str | None = None
    ) -> bool:
        self.offers.append((replay, frames, reason))
        return True


def test_saved_replay_is_exported_once_and_reused(tmp_path: Path, setup_file: Path) -> None:
    pytest.importorskip("mujoco")
    directory, result = execute(prepare(setup_file), "handoff")
    database = (directory / OUTCOME_FILE).read_bytes()
    attempt = (directory / ATTEMPT_FILE).read_bytes()
    stream = RecordingStream()
    offered = deliver_replay(stream, directory, result)
    path = directory / REPLAY_DIRECTORY / "replay.json"
    assert offered == {"status": "offered", "replay": str(path), "frames": 101}
    assert stream.offers == [(str(path), 101, None)]
    replay = read_json(path)
    assert replay["schema"] == "interactionbench.replay.v1"
    assert replay["execution_status"] == "completed"
    before = path.stat().st_mtime_ns
    assert saved_replay(directory) == path and path.stat().st_mtime_ns == before
    # The outcome's own records are never rewritten by the hand-over.
    assert (directory / OUTCOME_FILE).read_bytes() == database
    assert (directory / ATTEMPT_FILE).read_bytes() == attempt


def test_cancelled_and_unsampled_trials_offer_no_file(tmp_path: Path) -> None:
    stream = RecordingStream()
    assert deliver_replay(stream, tmp_path, {"status": "cancelled"})["status"] == "unavailable"
    assert stream.offers == [(None, None, "the trial was cancelled")]
    stream = RecordingStream()
    missing = deliver_replay(stream, tmp_path / "absent", {"status": "failed"})
    assert missing["status"] == "unavailable" and "No outcome database" in missing["reason"]
    assert stream.offers[0][0] is None


def test_replay_offer_follows_the_terminal_message_once() -> None:
    """Only a viewer connected to /handoff receives the replay offer, once, after the terminal
    message; a viewer on / receives exactly the live.v2 sequence it always did."""
    pytest.importorskip("websockets")
    from websockets.exceptions import ConnectionClosed
    from websockets.sync.client import connect

    from interactionbench.live import LiveStream

    with LiveStream("offer", 0) as stream:
        stream.announce_scene({"scene": None, "scene_assets": None})
        with pytest.raises(InteractionBenchError, match="after the terminal"):
            stream.offer_replay("/tmp/x.json")
        received: dict[str, list[dict[str, Any]]] = {"/handoff": [], "/": []}

        def client(path: str) -> None:
            with connect(f"ws://127.0.0.1:{stream.port}{path}", open_timeout=5) as socket:
                try:
                    while True:
                        received[path].append(json.loads(socket.recv(timeout=10)))
                except (ConnectionClosed, TimeoutError):
                    return

        threads = [threading.Thread(target=client, args=(path,)) for path in received]
        for thread in threads:
            thread.start()
        deadline = time.monotonic() + 5
        while stream._clients < 2 and time.monotonic() < deadline:  # noqa: SLF001
            time.sleep(0.01)
        stream.complete({"status": "completed", "last_verified_tick": 3})
        assert stream.offer_replay("/tmp/replay.json", frames=4)
        assert not stream.offer_replay("/tmp/other.json")
        for thread in threads:
            thread.join(15)
    handoff = received["/handoff"]
    assert [message["type"] for message in handoff] == ["scene", "terminal", "replay"]
    assert handoff[2]["replay"] == "/tmp/replay.json" and handoff[2]["frames"] == 4
    assert [message["type"] for message in received["/"]] == ["scene", "terminal"]


@pytest.mark.godot
def test_godot_switches_from_live_to_the_saved_replay(tmp_path: Path, setup_file: Path) -> None:
    pytest.importorskip("mujoco")
    pytest.importorskip("websockets")
    from interactionbench.live import LiveStream

    godot = _godot()
    probe = tmp_path / "handoff_probe.gd"
    probe.write_text(HANDOFF_PROBE)
    stdout_path, stderr_path = tmp_path / "godot.stdout", tmp_path / "godot.stderr"
    with (
        LiveStream("handoff", 0) as stream,
        stdout_path.open("w") as output,
        stderr_path.open("w") as errors,
        subprocess.Popen(
            [godot, "--headless", "--verbose", "--path", str(PROJECT), "--script", str(probe), "--"]
            + ["--source", f"ws://127.0.0.1:{stream.port}"],
            # The parent waits for the socket before collecting output. File sinks cannot
            # fill up and block startup as unattended subprocess pipes can on Windows.
            stdout=output,
            stderr=errors,
            text=True,
        ) as viewer,
    ):
        try:
            if not stream.wait_for_client(20):
                viewer.kill()
                viewer.wait(timeout=10)
                stdout = stdout_path.read_text(errors="replace")
                stderr = stderr_path.read_text(errors="replace")
                pytest.fail(
                    "Godot did not connect to the live stream within 20s:\n" + stdout + stderr
                )
            directory, result = execute(
                prepare(setup_file),
                "handoff",
                publish=stream.publish,
                announce_scene=stream.announce_scene,
            )
            stream.complete(result)
            offered = deliver_replay(stream, directory, result)
            viewer.wait(timeout=60)
            stdout = stdout_path.read_text(errors="replace")
            stderr = stderr_path.read_text(errors="replace")
        finally:
            if viewer.poll() is None:
                viewer.kill()
    assert viewer.returncode == 0, stdout + stderr
    assert "SCRIPT ERROR" not in stderr
    line = next(text for text in stdout.splitlines() if text.startswith("HANDOFF="))
    state = json.loads(line.removeprefix("HANDOFF="))
    replay = read_json(Path(offered["replay"]))
    assert state["saw_terminal_live"] and state["replay"] == offered["replay"]
    assert state["frames"] == len(replay["frames"]) == 101
    assert state["play_enabled"] and state["loop"] and state["timeline"]
    assert state["advanced"] and state["stayed_paused"] and state["looped"]
    assert 45 <= state["seek_index"] <= 55
    assert state["identity"] == "default" and state["bodies"] == 2
    assert "Saved replay of run handoff" in state["caption"]


@pytest.mark.godot
def test_run_with_a_viewer_hands_over_and_prints_the_replay(
    tmp_path: Path, setup_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`interactionbench run --viewer` launches Godot, streams, and hands the replay over."""
    pytest.importorskip("mujoco")
    pytest.importorskip("websockets")
    godot = _godot()
    probe = tmp_path / "handoff probe.gd"
    report = tmp_path / "viewer report.txt"
    probe.write_text(
        HANDOFF_PROBE.replace(
            'print("HANDOFF=" + JSON.stringify({',
            'var out := FileAccess.open(OS.get_environment("HANDOFF_REPORT"), FileAccess.WRITE)\n'
            '\tout.store_string("HANDOFF=" + JSON.stringify({',
        ).replace(
            '\t\t"caption": viewer.caption.text,\n\t}))',
            '\t\t"caption": viewer.caption.text,\n\t}))\n\tout.close()',
        )
    )
    registry = tmp_path / "viewers.toml"
    argv = [godot, "--headless", "--path", "{godot_project}", "--script", str(probe), "--"]
    argv += ["--source", "{source}"]
    registry.write_text("[viewers.probe]\nargv = " + json.dumps(argv) + "\n")
    os.environ["HANDOFF_REPORT"] = str(report)
    try:
        code = cli.main(
            ["run", str(setup_file), "--run-id", "cli-handoff", "--viewer", "probe"]
            + ["--registry", str(registry)]
        )
        printed = json.loads(capsys.readouterr().out)
        deadline = time.monotonic() + 60
        while not report.is_file() and time.monotonic() < deadline:
            time.sleep(0.1)
    finally:
        del os.environ["HANDOFF_REPORT"]
    assert code == 0
    assert printed["replay"]["status"] == "offered"
    state = json.loads(report.read_text().removeprefix("HANDOFF="))
    assert state["replay"] == printed["replay"]["replay"] and state["frames"] == 101
    assert state["looped"] and state["timeline"]


# ---- the saved replay: one export, verified before every reuse ----------------------------------


def test_concurrent_first_requests_export_the_replay_once(
    tmp_path: Path, setup_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("mujoco")
    from interactionbench import handoff

    directory, _ = execute(prepare(setup_file), "once")
    calls: list[Path] = []
    real = handoff.export_replay

    def counted(outcome: Path, destination: Path, **options: Any) -> None:
        calls.append(destination)
        time.sleep(0.2)  # long enough for every other caller to arrive while it runs
        real(outcome, destination, **options)

    monkeypatch.setattr(handoff, "export_replay", counted)
    found: list[Path] = []
    workers = [
        threading.Thread(target=lambda: found.append(saved_replay(directory))) for _ in range(5)
    ]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(60)
    assert len(calls) == 1 and len(found) == 5 and len(set(found)) == 1
    assert not [p for p in directory.iterdir() if p.name.startswith(".replay-staging")]


@pytest.mark.parametrize("damage", ["truncate", "edit", "receipt", "extra", "link"])
def test_a_partial_or_edited_replay_is_exported_again(
    tmp_path: Path, setup_file: Path, damage: str
) -> None:
    pytest.importorskip("mujoco")
    directory, _ = execute(prepare(setup_file), "damaged")
    path = saved_replay(directory)
    good = path.read_bytes()
    folder = path.parent
    if damage == "truncate":
        path.write_bytes(good[: len(good) // 2])
    elif damage == "edit":
        document = json.loads(good)
        document["frames"] = document["frames"][:3]
        path.write_text(json.dumps(document))
    elif damage == "receipt":
        (folder / "replay-receipt.json").unlink()
    elif damage == "extra":
        (folder / "replay.assets").mkdir()
        (folder / "replay.assets" / "planted.glb").write_bytes(b"x")
    else:
        path.unlink()
        path.symlink_to(tmp_path / "elsewhere.json")
    again = saved_replay(directory)
    assert again == path and not again.is_symlink() and again.read_bytes() == good
    assert not (folder / "replay.assets").exists()


def test_a_replay_is_exported_again_when_its_database_changed(
    tmp_path: Path, setup_file: Path
) -> None:
    pytest.importorskip("mujoco")
    directory, _ = execute(prepare(setup_file), "stale")
    path = saved_replay(directory)
    receipt = json.loads((path.parent / "replay-receipt.json").read_text())
    receipt["database_sha256"] = "0" * 64
    (path.parent / "replay-receipt.json").write_text(json.dumps(receipt))
    again = saved_replay(directory)
    fresh = json.loads((again.parent / "replay-receipt.json").read_text())
    assert fresh["database_sha256"] != "0" * 64


def test_a_scene_replay_keeps_its_verified_assets_together(
    tmp_path: Path, setup_file: Path
) -> None:
    pytest.importorskip("mujoco")
    from scene_fixtures import (
        glb_bytes,
        physical_document,
        room_asset,
        scene_folder,
        visual_document,
        with_scene,
    )

    block = scene_folder(
        setup_file.parent,
        physical=physical_document(),
        visual=visual_document(assets=[room_asset()]),
        glb=glb_bytes(),
    )
    directory, _ = execute(prepare(with_scene(setup_file, block)), "scene")
    path = saved_replay(directory, cache=tmp_path / "server cache" / "run")
    replay = read_json(path)
    assert replay["schema"] == "interactionbench.replay.v2"
    asset = path.parent / replay["scene_assets"] / "room" / "room.glb"
    assert asset.read_bytes() == glb_bytes()
    receipt = json.loads((path.parent / "replay-receipt.json").read_text())
    assert f"{replay['scene_assets']}/room/room.glb" in receipt["files"]
    asset.write_bytes(b"tampered")
    again = saved_replay(directory, cache=tmp_path / "server cache" / "run")
    assert (again.parent / replay["scene_assets"] / "room" / "room.glb").read_bytes() == glb_bytes()
    assert not (directory / REPLAY_DIRECTORY).exists()  # a cache elsewhere writes nothing here


# ---- the packaged Godot project and its writable copy -------------------------------------------


def test_concurrent_launches_share_one_project_copy(tmp_path: Path) -> None:
    from interactionbench.viewer_project import PROJECT_FILES, prepared_project, project_digest

    root = tmp_path / "cache with spaces"
    found: list[Path] = []
    errors: list[BaseException] = []

    def launch() -> None:
        try:
            found.append(prepared_project(root))
        except BaseException as error:  # noqa: BLE001 - collected for the assertion
            errors.append(error)

    workers = [threading.Thread(target=launch) for _ in range(8)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(60)
    assert errors == [] and len(set(found)) == 1
    project = found[0]
    assert project.is_absolute() and project_digest(project) == project_digest()
    # Godot writes its import cache into the copy; a matching copy is reused as it is
    (project / ".godot").mkdir()
    (project / ".godot" / "cache").write_text("imported")
    assert prepared_project(root) == project and (project / ".godot" / "cache").is_file()
    # a damaged copy is replaced, never patched in place
    (project / PROJECT_FILES[2]).write_text("broken")
    assert prepared_project(root) == project and project_digest(project) == project_digest()
    assert not (project / ".godot").exists()


def test_a_relative_cache_folder_is_fixed_before_the_viewer_changes_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from interactionbench import viewer
    from interactionbench.viewer_project import cache_root

    work = tmp_path / "unrelated dir"
    work.mkdir()
    monkeypatch.chdir(work)
    monkeypatch.setenv("INTERACTIONBENCH_CACHE_DIR", "relative cache")
    assert cache_root() == (work / "relative cache").resolve()
    registry = tmp_path / "registry dir" / "viewers.toml"
    registry.parent.mkdir()
    registry.write_text(
        '[viewers.probe]\nargv = ["probe", "--path", "{godot_project}", "--", "--source", '
        '"{source}", "--g1-glb", "{registry_dir}/g1.glb"]\n'
    )
    launched: dict[str, Any] = {}

    class Process:
        def poll(self) -> None:
            return None

    def fake_popen(command: list[str], **options: Any) -> Process:
        launched.update(command=command, **options)
        return Process()

    monkeypatch.setattr(viewer.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(viewer.shutil, "which", lambda name: f"/usr/bin/{name}")
    replay = tmp_path / "replay.json"
    replay.write_text("{}")
    viewer.start_viewer(str(replay), "probe", registry)
    command = launched["command"]
    project = Path(command[command.index("--path") + 1])
    assert project.is_absolute() and project.is_relative_to((work / "relative cache").resolve())
    assert (project / "project.godot").is_file()
    # the legacy {registry_dir} placeholder still names the registry's folder
    assert command[-1] == f"{registry.parent}/g1.glb"
