"""Live scene delivery: before the first frame, to late and reconnecting viewers, and in runs."""

import hashlib
import io
import json
import sys
import threading
from pathlib import Path
from typing import Any

import pytest
from core_fixtures import fake_setup
from scene_fixtures import (
    glb_bytes,
    install,
    room_asset,
    scene_folder,
    simulation_spy,
    visual_document,
    with_scene,
)

from interactionbench.api import InteractionBenchError
from interactionbench.execution import execute, prepare
from interactionbench.files import read_json, write_json
from interactionbench.live import LIVE_SCHEMA, LiveStream
from interactionbench.scenes import BUNDLE_SCHEMA
from interactionbench.viewer import export_replay

SCENE = {"scene": {"schema": "interactionbench.scene.v1"}, "scene_assets": None}


def _connect(url: str) -> Any:
    pytest.importorskip("websockets")
    from websockets.sync.client import connect

    return connect(url)


def _receive(socket: Any) -> dict[str, Any]:
    return json.loads(socket.recv(timeout=2))


def test_every_connection_receives_the_scene_before_any_frame() -> None:
    pytest.importorskip("websockets")
    with LiveStream("ordered", 0) as stream:
        url = f"ws://127.0.0.1:{stream.port}"
        with _connect(url) as early:
            # A viewer started before preparation waits; nothing arrives without a scene.
            with pytest.raises(TimeoutError):
                early.recv(timeout=0.3)
            with pytest.raises(InteractionBenchError, match="Announce the live scene"):
                stream.publish({"tick": 0})
            stream.announce_scene(SCENE)
            first = _receive(early)
            assert first["type"] == "scene" and first["scene"] == SCENE["scene"]
            assert first["schema"] == LIVE_SCHEMA
            for tick in range(3):
                stream.publish({"tick": tick})
            frames = [_receive(early)]
            while frames[-1]["frame"]["tick"] != 2:
                frames.append(_receive(early))
            assert all(message["type"] == "frame" for message in frames)

            with _connect(url) as late:
                received = [_receive(late), _receive(late)]
                assert [m["type"] for m in received] == ["scene", "frame"]
                assert received[1]["frame"] == {"tick": 2} and received[1]["sequence"] == 3

            # A reconnecting viewer is served the scene again, first.
            with _connect(url) as again:
                assert _receive(again)["type"] == "scene"
                assert _receive(again)["frame"] == {"tick": 2}
            with pytest.raises(InteractionBenchError, match="already announced"):
                stream.announce_scene(SCENE)
            stream.complete({"status": "completed", "last_verified_tick": 2})
            terminal = _receive(early)
            assert terminal["type"] == "terminal" and terminal["frames_published"] == 3

        with _connect(url) as after:
            received = [_receive(after) for _ in range(3)]
        assert [m["type"] for m in received] == ["scene", "frame", "terminal"]
        assert received[2]["last_verified_tick"] == 2


def test_failed_preparation_sends_only_the_terminal_message() -> None:
    pytest.importorskip("websockets")
    with LiveStream("failed", 0) as stream, _connect(f"ws://127.0.0.1:{stream.port}") as viewer:
        stream.complete({"status": "failed", "last_verified_tick": None})
        message = _receive(viewer)
        assert message["type"] == "terminal" and message["execution_status"] == "failed"
        assert message["frames_published"] == 0


def test_live_run_and_replay_carry_the_same_scene(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("websockets")
    root = tmp_path / "setup"
    root.mkdir()
    block = scene_folder(root, visual=visual_document(assets=[room_asset()]), glb=glb_bytes())
    path = with_scene(fake_setup(root, ticks=20, sample_every=5), block)
    install(monkeypatch, simulation_spy([]))
    messages: list[dict[str, Any]] = []
    with LiveStream("shared", 0) as stream:
        connected = threading.Event()

        def listen() -> None:
            with _connect(f"ws://127.0.0.1:{stream.port}") as viewer:
                connected.set()
                messages.extend(json.loads(message) for message in viewer)

        listener = threading.Thread(target=listen)
        listener.start()
        assert connected.wait(5) and stream.wait_for_client(5)
        with prepare(path) as prepared:
            outcome, result = execute(
                prepared,
                "shared",
                publish=stream.publish,
                announce_scene=stream.announce_scene,
            )
        stream.complete(result)
        listener.join(10)
    kinds = [message["type"] for message in messages]
    assert kinds[0] == "scene" and kinds[-1] == "terminal"
    assert set(kinds[1:-1]) == {"frame"}
    assert messages[-1]["frames_published"] == 5
    sequences = [message["sequence"] for message in messages[1:-1]]
    assert sequences == sorted(sequences) and sequences[-1] == 5

    export_replay(outcome, tmp_path / "replay.json")
    replay = read_json(tmp_path / "replay.json")
    assert messages[0]["scene"] == replay["scene"]
    live_assets = Path(messages[0]["scene_assets"])
    for item in replay["scene"]["visual"]["scene"]["assets"]:
        exported = tmp_path / replay["scene_assets"] / item["file"]
        assert (live_assets / item["file"]).read_bytes() == exported.read_bytes()


def test_cli_live_run_fetches_a_chosen_bundle_and_announces_it_before_frames(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The viewer starts first; choosing the bundle and fetching its asset happen during
    preparation, and the viewer still receives the scene before any pose."""
    pytest.importorskip("websockets")
    from interactionbench import cli

    root = tmp_path / "setup"
    root.mkdir()
    setup = fake_setup(root, ticks=20, sample_every=5)
    original = setup.read_bytes()
    data = glb_bytes()
    url = "https://assets.example/live-room.glb"
    bundle = tmp_path / "bundle"
    asset = room_asset(sha256=hashlib.sha256(data).hexdigest(), source_url=url)
    write_json(bundle / "visual.json", visual_document(assets=[asset]))
    manifest = {
        "schema": BUNDLE_SCHEMA,
        "name": "live_room",
        "visual": {"name": "file", "settings": {"file": "visual.json"}},
    }
    write_json(bundle / "bundle.json", manifest)
    order: list[str] = []

    def server(request: Any, timeout: float) -> io.BytesIO:
        order.append("download")
        return io.BytesIO(data)

    monkeypatch.setattr("interactionbench.scenes.https_open", server)
    install(monkeypatch, simulation_spy([]))
    messages: list[dict[str, Any]] = []
    listeners: list[threading.Thread] = []

    class Viewer:
        def poll(self) -> None:
            return None

    def start_viewer(source: str, name: str, registry: Path, *, quiet: bool = False) -> Viewer:
        order.append("viewer")
        connected = threading.Event()

        def listen() -> None:
            with _connect(source) as viewer:
                connected.set()
                messages.extend(json.loads(message) for message in viewer)

        listeners.append(threading.Thread(target=listen))
        listeners[-1].start()
        assert connected.wait(5)
        return Viewer()

    monkeypatch.setattr(cli, "start_viewer", start_viewer)
    argv = ["interactionbench", "run", str(setup), "--scene", str(bundle), "--run-id", "live"]
    argv += ["--viewer", "probe", "--registry", str(tmp_path / "viewers.toml")]
    monkeypatch.setattr(sys, "argv", argv)
    assert cli.main() == 0
    for listener in listeners:
        listener.join(10)
    assert order == ["viewer", "download"]
    kinds = [message["type"] for message in messages]
    assert kinds[0] == "scene" and kinds[-1] == "terminal"
    assert set(kinds[1:-1]) == {"frame"}
    assert messages[0]["scene"]["visual"]["provider"]["settings"] == {"file": "visual.json"}

    outcome = Path(json.loads(capsys.readouterr().out)["outcome"])
    manifest_record = read_json(outcome / "attempt.json")["scene_selection"]
    assert manifest_record["assets"]["room/room.glb"]["origin"] == "fetched"
    # The exported replay carries the same scene; nothing has to select it again.
    export_replay(outcome, tmp_path / "export" / "replay.json")
    replay = read_json(tmp_path / "export" / "replay.json")
    assert replay["scene"] == messages[0]["scene"]
    text = json.dumps(replay["scene"])
    assert str(tmp_path) not in text and str(tmp_path.resolve()) not in text
    exported = tmp_path / "export" / replay["scene_assets"] / "room" / "room.glb"
    assert exported.read_bytes() == data
    assert setup.read_bytes() == original and not (bundle / "room").exists()
