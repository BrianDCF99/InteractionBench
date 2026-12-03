"""Failure notification over real sockets, with durable preparation receipts."""

import json
import sys
import threading
from pathlib import Path

import pytest
from websockets.sync.client import connect

from interactionbench import cli, execution, live


@pytest.mark.parametrize("error_type", [ValueError, RuntimeError, OSError, KeyboardInterrupt])
def test_failed_preparation_sends_one_terminal_and_preserves_the_receipt(
    setup_file: Path, monkeypatch, capsys, error_type
):
    messages = []
    errors = []
    threads = []
    original = live.LiveStream

    class ObservedStream(original):
        def __enter__(self):
            super().__enter__()

            def receive():
                try:
                    with connect(f"ws://127.0.0.1:{self.port}") as connection:
                        messages.extend(json.loads(item) for item in connection)
                except Exception as error:
                    errors.append(error)

            thread = threading.Thread(target=receive)
            threads.append(thread)
            thread.start()
            assert self.wait_for_client(5)
            return self

    failure = error_type("preparation probe")

    def factory(*args, **kwargs):
        raise failure

    monkeypatch.setattr(live, "LiveStream", ObservedStream)
    monkeypatch.setattr(execution, "simulation_factory", lambda plugin: factory)
    # The auto-viewer path chooses an ephemeral port; do not launch an external viewer.
    monkeypatch.setattr(cli, "start_viewer", lambda *args, **kwargs: object())
    monkeypatch.setattr(cli, "stop_viewer", lambda viewer: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "interactionbench",
            "run",
            str(setup_file),
            "--run-id",
            "failed",
            "--viewer",
            "probe",
            "--registry",
            "unused.toml",
        ],
    )
    if error_type in (ValueError, RuntimeError):
        with pytest.raises(error_type, match="preparation probe"):
            cli.main()
    else:
        assert cli.main() == (130 if error_type is KeyboardInterrupt else 2)
    if error_type is KeyboardInterrupt:
        stderr = capsys.readouterr().err
        assert "interrupted during preparation or initialization" in stderr
        assert "no trial result was stored" in stderr
    for thread in threads:
        thread.join(5)
        assert not thread.is_alive()
    assert not errors
    assert len(messages) == 1
    terminal = messages[0]
    expected = "cancelled" if error_type is KeyboardInterrupt else "failed"
    assert terminal["type"] == "terminal"
    assert terminal["execution_status"] == expected
    assert terminal["last_verified_tick"] is None
    assert terminal["frames_published"] == 0
    attempt = json.loads((setup_file.parent / "runs/failed/attempt.json").read_text())
    assert attempt["status"] == expected
    assert attempt["phase"] == "prepare"


def test_terminal_fallback_does_not_replace_an_existing_result():
    with live.LiveStream("probe", 0) as stream:
        assert stream.complete({"status": "completed", "last_verified_tick": 7}) is True
        assert stream.complete({"status": "failed", "last_verified_tick": None}) is False
        with connect(f"ws://127.0.0.1:{stream.port}") as connection:
            terminal = json.loads(connection.recv(timeout=5))
        assert terminal["execution_status"] == "completed"
        assert terminal["last_verified_tick"] == 7


def test_failed_terminal_send_never_masks_original_error_and_stream_closes(monkeypatch):
    stream = live.LiveStream("probe", 0)
    failure = ValueError("original failure")

    def cannot_send(result):
        raise RuntimeError("terminal send failed")

    monkeypatch.setattr(stream, "complete", cannot_send)
    with pytest.raises(ValueError, match="original failure") as caught, stream:
        raise failure
    assert caught.value is failure
    assert any("terminal send failed" in item for item in failure.__notes__)
    assert not stream._thread.is_alive()
