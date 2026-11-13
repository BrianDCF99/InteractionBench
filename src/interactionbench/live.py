"""Offer the newest pose frame to desktop viewers over a local WebSocket."""

import threading
import time
from typing import Any

from .api import ExperimentError
from .files import json_text
from .viewer import COORDINATES, POSE_LAYOUT


class LiveStream:
    def __init__(self, run_id: str, port: int):
        try:
            from websockets.exceptions import ConnectionClosed
            from websockets.sync.server import serve
        except ImportError as error:
            raise ExperimentError(
                "Install interactionbench[live] to stream viewer frames"
            ) from error
        self._connection_closed = ConnectionClosed
        self._run_id = run_id
        self._condition = threading.Condition()
        self._frame: str | None = None
        self._version = 0
        self._terminal: str | None = None
        self._closed = False
        self._clients = 0
        self._server = serve(
            self._client,
            "127.0.0.1",
            port,
            origins=[None],
            compression=None,
            open_timeout=1,
            close_timeout=0.25,
        )
        self.port = int(self._server.socket.getsockname()[1])
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def _encode(self, kind: str, payload: dict[str, Any]) -> str:
        return json_text(
            {
                "schema": "interactionbench.live.v1",
                "type": kind,
                "run_id": self._run_id,
                "episode_id": f"{self._run_id}:0",
                "coordinates": COORDINATES,
                "pose_layout": POSE_LAYOUT,
                **payload,
            }
        )

    def publish(self, frame: dict[str, Any]) -> None:
        message = self._encode("frame", {"frame": frame})
        with self._condition:
            self._frame = message
            self._version += 1
            self._condition.notify_all()

    def complete(self, result: dict[str, Any]) -> None:
        with self._condition:
            self._terminal = self._encode(
                "terminal",
                {
                    "execution_status": result["status"],
                    "last_verified_tick": result["last_verified_tick"],
                },
            )
            self._condition.notify_all()

    def _client(self, connection: Any) -> None:
        with self._condition:
            self._clients += 1
            self._condition.notify_all()
        received = 0
        try:
            while True:
                with self._condition:
                    while not self._closed and self._terminal is None and received >= self._version:
                        self._condition.wait()
                    if self._closed:
                        return
                    message = self._frame if received < self._version else None
                    received, terminal = self._version, self._terminal
                if message is not None:
                    connection.send(message)
                if terminal is not None:
                    connection.send(terminal)
                    with self._condition:
                        self._condition.wait_for(lambda: self._closed, timeout=0.25)
                    return
        except self._connection_closed:
            return
        finally:
            with self._condition:
                self._clients -= 1
                self._condition.notify_all()

    def wait_for_client(self, timeout: float) -> bool:
        """Wait up to timeout seconds for any viewer to connect."""
        with self._condition:
            return self._condition.wait_for(lambda: self._clients > 0, timeout=timeout)

    def __enter__(self) -> "LiveStream":
        return self

    def __exit__(self, *exc: object) -> None:
        deadline = time.monotonic() + 0.25
        with self._condition:
            while self._terminal is not None and self._clients > 0 and time.monotonic() < deadline:
                self._condition.wait(timeout=max(0, deadline - time.monotonic()))
            self._closed = True
            self._condition.notify_all()
        self._server.shutdown()
        self._thread.join()
