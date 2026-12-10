"""Offer the scene and the newest pose frame to desktop viewers over a local WebSocket.

Protocol `interactionbench.live.v2` has three message types. Every connection, including
a late or reconnecting viewer, first receives the `scene` message, then the newest
`frame`, then the `terminal` message once the trial finishes. A connection waits until
the scene is announced; frames cannot be published before it. If preparation fails
before a scene exists, connections receive only the terminal message.

A viewer that connects to the path `/handoff` (`ws://127.0.0.1:PORT/handoff`) also receives,
after the terminal message, the one `replay` message the session offers: the local path of the
trial's finalized replay file (or null with a reason), so it can switch from the live view to
the saved replay. Connections to `/` receive exactly the messages above and nothing after the
terminal message, as before.
"""

import threading
import time
from typing import Any

from .api import InteractionBenchError
from .files import json_text
from .scenes import COORDINATES
from .viewer import POSE_LAYOUT

LIVE_SCHEMA = "interactionbench.live.v2"
# How long a /handoff connection that received the terminal message waits for an offered replay.
REPLAY_WAIT_S = 60.0
HANDOFF_PATH = "/handoff"


class LiveStream:
    def __init__(self, run_id: str, port: int):
        try:
            from websockets.exceptions import ConnectionClosed
            from websockets.sync.server import serve
        except ImportError as error:
            raise InteractionBenchError(
                "Install interactionbench[live] to stream viewer frames"
            ) from error
        self._connection_closed = ConnectionClosed
        self._run_id = run_id
        self._condition = threading.Condition()
        self._scene: str | None = None
        self._frame: str | None = None
        self._version = 0
        self._terminal: str | None = None
        self._replay: str | None = None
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
                "schema": LIVE_SCHEMA,
                "type": kind,
                "run_id": self._run_id,
                "episode_id": f"{self._run_id}:0",
                "coordinates": COORDINATES,
                "pose_layout": POSE_LAYOUT,
                **payload,
            }
        )

    def announce_scene(self, announcement: dict[str, Any]) -> None:
        """Set the trial's scene message, once, before any frame is published.

        `announcement` is `viewer.scene_announcement(...)`: the resolved scene document or
        None for the default world, and the local folder of its asset files.
        """
        with self._condition:
            if self._scene is not None:
                raise InteractionBenchError("The live scene was already announced")
            self._scene = self._encode("scene", dict(announcement))
            self._condition.notify_all()

    def publish(self, frame: dict[str, Any]) -> None:
        """Offer a frame. Each frame carries a sequence number so viewers can count drops."""
        with self._condition:
            if self._scene is None:
                raise InteractionBenchError("Announce the live scene before publishing frames")
            self._version += 1
            self._frame = self._encode(
                "frame",
                {
                    "frame": frame,
                    "sequence": self._version,
                    "published_monotonic_ns": time.monotonic_ns(),
                },
            )
            self._condition.notify_all()

    def complete(self, result: dict[str, Any]) -> bool:
        """Set the terminal message from an execution result, once.

        A trial has exactly one terminal message. Later calls change nothing and return
        False, so a fallback cannot replace or duplicate the accurate one.
        """
        message = {
            "execution_status": result["status"],
            "last_verified_tick": result["last_verified_tick"],
        }
        with self._condition:
            if self._terminal is not None:
                return False
            self._terminal = self._encode(
                "terminal", {**message, "frames_published": self._version}
            )
            self._condition.notify_all()
            return True

    def offer_replay(
        self, replay: str | None, *, frames: int | None = None, reason: str | None = None
    ) -> bool:
        """After the terminal message, offer the trial's finalized replay file, once.

        `replay` is the absolute local path of a complete replay JSON file, or None with a
        `reason` when there is none. Connected and later viewers receive it after the terminal
        message. Returns False (changing nothing) if a replay was already offered.
        """
        with self._condition:
            if self._terminal is None:
                raise InteractionBenchError("Offer the replay after the terminal message")
            if self._replay is not None:
                return False
            self._replay = self._encode(
                "replay", {"replay": replay, "frames": frames, "reason": reason}
            )
            self._condition.notify_all()
            return True

    @property
    def completed(self) -> bool:
        """Whether the terminal message has been set."""
        with self._condition:
            return self._terminal is not None

    def _idle(self, scene_sent: bool, received: int) -> bool:
        """Whether a connection has nothing new to send. Call with the condition held."""
        if self._closed or self._terminal is not None:
            return False
        scene_pending = not scene_sent and self._scene is not None
        return not scene_pending and received >= self._version

    def _client(self, connection: Any) -> None:
        request = getattr(connection, "request", None)
        handoff = getattr(request, "path", "/") == HANDOFF_PATH
        with self._condition:
            self._clients += 1
            self._condition.notify_all()
        received = 0
        scene_sent = False
        try:
            while True:
                with self._condition:
                    while self._idle(scene_sent, received):
                        self._condition.wait()
                    if self._closed:
                        return
                    scene = self._scene if not scene_sent else None
                    message = self._frame if received < self._version else None
                    received, terminal = self._version, self._terminal
                if scene is not None:
                    connection.send(scene)
                    scene_sent = True
                if message is not None:
                    connection.send(message)
                if terminal is not None:
                    connection.send(terminal)
                    replay = None
                    if handoff:
                        with self._condition:
                            self._condition.wait_for(
                                lambda: self._closed or self._replay is not None,
                                timeout=REPLAY_WAIT_S,
                            )
                            replay = self._replay
                    if replay is not None:
                        connection.send(replay)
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

    def __exit__(self, kind: object, error: object, trace: object) -> None:
        """Close the stream; while an error propagates, never replace it.

        If the block ends with an error before any terminal message was set, connected
        viewers receive a `failed` terminal (`cancelled` for KeyboardInterrupt) with no
        verified tick. No scene or frame is ever invented.
        """
        in_flight = error if isinstance(error, BaseException) else None
        if in_flight is not None and not self.completed:
            status = "cancelled" if isinstance(in_flight, KeyboardInterrupt) else "failed"
            try:
                self.complete({"status": status, "last_verified_tick": None})
            except BaseException as failure:
                in_flight.add_note(f"Sending the live terminal message also failed: {failure!r}")
        try:
            deadline = time.monotonic() + 0.25
            with self._condition:
                while (
                    self._terminal is not None and self._clients > 0 and time.monotonic() < deadline
                ):
                    self._condition.wait(timeout=max(0, deadline - time.monotonic()))
                self._closed = True
                self._condition.notify_all()
            self._server.shutdown()
            self._thread.join()
        except BaseException as failure:
            if in_flight is None:
                raise
            in_flight.add_note(f"Closing the live stream also failed: {failure!r}")
