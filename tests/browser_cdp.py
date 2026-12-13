"""A minimal Chrome DevTools Protocol client for browser tests: start a headless Chrome with its
own temporary profile, open pages, evaluate expressions and collect the console."""

import itertools
import json
import subprocess
import tempfile
import time
import urllib.request
from contextlib import ExitStack
from pathlib import Path
from typing import Any

from websockets.exceptions import WebSocketException
from websockets.sync.client import connect

CHROME_FLAGS = (
    "--headless=new",
    "--remote-debugging-port=0",
    "--no-first-run",
    "--no-default-browser-check",
    "--disable-extensions",
    # WebGL 2 through SwiftShader, so the test needs no GPU.
    "--use-angle=swiftshader",
    "--enable-unsafe-swiftshader",
    "--ignore-gpu-blocklist",
    "--window-size=1280,900",
)


class Browser:
    def __init__(self, chrome: str):
        self.profile = tempfile.TemporaryDirectory(prefix="ib-chrome-")
        self.process = subprocess.Popen(
            [chrome, *CHROME_FLAGS, f"--user-data-dir={self.profile.name}", "about:blank"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        marker = Path(self.profile.name) / "DevToolsActivePort"
        deadline = time.monotonic() + 60
        while not marker.is_file() and time.monotonic() < deadline:
            time.sleep(0.1)
        port = int(marker.read_text().split()[0])
        self.port = port
        targets = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/json").read())
        page = next(t for t in targets if t["type"] == "page")
        self._connection_context = ExitStack()
        try:
            self.socket = self._connection_context.enter_context(
                connect(page["webSocketDebuggerUrl"], max_size=None, open_timeout=10)
            )
            self.ids = itertools.count(1)
            self.events: list[dict[str, Any]] = []
            for domain in ("Runtime", "Page", "Log"):
                self.call(f"{domain}.enable")
            self.call("Page.setLifecycleEventsEnabled", enabled=True)
        except BaseException:
            self.close()
            raise

    def call(self, method: str, **params: Any) -> dict[str, Any]:
        event_start = len(self.events)
        number = next(self.ids)
        self.socket.send(json.dumps({"id": number, "method": method, "params": params}))
        while True:
            message = json.loads(self.socket.recv(timeout=60))
            if message.get("id") == number:
                if "error" in message:
                    raise RuntimeError(message["error"])
                result = dict(message.get("result", {}))
                if method == "Page.navigate" and result.get("loaderId"):
                    self._document_ready(result, event_start)
                return result
            self.events.append(message)

    def _document_ready(self, navigation: dict[str, Any], start: int) -> None:
        # A navigate RPC acknowledges starting navigation, before the new DOM exists. Match
        # its document, including events received before the acknowledgement, instead of
        # allowing a previous document or an iframe to satisfy readiness.
        deadline = time.monotonic() + 60
        while True:
            for event in self.events[start:]:
                p = event.get("params", {})
                if (
                    event.get("method") == "Page.lifecycleEvent"
                    and p.get("frameId") == navigation["frameId"]
                    and p.get("loaderId") == navigation["loaderId"]
                    and p.get("name") == "DOMContentLoaded"
                ):
                    return
            start = len(self.events)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("The requested main document did not become ready")
            self.events.append(json.loads(self.socket.recv(timeout=remaining)))

    def eval(self, expression: str) -> Any:
        result = self.call(
            "Runtime.evaluate", expression=expression, returnByValue=True, awaitPromise=True
        )
        if "exceptionDetails" in result:
            raise RuntimeError(result["exceptionDetails"])
        return result["result"].get("value")

    def wait(self, expression: str, timeout: float = 90) -> Any:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            value = self.eval(expression)
            if value:
                return value
            time.sleep(0.25)
        raise TimeoutError(f"{expression} stayed false; console: {self.console()[-20:]}")

    def console(self) -> list[str]:
        lines = []
        for event in self.events:
            method, params = event.get("method"), event.get("params", {})
            if method == "Runtime.consoleAPICalled":
                text = " ".join(
                    str(a.get("value", a.get("description", ""))) for a in params["args"]
                )
                lines.append(f"console.{params['type']}: {text}")
            elif method == "Runtime.exceptionThrown":
                lines.append("exception: " + json.dumps(params["exceptionDetails"])[:400])
            elif method == "Log.entryAdded" and params["entry"].get("source") != "rendering":
                lines.append("log: " + params["entry"]["text"][:300])
        return lines

    def close(self) -> None:
        """Close Chrome the way it closes itself (Browser.close: every Chrome process ends after
        writing its profile), wait for it to exit, and only then delete the profile. A signal
        alone could leave Chrome writing into the profile while it is deleted. A Chrome that does
        not answer is terminated, and killed after 10 s."""
        closing = False
        try:
            self._connection_context.close()
            closing = self._close_browser()
        finally:
            try:
                self.process.wait(30 if closing else 0)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                try:
                    self.process.wait(10)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
            self.profile.cleanup()

    def _close_browser(self) -> bool:
        """Ask Chrome to close (on its browser endpoint); whether it accepted."""
        try:
            endpoint = f"http://127.0.0.1:{self.port}/json/version"
            with urllib.request.urlopen(endpoint, timeout=10) as version:
                url = json.loads(version.read())["webSocketDebuggerUrl"]
            with connect(url, open_timeout=10) as browser:
                browser.send(json.dumps({"id": 1, "method": "Browser.close"}))
                return json.loads(browser.recv(timeout=10)).get("id") == 1
        except (OSError, ValueError, KeyError, TimeoutError, WebSocketException):
            return False
