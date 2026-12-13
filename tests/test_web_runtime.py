"""The generic browser viewer: one Godot 4.4.1 web build that loads each run's replay from the
results server.

Without Godot: both patches apply strictly to the packaged project, builds are identified and
verified, and wrong inputs are refused. With Godot 4.4.1 (`GODOT`) and its single-threaded web
template (`GODOT_WEB_TEMPLATE`), the runtime is really built; with Chrome (`CHROME`) it is really
run in a headless browser against the results server, alone and inside the results page.
"""

import hashlib
import json
import os
import shutil
import stat
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from interactionbench.evaluation import web_runtime
from interactionbench.evaluation.web_runtime import (
    MANIFEST,
    RUNTIME_PATCH,
    WebViewerError,
    find_web_viewer,
    verify_runtime,
)
from interactionbench.viewer_project import PROJECT_FILES, project_dir


def _patched(tmp_path: Path) -> Path:
    from evalkit.resources import THIRD_PARTY_DIR
    from evalkit.tools.ib_godot import apply_patch

    project = tmp_path / "project copy"
    project.mkdir()
    for name in PROJECT_FILES:
        shutil.copyfile(project_dir() / name, project / name)
    assert apply_patch(THIRD_PARTY_DIR / "viewer.patch", project, strip=3) is not None
    assert apply_patch(RUNTIME_PATCH, project, strip=1) == []  # exact, no offsets
    return project


def test_both_patches_apply_strictly_to_the_packaged_viewer(tmp_path: Path):
    viewer = (_patched(tmp_path) / "viewer.gd").read_text()
    # the evaluator's web entry point and JavaScript bridge
    assert "JavaScriptBridge.create_callback(_js_seek)" in viewer and "ib-ready" in viewer
    # the runtime: an unpackaged replay is fetched from data/NAME.json beside the page
    assert "await _fetch_web_replay(name)" in viewer
    assert "new URL('data/', window.location.href)" in viewer
    assert 'location.begins_with("user://")' in viewer
    # the live hand-off is still there for the desktop viewer
    assert '"/handoff"' in viewer and "_receive_replay" in viewer
    # the packaged project itself is never written
    assert "_fetch_web_replay" not in (project_dir() / "viewer.gd").read_text()


def fake_identity(**changes: str) -> dict[str, str]:
    """A build identity of this installation's viewer code (with `changes`)."""
    identity = {
        **web_runtime.installed_identity(),
        "template_sha256": "0" * 64,
        "godot": "4.4.1.stable.official",
        **changes,
    }
    return {**identity, "build_id": web_runtime.identity_digest(identity)}


def _fake_build(
    folder: Path,
    files: tuple[str, ...] = ("index.html", "index.js", "index.wasm", "index.pck"),
    identity: dict[str, str] | None = None,
) -> Path:
    folder.mkdir(parents=True)
    listing = {}
    for name in files:
        (folder / name).write_bytes(name.encode())
        listing[name] = hashlib.sha256(name.encode()).hexdigest()
    (folder / MANIFEST).write_text(
        json.dumps(
            {
                "schema": web_runtime.SCHEMA,
                "identity": fake_identity() if identity is None else identity,
                "files": listing,
            }
        )
    )
    return folder


def test_builds_are_verified_and_the_newest_valid_one_is_found(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("INTERACTIONBENCH_CACHE_DIR", str(tmp_path / "cache"))
    assert find_web_viewer()[0] is None and "interactionbench web-viewer" in find_web_viewer()[1]
    root = web_runtime.runtime_root()
    old = _fake_build(root / "aaaa")
    time.sleep(0.05)
    new = _fake_build(root / "bbbb")
    os.utime(old, (time.time() - 100, time.time() - 100))
    assert find_web_viewer()[0] == new
    (new / "index.wasm").write_bytes(b"changed")
    assert verify_runtime(new, required=False) is None
    assert find_web_viewer()[0] == old  # a damaged build is never chosen
    with pytest.raises(WebViewerError, match="changed after the build"):
        find_web_viewer(new)
    partial = _fake_build(tmp_path / "partial", files=("index.html", "index.js"))
    with pytest.raises(WebViewerError, match="lacks index.wasm"):
        verify_runtime(partial)


@pytest.mark.parametrize(
    ("manifest", "reason"),
    [
        ([], "is not interactionbench.web-viewer.v1"),
        ("text", "is not interactionbench.web-viewer.v1"),
        (None, "is not interactionbench.web-viewer.v1"),
        ({"schema": "interactionbench.web-viewer.v1"}, "lists no files"),
        ({"schema": "interactionbench.web-viewer.v1", "files": []}, "lists no files"),
        ({"identity": "x"}, "identity is not an object"),
        ({"identity": None}, "identity is not an object"),
        ({"identity": {}}, "has no project_sha256"),
        ({"identity": "fake:godot=", "drop": "godot"}, "names no Godot version"),
        ({"identity": "fake:build_id=0000000000000000"}, "build_id does not match"),
        ({"files": {"index.html": "not a digest"}}, "invalid file entry"),
        ({"files": {"../index.html": "0" * 64}}, "invalid file entry"),
        ({"files": {"index.html": 5}}, "invalid file entry"),
        ({"files": {".hidden.js": "0" * 64}}, "invalid file entry"),
        ({"files": {"notes.txt": "0" * 64}}, "invalid file entry"),
    ],
)
def test_malformed_manifests_are_refused_in_both_modes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, manifest: Any, reason: str
):
    """Any JSON shape is refused the same way: WebViewerError when the build is required, None
    in discovery (the cache scan), never another exception; a build without a complete, self-
    consistent identity is never accepted."""
    monkeypatch.setenv("INTERACTIONBENCH_CACHE_DIR", str(tmp_path / "cache"))
    folder = _fake_build(web_runtime.runtime_root() / "broken")
    document = json.loads((folder / MANIFEST).read_text())
    if isinstance(manifest, dict) and "schema" not in manifest:
        changes = dict(manifest)
        identity = changes.pop("identity", None)
        drop = changes.pop("drop", None)
        if isinstance(identity, str) and identity.startswith("fake:"):
            key, _, value = identity[len("fake:") :].partition("=")
            identity = {**document["identity"], key: value}
            if drop:
                identity.pop(drop)
        if identity is not None or "identity" in manifest:
            document["identity"] = identity
        if "files" in changes:
            document["files"] = {**document["files"], **changes["files"]}
        written: Any = document
    else:
        written = manifest
    (folder / MANIFEST).write_text(json.dumps(written))
    with pytest.raises(WebViewerError, match=reason):
        verify_runtime(folder)
    assert verify_runtime(folder, required=False) is None
    assert find_web_viewer()[0] is None
    with pytest.raises(WebViewerError):
        find_web_viewer(folder)


def test_builds_of_another_viewer_version_are_never_served(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """After an upgrade the cache may hold builds made from an older viewer project or patch: they
    verify (their own files are intact) but speak another protocol, so discovery skips them and
    says so, and an explicit --web-viewer of one is refused with what differs."""
    monkeypatch.setenv("INTERACTIONBENCH_CACHE_DIR", str(tmp_path / "cache"))
    root = web_runtime.runtime_root()
    stale = _fake_build(root / "old", identity=fake_identity(runtime_patch_sha256="1" * 64))
    assert verify_runtime(stale) is not None  # intact, but not this installation's
    found, note = find_web_viewer()
    assert found is None and "another version of the viewer" in note and "1 browser" in note
    with pytest.raises(WebViewerError, match="runtime_patch_sha256 differ"):
        find_web_viewer(stale)
    current = _fake_build(root / "current")
    os.utime(current, (time.time() - 1000, time.time() - 1000))  # older, but compatible
    assert find_web_viewer() == (current, "the newest browser viewer build in the cache")
    # an installed-code change (here the runtime patch) makes the current build stale too
    installed = web_runtime.installed_identity()
    monkeypatch.setattr(
        web_runtime, "installed_identity", lambda: {**installed, "runtime_patch_sha256": "2" * 64}
    )
    assert find_web_viewer()[0] is None
    with pytest.raises(WebViewerError, match="another version of the viewer"):
        find_web_viewer(current)


def _fake_godot(tmp_path: Path, version: str) -> Path:
    if sys.platform == "win32":
        program = tmp_path / "godot.cmd"
        program.write_text(f"@echo {version}\r\n")
    else:
        program = tmp_path / "godot"
        program.write_text(f"#!/bin/sh\necho {version}\n")
        program.chmod(program.stat().st_mode | stat.S_IXUSR)
    return program


def test_wrong_godot_or_template_is_refused_before_building(tmp_path: Path):
    template = tmp_path / "web_nothreads_release.zip"
    template.write_bytes(b"not a zip")
    with pytest.raises(WebViewerError, match="pinned to 4.4.1"):
        web_runtime.build_web_viewer(_fake_godot(tmp_path, "4.3.stable.official"), template)
    with pytest.raises(WebViewerError, match="not a zip"):
        web_runtime.build_web_viewer(_fake_godot(tmp_path, "4.4.1.stable.official"), template)


# ---- with Godot 4.4.1, its web template and Chrome ---------------------------------------------


def _inputs() -> tuple[str, Path]:
    godot = os.environ.get("GODOT") or shutil.which("godot")
    template = os.environ.get("GODOT_WEB_TEMPLATE")
    if not godot or not template:
        pytest.skip("set GODOT (4.4.1) and GODOT_WEB_TEMPLATE (web_nothreads_release.zip)")
    return godot, Path(template)


@pytest.fixture(scope="module")
def runtime(tmp_path_factory: pytest.TempPathFactory) -> Path:
    godot, template = _inputs()
    out = tmp_path_factory.mktemp("runtime") / "viewer build"
    built = Path(web_runtime.build_web_viewer(godot, template, out))
    assert built == out.resolve()
    return built


@pytest.mark.godot
def test_the_runtime_is_built_once_and_verified(runtime: Path):
    godot, template = _inputs()
    manifest = verify_runtime(runtime)
    assert manifest is not None and set(manifest["files"]) >= {
        "index.html", "index.js", "index.wasm", "index.pck"
    }  # fmt: skip
    assert manifest["identity"]["godot"].startswith("4.4.1.stable")
    stamp = (runtime / "index.pck").stat().st_mtime_ns
    assert Path(web_runtime.build_web_viewer(godot, template, runtime)) == runtime
    assert (runtime / "index.pck").stat().st_mtime_ns == stamp  # an identical build is reused


def _chrome() -> str:
    chrome = os.environ.get("CHROME")
    if not chrome:
        pytest.skip("set CHROME to a Chrome or Chromium executable for the browser tests")
    return chrome


@pytest.fixture(scope="module")
def served(runtime: Path, tmp_path_factory: pytest.TempPathFactory) -> Any:
    pytest.importorskip("mujoco")
    pytest.importorskip("yaml")
    pytest.importorskip("websockets")
    from evaluation_fixtures import write_trial

    from interactionbench.evaluation import evaluate
    from interactionbench.evaluation.server import ResultsApp, make_server
    from interactionbench.execution import run_attempt

    base = tmp_path_factory.mktemp("browser") / "with spaces"
    paths = write_trial(base)
    outcome, _ = run_attempt(paths["setup"], "pd")
    assert evaluate(outcome, paths["config"]).status == "completed"
    app = ResultsApp([paths["runs"]], state=base / "state", web_viewer=runtime)
    server = make_server(app, 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield SimpleServer(app, f"http://127.0.0.1:{server.server_address[1]}")
    server.shutdown()
    server.server_close()
    app.close()


class SimpleServer:
    def __init__(self, app: Any, base: str):
        self.app, self.base = app, base


@pytest.mark.godot
def test_the_runtime_plays_a_replay_served_for_one_run(served: SimpleServer):
    from browser_cdp import Browser

    page = served.app.page("handshake-mini")
    name = next(n for n in page.replays if n.startswith("p"))
    item, output = page.replays[name]
    frames = len(json.loads((item.folder / output).read_text())["frames"])
    assert name not in page.assets  # a trial without a saved scene: the built-in world
    browser = Browser(_chrome())
    try:
        browser.call(
            "Page.addScriptToEvaluateOnNewDocument",
            source="window.__ib=[];window.addEventListener('message',e=>window.__ib.push(e.data));",
        )
        browser.call(
            "Page.navigate",
            url=f"{served.base}/sets/handshake-mini/viewer3d/index.html?replay={name}",
        )
        ready = browser.wait("window.__ib.find((m) => m && m.type === 'ib-ready')", 180)
        assert ready["frames"] == frames
        assert browser.eval("window.ibViewer.currentFrame") == 0
        browser.eval("window.ibViewer.seek(12)")
        browser.wait("window.ibViewer.currentFrame === 12", 20)
        browser.eval("window.ibViewer.play(true)")
        browser.wait("window.ibViewer.currentFrame > 12", 20)
        browser.eval("window.ibViewer.play(false)")
        paused = browser.eval("window.ibViewer.currentFrame")
        time.sleep(0.5)
        assert browser.eval("window.ibViewer.currentFrame") == paused
        assert browser.eval("document.querySelector('canvas') !== null")
        errors = [
            line for line in browser.console() if "SCRIPT ERROR" in line or "exception" in line
        ]
        assert errors == []
    finally:
        browser.close()


@pytest.fixture(scope="module")
def served_scene(runtime: Path, tmp_path_factory: pytest.TempPathFactory) -> Any:
    """The results server with one evaluated trial that ran in a saved scene with a GLB asset."""
    pytest.importorskip("mujoco")
    pytest.importorskip("yaml")
    pytest.importorskip("websockets")
    from test_evaluation_scenes import scene_trial

    from interactionbench.evaluation import evaluate
    from interactionbench.evaluation.server import ResultsApp, make_server

    base = tmp_path_factory.mktemp("browser scene") / "with spaces"
    paths, outcome = scene_trial(base / "trial")
    assert evaluate(outcome, paths["config"]).status == "completed"
    app = ResultsApp([paths["runs"]], state=base / "state", web_viewer=runtime)
    server = make_server(app, 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield SimpleServer(app, f"http://127.0.0.1:{server.server_address[1]}")
    server.shutdown()
    server.server_close()
    app.close()


@pytest.mark.godot
@pytest.mark.parametrize("kind", ["k", "p"])
def test_the_runtime_shows_a_replay_in_its_saved_scene(served_scene: SimpleServer, kind: str):
    """Kinematic and physics panes both load the run's saved scene: its document from the replay
    and its GLB asset from the server, checked against its SHA-256 by the viewer; never the
    built-in world in its place."""
    from browser_cdp import Browser

    page = served_scene.app.page("handshake-mini")
    name = next(n for n in page.replays if n.startswith(kind))
    item, output = page.replays[name]
    replay = json.loads((item.folder / output).read_text())
    assert replay["schema"] == "interactionbench.replay.v2" and name in page.assets
    identity = "|".join(replay["scene"][p]["sha256"] for p in ("physical", "visual"))
    browser = Browser(_chrome())
    try:
        browser.call(
            "Page.navigate",
            url=f"{served_scene.base}/sets/handshake-mini/viewer3d/index.html?replay={name}",
        )
        scene = browser.wait("window.ibScene", 180)
        assert scene["error"] == "" and scene["identity"] == identity
        assert "asset:room" in scene["nodes"] and "physical:crate" in scene["nodes"]
        browser.wait("window.ibViewer && window.ibViewer.currentFrame === 0", 60)
        browser.eval("window.ibViewer.seek(10)")
        browser.wait("window.ibViewer.currentFrame === 10", 20)
        errors = [
            line for line in browser.console() if "SCRIPT ERROR" in line or "exception" in line
        ]
        assert errors == []
    finally:
        browser.close()


@pytest.mark.godot
def test_the_results_page_drives_every_viewer_with_one_timeline(served: SimpleServer):
    from browser_cdp import Browser

    browser = Browser(_chrome())
    try:
        browser.call("Page.navigate", url=f"{served.base}/sets/handshake-mini/#viewer")
        browser.wait("document.querySelectorAll('iframe').length === 2", 60)
        assert browser.eval("document.querySelectorAll('img.vimg').length") == 1  # the human
        # Both 3D panes must be on screen: browsers pause the animation frames of hidden iframes.
        browser.call(
            "Emulation.setDeviceMetricsOverride",
            width=1600,
            height=2600,
            deviceScaleFactor=1,
            mobile=False,
        )
        # Detailed captions now live in contextual help. Check genuine rendered frames and
        # their parent acknowledgements, plus visibility, rather than matching hidden copy.
        shown = (
            "(ui.v3||[]).filter(x=>x.ready&&x.reported==={0}&&"
            "x.frame.contentWindow.ibViewer&&x.frame.contentWindow.ibViewer.currentFrame==={0}&&"
            "x.frame.getBoundingClientRect().width>0&&x.frame.getBoundingClientRect().height>0&&"
            "x.frame.getBoundingClientRect().left>=0&&x.frame.getBoundingClientRect().top>=0&&"
            "x.frame.getBoundingClientRect().right<=innerWidth&&"
            "x.frame.getBoundingClientRect().bottom<=innerHeight).length"
        )
        try:
            browser.wait(shown.format("0") + " >= 2", 240)
        except TimeoutError as error:
            log = (served.app.state / "logs" / "server.log").read_text()[-3000:]
            raise AssertionError(f"{error}\nserver log:\n{log}") from error
        browser.eval(
            "[...document.querySelectorAll('button')].find((b) => b.textContent.trim() === "
            "'Play').click()"
        )
        browser.wait(shown.format("30") + " >= 2", 120)
        text = browser.eval("document.body.innerText")
        details = browser.eval("document.body.textContent")
        assert "stick figure from the human joints" in details and "Hand gap now" in text
        human = browser.eval("document.querySelector('img.vimg').getAttribute('src')")
        # a frame URL names the evaluation it comes from, so a cached frame is never stale
        path, _, version = human.partition("?v=")
        assert path.startswith("frames/") and path.endswith(".jpg") and len(version) == 16
        # An animation frame stamped before Play was pressed (the frame already queued) never
        # moves the shared timeline below frame 0, and a readout never formats a missing sample.
        start = (
            "(() => { const r = vw(); r.play = false; vstop(); r.frame = 0; vsync();"
            " [...document.querySelectorAll('button')].find((b) => b.textContent.trim() === "
            "'Play').click(); const t = performance.now(); vtick(t - 5000); vtick(t - 6000);"
            " return [vw().frame, vw().play, ui.v.text.textContent]; })()"
        )
        frame, playing, readout = browser.eval(start)
        assert frame == 0 and playing and readout.startswith("Frame 0 of ")
        browser.wait("vw().frame > 3", 60)
        toggle = (
            "[...document.querySelectorAll('button')].find((b) => "
            "['Play', 'Pause'].includes(b.textContent.trim())).click()"
        )
        # quick Pause / Play from a known state (paused at frame 0): one animation loop at a
        # time, never a negative frame, and the run still plays to its last frame
        browser.eval(f"(() => {{ if (vw().play) {toggle}; vw().frame = 0; vsync(); }})()")
        assert browser.eval("vw().play") is False
        for _ in range(3):
            browser.eval(toggle)  # Play
            browser.eval(toggle)  # Pause
        assert browser.eval("vw().play") is False and browser.eval("vw().frame") >= 0
        browser.eval(toggle)  # Play
        browser.wait("vw().frame >= ui.v.g.n - 1 && !vw().play", 120)
        assert browser.eval("vw().frame") == browser.eval("ui.v.g.n - 1")
        exceptions = [line for line in browser.console() if line.startswith("exception")]
        assert exceptions == [], exceptions
        log = (served.app.state / "logs" / "server.log").read_text()
        assert "-1.jpg" not in log and "/00-" not in log
    finally:
        browser.close()


@pytest.fixture(scope="module")
def served_ratios(runtime: Path, tmp_path_factory: pytest.TempPathFactory) -> Any:
    """The results server with the set `ratios`: two trials of one clip evaluated with the height
    ratios 0.5 (method a) and 1.0 (method b)."""
    pytest.importorskip("mujoco")
    pytest.importorskip("yaml")
    pytest.importorskip("websockets")
    import yaml
    from evaluation_fixtures import write_trial

    from interactionbench.evaluation import evaluate
    from interactionbench.evaluation.server import ResultsApp, make_server
    from interactionbench.execution import run_attempt

    base = tmp_path_factory.mktemp("browser ratios") / "with spaces"
    paths = write_trial(base)
    results = {}
    for method, run_id, ratio in (("a", "first", 0.5), ("b", "second", 1.0)):
        outcome, _ = run_attempt(paths["setup"], run_id)
        document = yaml.safe_load(paths["config"].read_text())
        document.update(name="ratios", method=method)
        document["options"] = {"plots": False, "frames": False, "height_ratio": ratio}
        config = paths["config"].with_name(f"ratios-{method}.yaml")
        config.write_text(yaml.safe_dump(document))
        results[method] = evaluate(outcome, config)
        assert results[method].status == "completed", results[method].reason
    app = ResultsApp([paths["runs"]], state=base / "state", web_viewer=runtime)
    server = make_server(app, 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    served = SimpleServer(app, f"http://127.0.0.1:{server.server_address[1]}")
    served.results = results  # type: ignore[attr-defined]
    yield served
    server.shutdown()
    server.server_close()
    app.close()


@pytest.mark.godot
def test_the_viewer_reads_each_runs_own_scaled_human_in_the_browser(served_ratios: Any):
    """In Chrome, choosing method b and then method a for a viewer with the page's own controls:
    the "difference from the human" readout and its worst frame use that run's own scaled human
    (ratio 1.0, then 0.5), and the hand-gap chart names that run's ratio."""
    from browser_cdp import Browser
    from test_evaluation_sets import _expected, fmt

    page = served_ratios.app.page("ratios")
    (table,) = json.loads(
        page.scripts["data.js"].split("window.EM_DATA.data = ", 1)[1].split(";\nwindow", 1)[0]
    )["tables"]
    expected = {
        m: _expected(r, table["run_frames"][m]["window"]) for m, r in served_ratios.results.items()
    }
    assert fmt(expected["a"]["d0"]) != fmt(expected["b"]["d0"])
    browser = Browser(_chrome())
    try:
        browser.call("Page.navigate", url=f"{served_ratios.base}/sets/ratios/#viewer")
        browser.wait("document.body.innerText.includes('Show me where')", 60)

        def control(label: str, value: str) -> None:
            browser.eval(
                f"(() => {{ const e = [...document.querySelectorAll('select')].find((x) => "
                f"x.getAttribute('aria-label') === {json.dumps(label)}); e.value = "
                f"{json.dumps(value)}; e.dispatchEvent(new Event('change')); }})()"
            )

        def choose(method: str) -> dict[str, Any]:
            browser.eval(
                "[...document.querySelectorAll('button')].find((b) => "
                "b.textContent.trim() === 'Edit').click()"
            )
            browser.wait("!!document.querySelector('[aria-label=\"Retargeting of viewer 1\"]')", 20)
            control("Retargeting of viewer 1", method)
            browser.eval(
                "[...document.querySelectorAll('button')].find((b) => "
                "b.textContent.trim() === 'Done').click()"
            )
            control("Jump using the flags of", "1")
            control("Show me where", "far_human")
            browser.eval("(() => { vw().frame = 0; vsync(); })()")
            far = browser.eval("ui.v.text.textContent")
            control("Show me where", "hand_gap")
            legend = browser.eval(
                "[...document.querySelectorAll('.gleg')].map((e) => e.innerText).join(' ')"
            )
            chosen = browser.eval("vw().tiles[0].method")
            return {"far": far, "legend": legend, "chosen": chosen}

        for method in ("b", "a"):
            shown, want = choose(method), expected[method]
            assert shown["chosen"] == method
            assert f"Difference from the human now: {fmt(want['d0'])} cm" in shown["far"], shown
            assert f"at frame {want['worst']}" in shown["far"], shown
            assert f"human scaled to the robot's size (× {want['ratio']:.3f}" in shown["legend"]
        exceptions = [line for line in browser.console() if line.startswith("exception")]
        assert exceptions == [], exceptions
    finally:
        browser.close()


@pytest.fixture(scope="module")
def served_rates(runtime: Path, tmp_path_factory: pytest.TempPathFactory) -> Any:
    """The results server with the set `rates`: two trials of one clip evaluated with method a at
    human.fps 30 (31 frames) and method b at human.fps 15 (16 frames), frames rendered."""
    pytest.importorskip("mujoco")
    pytest.importorskip("yaml")
    pytest.importorskip("websockets")
    import yaml
    from evaluation_fixtures import write_trial

    from interactionbench.evaluation import evaluate
    from interactionbench.evaluation.server import ResultsApp, make_server
    from interactionbench.execution import run_attempt

    base = tmp_path_factory.mktemp("browser rates") / "with spaces"
    paths = write_trial(base)
    results = {}
    for method, run_id, fps in (("a", "first", 30), ("b", "second", 15)):
        outcome, _ = run_attempt(paths["setup"], run_id)
        document = yaml.safe_load(paths["config"].read_text())
        document.update(name="rates", method=method, options={"plots": False})
        document["human"] = {**document["human"], "fps": fps}
        config = paths["config"].with_name(f"rates-{method}.yaml")
        config.write_text(yaml.safe_dump(document))
        results[method] = evaluate(outcome, config)
        assert results[method].status == "completed", results[method].reason
    app = ResultsApp([paths["runs"]], state=base / "state", web_viewer=runtime)
    server = make_server(app, 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    served = SimpleServer(app, f"http://127.0.0.1:{server.server_address[1]}")
    served.results = results  # type: ignore[attr-defined]
    yield served
    server.shutdown()
    server.server_close()
    app.close()


@pytest.mark.godot
def test_runs_at_different_frame_rates_share_one_timeline_in_the_browser(served_rates: Any):
    """In Chrome with the real viewer build, viewer 2 shows method a (30 fps) and viewer 3, chosen
    with the page's own controls, method b (15 fps). Scrubbing the shared timeline seeks each 3D
    replay to its own frame nearest that time (0.67 s: frames 20 and 10; 0.5 s: 15 and 7 or 8;
    1.0 s: 30 and 15); captions and hand-gap readouts name those frames, their times and stored
    values; and playing to the end brings the 15 fps run to its own last frame, never "ended"
    halfway through the timeline."""
    import math

    from browser_cdp import Browser
    from test_evaluation_sets import fmt

    results = served_rates.results
    rate = {m: float(r.record["results"]["clip"]["fps"]) for m, r in results.items()}
    values = {
        m: json.loads((r.directory / "gap_curves.json").read_text())["candidates"][m]["values"]
        for m, r in results.items()
    }
    assert rate["a"] == pytest.approx(30, rel=1e-6) and rate["b"] == pytest.approx(15, rel=1e-6)

    def own(frame: int) -> int:  # b's recorded frame nearest the time of timeline frame `frame`
        return math.floor(frame / rate["a"] * rate["b"] + 0.5)

    browser = Browser(_chrome())
    try:
        browser.call("Page.navigate", url=f"{served_rates.base}/sets/rates/#viewer")
        browser.call(
            "Emulation.setDeviceMetricsOverride",
            width=1600,
            height=2600,
            deviceScaleFactor=1,
            mobile=False,
        )
        browser.wait("document.body.innerText.includes('Show me where')", 60)
        browser.eval(  # the Edit button in viewer 3's own header
            "[...document.querySelectorAll('.thead')].find((t) => t.querySelector('b') && "
            "t.querySelector('b').textContent === 'Viewer 3').querySelector('button').click()"
        )
        browser.wait("!!document.querySelector('[aria-label=\"Retargeting of viewer 3\"]')", 20)
        browser.eval(
            "(() => { const e = document.querySelector('[aria-label=\"Retargeting of viewer 3\"]');"
            " e.value = 'b'; e.dispatchEvent(new Event('change')); })()"
        )
        browser.eval(
            "[...document.querySelectorAll('button')].find((b) => "
            "b.textContent.trim() === 'Done').click()"
        )
        tiles = browser.eval(
            "vw().tiles.slice(0, vw().count).map((t) => [t.kind, t.method, t.mode])"
        )
        assert tiles == [["human", "a", "kinematic"], ["robot", "a", "kinematic"],
                         ["robot", "b", "kinematic"]]  # fmt: skip
        replay = browser.eval(
            "(() => { const c = vw().tiles[1].clip, r = DEMO.viewer3d.replays[c];"
            " return { a: r.a.kinematic, b: r.b.kinematic }; })()"
        )
        frame_of = (
            "(m) => [...document.querySelectorAll('iframe')].find((f) => f.src.includes("
            "'replay=' + m)).contentWindow.ibViewer.currentFrame"
        )
        # Detailed captions now live in contextual help. Check genuine rendered frames and
        # their parent acknowledgements, plus visibility, rather than matching hidden copy.
        shown = (
            "(ui.v3||[]).filter(x=>x.ready&&x.reported==={0}&&"
            "x.frame.contentWindow.ibViewer&&x.frame.contentWindow.ibViewer.currentFrame==={0}&&"
            "x.frame.getBoundingClientRect().width>0&&x.frame.getBoundingClientRect().height>0&&"
            "x.frame.getBoundingClientRect().left>=0&&x.frame.getBoundingClientRect().top>=0&&"
            "x.frame.getBoundingClientRect().right<=innerWidth&&"
            "x.frame.getBoundingClientRect().bottom<=innerHeight).length"
        )
        try:
            browser.wait(shown.format("0") + " >= 2", 240)
        except TimeoutError as error:
            log = (served_rates.app.state / "logs" / "server.log").read_text()[-3000:]
            raise AssertionError(f"{error}\nserver log:\n{log}") from error
        assert browser.eval("ui.v.g.n") == 31  # the timeline covers the clip at 30 fps
        for f in (20, 15, 16, 30):
            k = own(f)
            browser.eval(
                "(() => { const e = document.querySelector("
                "'input[aria-label=\"Pause at a frame\"]');"
                f" e.value = '{f}'; e.dispatchEvent(new Event('input')); }})()"
            )
            at = (
                f"(() => {{ const at = {frame_of}; return at({json.dumps(replay['a'])}) === {f}"
                f" && at({json.dumps(replay['b'])}) === {k}; }})()"
            )
            browser.wait(at, 60)
            browser.wait(
                f"document.body.textContent.includes('frame {k} ({k / rate['b']:.2f} s)"
                f" · the viewer shows frame {k}')",
                60,
            )
            text = browser.eval("document.body.innerText")
            details = browser.eval("ui.v3.map(x=>x.cap.textContent).join(' ')")
            assert f"16 frames at 15.00 fps · frame {k} ({k / rate['b']:.2f} s)" in details
            assert f"31 frames at 30.00 fps · frame {f} ({f / rate['a']:.2f} s)" in details
            assert f"Hand gap now: {fmt(values['b'][k])} cm" in text
            assert f"Hand gap now: {fmt(values['a'][f])} cm" in text
            assert "run ended" not in text.lower()
            human = browser.eval("document.querySelector('img.vimg').getAttribute('src')")
            human_fps = browser.eval("DEMO.frames[vw().tiles[0].clip].human.fps")
            mine = math.floor(f / rate["a"] * human_fps + 0.5)
            assert human.split("?")[0].endswith(f"/human/{mine:04d}.jpg"), human
        # play from the start to the end: the 15 fps replay ends on its own last frame
        browser.eval("(() => { const r = vw(); r.play = false; vstop(); r.frame = 0; vsync(); })()")
        browser.eval(
            "[...document.querySelectorAll('button')].find((b) => b.textContent.trim() === "
            "'Play').click()"
        )
        browser.wait("vw().frame >= ui.v.g.n - 1 && !vw().play", 120)
        browser.wait(
            f"(() => {{ const at = {frame_of}; return at({json.dumps(replay['a'])}) === 30"
            f" && at({json.dumps(replay['b'])}) === 15; }})()",
            60,
        )
        assert "run ended" not in browser.eval("document.body.innerText").lower()
        exceptions = [line for line in browser.console() if line.startswith("exception")]
        assert exceptions == [], exceptions
    finally:
        browser.close()


@pytest.mark.godot
def test_the_rules_tab_applies_a_scenario_in_the_browser(served: SimpleServer):
    """The visible Apply of the Rules tab in Chrome: edit the trigger and the hold, Apply, and
    the Viewer's physics card shows the run's physics computed again with that scenario."""
    from browser_cdp import Browser

    browser = Browser(_chrome())
    try:
        browser.call("Page.navigate", url=f"{served.base}/sets/handshake-mini/#rules")
        browser.wait("document.body.innerText.includes('Apply to the evaluations')", 60)

        def control(label: str, value: str, event: str) -> None:
            browser.eval(
                f"(() => {{ const e = [...document.querySelectorAll('input, select')].find((x) => "
                f"x.getAttribute('aria-label') === {json.dumps(label)}); e.value = "
                f"{json.dumps(value)}; e.dispatchEvent(new Event({json.dumps(event)})); }})()"
            )

        def click(prefix: str) -> None:
            browser.eval(
                "[...document.querySelectorAll('button')].find((b) => "
                f"b.textContent.trim().startsWith({json.dumps(prefix)})).click()"
            )

        click("Next: When it happens")
        control("How close", "28", "change")
        control("How long", "3", "change")
        click("Next: How long it holds")
        control("Frames in a row", "4", "input")
        control("Success distance", "25", "change")
        click("Apply to clip")
        browser.wait(
            "document.body.innerText.includes('Scenario applied to clip') || "
            "document.body.innerText.includes('Apply failed')",
            240,
        )
        text = browser.eval("document.body.innerText")
        assert "Apply failed" not in text and "Scenario applied to clip" in text
        assert browser.eval("st.applied.scenarioDoc.trigger.tau_m") == 0.28
        value = browser.eval(
            "(() => { const p = st.applied.physics; const m = Object.keys(p)[0];"
            " const r = Object.keys(p[m])[0]; return fmt(p[m][r].interaction.hand_gap_cm"
            ".physics_window_mean); })()"
        )
        stored = browser.eval(
            "(() => { const c = st.applied.clip, p = DEMO.physics[c]; const m = Object.keys(p)[0];"
            " const r = Object.keys(p[m])[0]; return fmt(p[m][r].interaction.hand_gap_cm"
            ".physics_window_mean); })()"
        )
        assert value != stored
        browser.eval("location.hash = '#viewer'")
        browser.wait(f"document.body.innerText.includes('physics output {value}')", 60)
        exceptions = [line for line in browser.console() if line.startswith("exception")]
        assert exceptions == [], exceptions
    finally:
        browser.close()


@pytest.fixture(scope="module")
def served_boundary(runtime: Path, tmp_path_factory: pytest.TempPathFactory) -> Any:
    """The results server with the set `boundary` of tests/test_timeline_coverage.py: method a at
    60 fps (91 frames, 1.5 s) and method b at 15 fps (16 frames, its last sample at 1.0 s)."""
    pytest.importorskip("mujoco")
    pytest.importorskip("yaml")
    pytest.importorskip("websockets")
    from test_timeline_coverage import boundary_set

    from interactionbench.evaluation.server import ResultsApp, make_server

    base = tmp_path_factory.mktemp("browser boundary") / "with spaces"
    results = boundary_set(base)
    app = ResultsApp(results["roots"], state=base / "state", web_viewer=runtime)
    server = make_server(app, 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    served = SimpleServer(app, f"http://127.0.0.1:{server.server_address[1]}")
    served.results = results  # type: ignore[attr-defined]
    yield served
    server.shutdown()
    server.server_close()
    app.close()


@pytest.mark.godot
def test_a_shorter_3d_pane_holds_its_last_frame_past_its_end_in_the_browser(served_boundary: Any):
    """In Chrome with the real viewer build: viewer 2 shows a (60 fps, 1.5 s) and viewer 3, chosen
    with the page's own controls, b (15 fps, last sample at 1.0 s). At timeline frame 60 (1.0 s)
    b's replay shows its frame 15 with its hand gap. At frame 61 (1.0167 s, where b's nearest
    frame still rounds to 15) and at frame 90, b's replay holds frame 15, its caption says the run
    ended, and no hand gap of it is current ("no data"), while a's replay is at the timeline's
    frame with its own value."""
    from browser_cdp import Browser
    from test_evaluation_sets import fmt
    from test_timeline_coverage import _rate, _values, nearest

    results = served_boundary.results
    fa, fb = _rate(results["a"]), _rate(results["b"])
    va, vb = _values(results["a"]), _values(results["b"])
    browser = Browser(_chrome())
    try:
        browser.call("Page.navigate", url=f"{served_boundary.base}/sets/boundary/#viewer")
        browser.call(
            "Emulation.setDeviceMetricsOverride",
            width=1600,
            height=2600,
            deviceScaleFactor=1,
            mobile=False,
        )
        browser.wait("document.body.innerText.includes('Show me where')", 60)
        browser.eval(  # the Edit button in viewer 3's own header
            "[...document.querySelectorAll('.thead')].find((t) => t.querySelector('b') && "
            "t.querySelector('b').textContent === 'Viewer 3').querySelector('button').click()"
        )
        browser.wait("!!document.querySelector('[aria-label=\"Retargeting of viewer 3\"]')", 20)
        for label, value in (
            ("Retargeting of viewer 3", "b"),
            ("Physics run of viewer 3", "kinematic"),
        ):
            browser.eval(
                f"(() => {{ const e = document.querySelector('[aria-label=\"{label}\"]');"
                f" e.value = '{value}'; e.dispatchEvent(new Event('change')); }})()"
            )
        browser.eval(
            "[...document.querySelectorAll('button')].find((b) => "
            "b.textContent.trim() === 'Done').click()"
        )
        browser.eval(
            "(() => { const e = document.querySelector('[aria-label=\"Jump using the flags of\"]');"
            " e.value = '3'; e.dispatchEvent(new Event('change')); })()"
        )
        tiles = browser.eval(
            "vw().tiles.slice(0, vw().count).map((t) => [t.kind, t.method, t.mode])"
        )
        assert [t[0] for t in tiles] == ["human", "robot", "robot"]
        assert tiles[1][1:] == ["a", "kinematic"] and tiles[2][1:] == ["b", "kinematic"]
        replay = browser.eval(
            "(() => { const c = vw().tiles[1].clip, r = DEMO.viewer3d.replays[c];"
            " return { a: r.a.kinematic, b: r.b.kinematic }; })()"
        )
        frame_of = (
            "(m) => [...document.querySelectorAll('iframe')].find((f) => f.src.includes("
            "'replay=' + m)).contentWindow.ibViewer.currentFrame"
        )
        # Detailed captions now live in contextual help. Check genuine rendered frames and
        # their parent acknowledgements, plus visibility, rather than matching hidden copy.
        shown = (
            "(ui.v3||[]).filter(x=>x.ready&&x.reported==={0}&&"
            "x.frame.contentWindow.ibViewer&&x.frame.contentWindow.ibViewer.currentFrame==={0}&&"
            "x.frame.getBoundingClientRect().width>0&&x.frame.getBoundingClientRect().height>0&&"
            "x.frame.getBoundingClientRect().left>=0&&x.frame.getBoundingClientRect().top>=0&&"
            "x.frame.getBoundingClientRect().right<=innerWidth&&"
            "x.frame.getBoundingClientRect().bottom<=innerHeight).length"
        )
        try:
            browser.wait(shown.format("0") + " >= 2", 240)
        except TimeoutError as error:
            log = (served_boundary.app.state / "logs" / "server.log").read_text()[-3000:]
            raise AssertionError(f"{error}\nserver log:\n{log}") from error
        assert browser.eval("ui.v.g.n") == 91 and browser.eval("ui.v.g.mixed") is True
        for f in (60, 61, 90):
            k = nearest(f, fa, fb)
            browser.eval(
                "(() => { const e = document.querySelector("
                "'input[aria-label=\"Pause at a frame\"]');"
                f" e.value = '{f}'; e.dispatchEvent(new Event('input')); }})()"
            )
            browser.wait(
                f"(() => {{ const at = {frame_of}; return at({json.dumps(replay['a'])}) === {f}"
                f" && at({json.dumps(replay['b'])}) === 15; }})()",
                60,
            )
            browser.wait(f"ui.v3.some(x=>x.tl.method==='a'&&x.reported==={f})", 60)
            text = browser.eval("document.body.innerText")
            panes = browser.eval(
                "Object.fromEntries(ui.v3.map((x) => [x.tl.method,"
                " [x.cap.textContent, x.gap.innerText]]))"
            )
            assert set(panes) == {"a", "b"}
            assert f"91 frames at {fa:.2f} fps · frame {f} ({f / fa:.2f} s)" in panes["a"][0]
            assert panes["a"][1].startswith(f"Hand gap now: {fmt(va[f])} cm"), panes["a"]
            if f == 60:
                assert (
                    "16 frames at 15.00 fps · frame 15 (1.00 s) · the viewer shows frame 15"
                    in (panes["b"][0])
                )
                assert panes["b"][1].startswith(f"Hand gap now: {fmt(vb[15])} cm"), panes["b"]
                assert "run ended" not in text.lower()
                assert f"Hand gap now (Viewer 3: its frame 15, 1.00 s): {fmt(vb[15])} cm" in text
            else:
                assert (
                    "16 frames at 15.00 fps · run ended at frame 15 · the viewer shows frame 15"
                    in (panes["b"][0])
                )
                assert panes["b"][1] == "Hand gap now: no data, the run ended at frame 15 (1.00 s)"
                assert (
                    f"Hand gap now (Viewer 3: its frame {k}, {k / fb:.2f} s): no data, past its"
                    " last value at frame 15 (1.00 s)" in text
                ), text
        exceptions = [line for line in browser.console() if line.startswith("exception")]
        assert exceptions == [], exceptions
    finally:
        browser.close()
