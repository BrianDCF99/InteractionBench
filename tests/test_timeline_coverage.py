"""A run's coverage on the shared timeline: past the time of its last recorded sample a run has
no current measurement, however its nearest own frame rounds.

Real (synthetic) trials of one clip are evaluated into the set `boundary`: method a from a 1.5 s
reference at human.fps 60 (91 frames at ~60 fps) and method b from a 1.0 s reference at human.fps
15 (16 frames at ~15 fps, its last sample at 1.0 s). The page's timeline runs at 60 fps and covers
a (91 frames). b covers timeline frames 0 to 60. At timeline frame 61 (1.0167 s) b's nearest own
frame still rounds to its last frame 15, but the time is past its last sample: its panes hold
their last picture and say the run ended, and no hand-gap value, overlay line, flag, "Only play
flagged frames" stop or fall mark of its last frame is shown as the current one. Inside its
coverage every pane still shows its own frame nearest the time; at one rate, at a 2:1 rate ratio
and on pages without rates nothing changes. Nothing is resampled, interpolated or extended.
"""

import json
import math
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("yaml")
pytest.importorskip("matplotlib")
pytest.importorskip("mujoco")

import yaml  # noqa: E402
from evaluation_fixtures import write_trial  # noqa: E402
from test_evaluation_sets import _bundle, _script, _table, fmt  # noqa: E402
from test_results_server import LIVE_STUB, Client, _viewer_build  # noqa: E402

from interactionbench.evaluation import evaluate  # noqa: E402
from interactionbench.evaluation.server import ResultsApp  # noqa: E402
from interactionbench.execution import run_attempt  # noqa: E402

needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
LAST = 60  # the last timeline frame (60 fps) that shows b's last sample (1.0 s)
FRAMES = (0, 40, 58, 59, 60, 61, 62, 75, 90)  # 61: the first 60 fps tick after b's end


def nearest(frame: int, timeline_fps: float, fps: float) -> int:
    """The page's nearest own frame (00_core.js ownFrameAt): JavaScript's Math.round, halves
    rounded up, of the same floating-point product (so 0.49999999999999994 rounds to 0)."""
    x = frame / timeline_fps * fps
    down = math.floor(x)
    return down + 1 if x - down >= 0.5 else down


def boundary_set(base: Path) -> dict[str, Any]:
    """Evaluate the set `boundary` under `base`: {method: its evaluation, "roots": run folders}."""
    results: dict[str, Any] = {"roots": []}
    for method, frames, fps, run_id in (("a", 91, 60, "long"), ("b", 61, 15, "short")):
        paths = write_trial(base / f"trial {method}", frames=frames)
        outcome, done = run_attempt(paths["setup"], run_id)
        assert done["status"] == "completed"
        document = yaml.safe_load(paths["config"].read_text())
        document.update(name="boundary", method=method, options={"plots": False})
        document["human"] = {**document["human"], "fps": fps}
        config = paths["config"].with_name(f"boundary-{method}.yaml")
        config.write_text(yaml.safe_dump(document))
        results[method] = evaluate(outcome, config)
        assert results[method].status == "completed", results[method].reason
        results["roots"].append(paths["runs"])
    return results


@pytest.fixture(scope="module")
def boundary(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    return boundary_set(tmp_path_factory.mktemp("coverage") / "two lengths")


def _rate(result: Any) -> float:
    return float(result.record["results"]["clip"]["fps"])


def _values(result: Any, physics: bool = False) -> list[float]:
    """One evaluation's own per-frame hand gap (its kinematic or its physics run's)."""
    own = json.loads((result.directory / "gap_curves.json").read_text())["candidates"]
    method = result.record["outcome"]["method"]
    if not physics:
        return list(own[method]["values"])
    (key,) = [k for k in own if k.startswith(f"{method}_physics_")]
    return list(own[key]["values"])


def _server(boundary: dict[str, Any], tmp_path: Path, viewer: bool = False) -> Client:
    build = _viewer_build(tmp_path / "viewer build") if viewer else None
    return Client(ResultsApp(boundary["roots"], state=tmp_path / "state", web_viewer=build))


def _live(served: Client, actions: list[Any], tmp_path: Path) -> dict[str, Any]:
    page = _bundle(served, "boundary", tmp_path)
    (tmp_path / "spec.json").write_text(json.dumps({"actions": actions}))
    (tmp_path / "live.js").write_text(LIVE_STUB)
    done = subprocess.run(
        ["node", str(tmp_path / "live.js"), str(page), f"{served.base}/sets/boundary/",
         str(tmp_path / "spec.json")],
        capture_output=True, text=True, timeout=300,
    )  # fmt: skip
    assert done.returncode == 0, done.stderr
    return dict(json.loads(done.stdout))


# ---- the rule itself --------------------------------------------------------------------------

RULE_STUB = r"""
const fs = require('fs'), vm = require('vm');
const sb = { window: { EM_CONFIG: { theme: {}, tabs: {}, metrics: {}, viewer: {} }, EM_DATA: { data: null } }, module: { exports: {} } };
vm.createContext(sb);
vm.runInContext(fs.readFileSync(process.argv[2], 'utf8'), sb);
const C = sb.module.exports, cases = JSON.parse(fs.readFileSync(process.argv[3], 'utf8'));
console.log(JSON.stringify({
  frames: cases.frames.map(([f, tf, fps, n]) => ({ ...C.ownFrame(f, tf, fps, n), sample: C.ownSampleAt ? C.ownSampleAt(f, tf, fps, n) : 'not defined' })),
  timelines: cases.timelines.map((t) => C.sharedTimeline(t)),
}));
"""  # noqa: E501 (embedded JavaScript kept on long lines)


def _rule(frames: list[tuple[Any, ...]], timelines: list[Any]) -> dict[str, Any]:
    from evalkit.resources import PROTOTYPE_DIR

    folder = Path(__import__("tempfile").mkdtemp(prefix="ib-rule-"))
    try:
        (folder / "rule.js").write_text(RULE_STUB)
        (folder / "cases.json").write_text(json.dumps({"frames": frames, "timelines": timelines}))
        done = subprocess.run(
            ["node", str(folder / "rule.js"), str(PROTOTYPE_DIR / "js" / "00_core.js"),
             str(folder / "cases.json")],
            capture_output=True, text=True, timeout=60,
        )  # fmt: skip
    finally:
        shutil.rmtree(folder)
    assert done.returncode == 0, done.stderr
    return dict(json.loads(done.stdout))


@needs_node
def test_a_run_is_past_its_end_once_the_time_is_past_its_last_sample():
    """00_core.js ownFrame / ownSampleAt, with the rates as runs store them: a 16-frame 15 fps run
    on a 60 fps timeline shows its own nearest frame up to timeline frame 60 (1.0 s, its last
    sample) and is past its end from frame 61 (1.0167 s), where its nearest frame still rounds to
    15 (the reported defect: raw 15, k 15, not ended), and far after (frame 90, raw 23). One rate,
    a page without rates, and a 2:1 ratio (30 and 15 fps, where nearest rounding already ended
    the run at its last sample) are unchanged. At rates that do not divide each other (30 and
    25 fps), only times at or before the exact native endpoint have measurements; a native
    frame jump can seek its exact fractional shared position."""
    stored = (59.99999880000002, 14.999999700000005)  # what the evaluations of `boundary` store
    pairs = ((60, 15), stored, (stored[0], 15.0))  # 15.0: the rendered-frame index
    cases: list[tuple[Any, ...]] = []
    for tf, fps in pairs:
        cases += [(f, tf, fps, 16) for f in range(91)]
    cases += [(f, 30, 30, 31) for f in range(40)]  # one rate
    cases += [(f, 29.999999, 29.99999940000001, 31) for f in range(40)]  # one rate, two spellings
    cases += [(f, None, None, 31) for f in range(40)]  # a page without rates
    cases += [(f, 30, 15, 16) for f in range(40)]  # 2:1
    cases += [(f, 30, 25, 25) for f in range(40)]  # 30 and 25 fps
    shown = _rule(cases, [[{"fps": 25, "n": 25}], [{"fps": 30, "n": 31}, {"fps": 25, "n": 25}]])
    got = iter(shown["frames"])
    for tf, fps in pairs:
        owns = [next(got) for _ in range(91)]
        assert [o["ended"] for o in owns] == [f > LAST for f in range(91)], (tf, fps)
        for f, own in enumerate(owns):
            k = nearest(f, tf, fps)
            assert own["raw"] == k and own["k"] == min(k, 15), (f, own)
            assert own["ended"] is (f > LAST), (f, own)
            assert own["sample"] == (None if f > LAST else k), (f, own)
            if f == 61:  # the first 60 fps tick after b's end
                assert (own["raw"], own["k"], own["ended"]) == (15, 15, True)
            if f == 90:
                assert (own["raw"], own["k"], own["ended"]) == (23, 15, True)
    for _ in range(3):  # one rate (also spelled two ways, and without rates): the frame itself
        for f in range(40):
            own = next(got)
            assert (own["raw"], own["k"], own["ended"]) == (f, min(f, 30), f > 30), (f, own)
            assert own["sample"] == (None if f > 30 else f)
    for f in range(40):  # 2:1: exactly what nearest rounding gave before
        own = next(got)
        k = nearest(f, 30, 15)
        assert own["ended"] is (k > 15) and own["k"] == min(k, 15) and own["raw"] == k, (f, own)
    for f in range(40):  # 30 and 25 fps: last sample 0.96 s; tick 29 (0.967 s) has no measurement
        own = next(got)
        k = nearest(f, 30, 25)
        assert own["ended"] is (f > 28), (f, own)
        assert own["sample"] == (None if f > 28 else k) and (f > 28 or k <= 24), (f, own)
    alone, beside = shown["timelines"]
    assert alone == {"fps": 25, "n": 25, "mixed": False}
    assert beside == {"fps": 30, "n": 31, "mixed": True}


# ---- the results page -------------------------------------------------------------------------

SETUP = """(() => {
  const r = vw(), base = r.tiles[0], clip = base.clip, phys = Object.keys(DEMO.physics[clip].b)[0];
  const tile = (method, mode) => ({ ...base, kind: 'robot', editing: false, method, mode });
  r.tiles = [{ ...base, kind: 'human' }, tile('a', 'kinematic'), tile('b', 'kinematic'), ...(%(physics)s ? [tile('b', phys)] : [])];
  r.count = r.tiles.length; r.from = 3; r.replay = 'hand_gap'; r.frame = 0; render();
  globalThis.__seeks = [];
  globalThis.__name = (x) => x.tl.method + ':' + (x.tl.mode === 'kinematic' ? 'kinematic' : 'physics');
  (ui.v3 || []).forEach((x) => { x.ready = true; x.frame.contentWindow = { ibViewer: { seek: (k) => __seeks.push([__name(x), k]) } }; });
  vsync();
  return JSON.stringify({ n: ui.v.g.n, fps: ui.v.g.fps, mixed: !!ui.v.g.mixed });
})()"""  # noqa: E501 (embedded JavaScript kept on long lines)
STATE = """JSON.stringify({ frame: vw().frame, text: ui.v.text.textContent, now: ui.gapNow.textContent, seeks: __seeks.splice(0),
  imgs: (ui.imgs || []).map((x) => ({ run: x.c.run, src: x.img.src, cap: x.cap.textContent, label: x.svg && x.svg.style.display !== 'none' ? x.label.textContent : null })),
  v3: (ui.v3 || []).map((x) => ({ run: __name(x), sent: x.sent, cap: x.cap.textContent, gap: x.gap.textContent })) })"""  # noqa: E501 (embedded JavaScript kept on long lines)
# a first fall at b's physics frame 10 (the synthetic runs do not fall): "AFTER A FALL" is said
# from that frame to the run's last sample, and never past it
FALL = (
    "(() => { const x = ui.v3.find((y) => y.tl.mode !== 'kinematic'); x.fallFrame = 10;"
    " vsync(); return x.gap.textContent; })()"
)


def _frames(physics: bool) -> list[dict[str, Any]]:
    actions: list[dict[str, Any]] = [
        {"hash": "#viewer"},
        {"eval": SETUP % {"physics": "true" if physics else "false"}},
    ]
    if physics:
        actions.append({"eval": FALL})
    for f in FRAMES:
        actions += [{"input": "Pause at a frame", "value": str(f)}, {"eval": STATE}]
    return actions


def _states(snaps: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    states = [json.loads(s["eval"]) for s in snaps if "eval" in s and '"imgs"' in str(s["eval"])]
    return {s["frame"]: s for s in states}


@needs_node
def test_rendered_panes_and_readouts_end_at_the_shorter_runs_last_sample(
    boundary: dict[str, Any], tmp_path: Path
):
    """Rendered-frame panes of a (60 fps, 1.5 s) and b (15 fps, 1.0 s) on the 60 fps timeline:
    up to frame 60 b's pane shows its own nearest frame with its caption, its own hand gap drawn
    on it and in the readout. From frame 61 b's pane holds its frame 15 and says the run ended, no
    hand-gap line is drawn on it, and both readouts say "no data" (where b's values end), while a
    plays on with its own values."""
    a, b = boundary["a"], boundary["b"]
    fa, fb = _rate(a), _rate(b)
    va, vb = _values(a), _values(b)
    assert len(va) == 91 and len(vb) == 16
    served = _server(boundary, tmp_path)
    try:
        run = _live(served, _frames(physics=False), tmp_path)
    finally:
        served.close()
    timeline = json.loads(run["snaps"][1]["eval"])
    assert timeline["n"] == 91 and timeline["fps"] == fa and timeline["mixed"] is True
    states = _states(run["snaps"])
    assert sorted(states) == sorted(FRAMES)
    for f, state in states.items():
        k = nearest(f, fa, fb)
        panes = {p["run"]: p for p in state["imgs"]}
        assert set(panes) == {"human", "a", "b"}
        # a: its own frame and value at every frame of the timeline
        assert panes["a"]["src"].split("?")[0].endswith(f"/a/{f:04d}.jpg")
        assert panes["a"]["label"].startswith(f"{fmt(va[f])} cm")
        assert "run ended" not in panes["a"]["cap"]
        # b: its last picture is held past its end, but nothing of it is current
        assert panes["b"]["src"].split("?")[0].endswith(f"/b/{min(k, 15):04d}.jpg"), (f, panes)
        if f <= LAST:
            assert f"frame {k} ({k / fb:.2f} s)" in panes["b"]["cap"], (f, panes["b"])
            assert "run ended" not in panes["b"]["cap"]
            assert panes["b"]["label"].startswith(f"{fmt(vb[k])} cm"), (f, panes["b"])
            assert (
                f"Hand gap now (Viewer 3: its frame {k}, {k / fb:.2f} s): {fmt(vb[k])} cm"
                in state["text"]
            ), (f, state["text"])
            assert state["now"] == f"{fmt(vb[k])} cm"
        else:
            assert panes["b"]["cap"].endswith("run ended at frame 15"), (f, panes["b"])
            assert panes["b"]["label"] is None, (f, panes["b"])
            assert (
                f"Hand gap now (Viewer 3: its frame {k}, {k / fb:.2f} s): no data, past its last"
                " value at frame 15 (1.00 s)" in state["text"]
            ), (f, state["text"])
            assert state["now"] == "no data"
        assert state["text"].startswith(f"Frame {f} of 91 frames · {f / fa:.2f} s")
    # the reported tick: 1.0167 s rounds to b's frame 15, which is not current any more
    first_after = {p["run"]: p for p in states[61]["imgs"]}["b"]
    assert nearest(61, fa, fb) == 15 and "run ended" in first_after["cap"]


@needs_node
def test_3d_panes_hold_the_last_frame_and_say_no_measurement_or_fall_past_the_end(
    boundary: dict[str, Any], tmp_path: Path
):
    """3D panes (a stand-in viewer build records every seek): b's kinematic and physics replays
    are sent their own nearest frame up to timeline frame 60 and then hold frame 15; their
    captions say the run ended and their readouts say "no data, the run ended at frame 15
    (1.00 s)" from frame 61, never the last frame's value or "AFTER A FALL" (a first fall at b's
    frame 10 is marked from frame 10 to its last sample only); a's replay plays on."""
    a, b = boundary["a"], boundary["b"]
    fa, fb = _rate(a), _rate(b)
    vb, pb = _values(b), _values(b, physics=True)
    assert len(pb) == 16
    served = _server(boundary, tmp_path, viewer=True)
    try:
        run = _live(served, _frames(physics=True), tmp_path)
    finally:
        served.close()
    fall = [s["eval"] for s in run["snaps"] if "eval" in s][1]
    assert "AFTER A FALL" not in fall  # timeline frame 0: b's frame 0, before its fall
    states = _states(run["snaps"])
    assert sorted(states) == sorted(FRAMES)
    for f, state in states.items():
        k = nearest(f, fa, fb)
        panes = {p["run"]: p for p in state["v3"]}
        assert set(panes) == {"a:kinematic", "b:kinematic", "b:physics"}
        assert panes["a:kinematic"]["sent"] == f and "run ended" not in panes["a:kinematic"]["cap"]
        for name, values in (("b:kinematic", vb), ("b:physics", pb)):
            pane = panes[name]
            assert pane["sent"] == min(k, 15), (f, name, pane)
            if f <= LAST:
                assert f"16 frames at {fb:.2f} fps · frame {k} ({k / fb:.2f} s)" in pane["cap"]
                assert pane["gap"].startswith(f"Hand gap now: {fmt(values[k])} cm"), (f, pane)
                if name == "b:physics":
                    assert ("AFTER A FALL" in pane["gap"]) is (k >= 10), (f, pane)
            else:
                assert "run ended at frame 15" in pane["cap"], (f, name, pane)
                assert pane["gap"] == "Hand gap now: no data, the run ended at frame 15 (1.00 s)"
        for name, frame in state["seeks"]:  # every seek sent at this frame: the replay's own
            assert frame == {"a:kinematic": f}.get(name, min(k, 15)), (f, name, frame)


# The flags of viewer 3 (b) and what "Only play flagged frames" plays, from the page's own
# functions on its own timeline; and a flagged last frame placed directly.
FLAGS = """(() => { const g = ui.v.g, fl = flagsOf(vw()), lim = gapLimit(gapSeries(vw().tiles[2]).cv, typeById(vw().tiles[2].type));
  return JSON.stringify({ flags: fl.flags, fps: fl.fps, n: fl.n, cm: lim.cm, line: flagTimeline(g, fl),
    last: flagTimeline(g, { flags: [15], worst: 15, best: 15, fps: fl.fps, n: fl.n }) }); })()"""  # noqa: E501 (embedded JavaScript kept on long lines)


@needs_node
def test_flags_and_only_flagged_play_stop_at_the_runs_last_sample(
    boundary: dict[str, Any], tmp_path: Path
):
    """b's flagged frames (above the flag distance, inside its window [3, 16)) include its last
    frame 15: its tick is at timeline frame 60 (1.0 s), and "Only play flagged frames" plays the
    timeline frames whose nearest b frame is flagged up to frame 60, never 61 (past b's end,
    where its nearest frame still rounds to 15)."""
    a, b = boundary["a"], boundary["b"]
    fa, fb = _rate(a), _rate(b)
    vb = _values(b)
    served = _server(boundary, tmp_path)
    try:
        window = _table(served, "boundary")["run_frames"]["b"]["window"]
        actions = [{"hash": "#viewer"}, {"eval": SETUP % {"physics": "false"}}, {"eval": FLAGS}]
        run = _live(served, actions, tmp_path)
    finally:
        served.close()
    shown = json.loads([s["eval"] for s in run["snaps"] if "eval" in s][1])
    assert window == [3, 16] and shown["n"] == 16 and shown["fps"] == fb
    flagged = [k for k in range(window[0], min(window[1], 16)) if vb[k] > shown["cm"]]
    assert shown["flags"] == flagged and 15 in flagged
    played = [f for f in range(91) if f <= LAST and nearest(f, fa, fb) in set(flagged)]
    assert shown["line"]["play"] == played and 60 in played and 61 not in played
    assert shown["last"]["flags"] == [60] and shown["last"]["worst"] == 60
    assert shown["last"]["play"] == [58, 59, 60]  # 61 rounds to 15 too, but is past b's end


# ---- the static site of the set -----------------------------------------------------------------

SITE_STUB = r"""
const fs = require('fs'), vm = require('vm');
const [html, manifest, frames] = process.argv.slice(2);
const script = fs.readFileSync(html, 'utf8').split('<script>')[1].split('</script>')[0];
const els = {};
const el = (id) => els[id] || (els[id] = { id, innerHTML: '', textContent: '', hidden: false, style: {}, clientWidth: 0, clientHeight: 0, value: '',
  classList: { add() {}, remove() {}, contains: () => false }, setAttribute() {}, addEventListener() {}, setPointerCapture() {}, appendChild() {}, showModal() {}, close() {},
  querySelector: () => null, querySelectorAll: () => [], getBoundingClientRect: () => ({ left: 0, width: 1 }) });
const document = { getElementById: el, querySelectorAll: () => [], createElement: () => el('x' + Math.random()), addEventListener() {} };
const sb = { document, window: { addEventListener() {} }, console, fetch: () => Promise.resolve({ ok: true, json: async () => JSON.parse(fs.readFileSync(manifest, 'utf8')) }) };
vm.createContext(sb);
vm.runInContext(script + '\n;globalThis.__site = { st, frameRows, renderInspector, clipObj, drawZoom };', sb);
setTimeout(() => {
  const S = sb.__site, out = {};
  for (const f of JSON.parse(frames)) {
    S.st.frame = f; S.renderInspector();
    const zoom = {};
    for (const x of S.frameRows(f)) { S.st.zrun = x.r.id; S.drawZoom(); zoom[x.r.id] = els.mside.innerHTML; }
    out[f] = { rows: S.frameRows(f).map((x) => ({ id: x.r.id, k: x.k, gap: x.gap, ok: x.ok })), zoom };
  }
  console.log(JSON.stringify({ out, frames: S.clipObj().frames, fps: S.clipObj().fps }));
}, 50);
"""  # noqa: E501 (embedded JavaScript kept on long lines)


@needs_node
def test_the_static_site_reads_no_value_past_a_runs_last_sample(
    boundary: dict[str, Any], tmp_path: Path
):
    """The set's static site (index.html with its manifest) on the 60 fps clip: b's row and zoom
    read its own nearest frame up to clip frame 60 and nothing from frame 61, where its nearest
    frame still rounds to its last one; a reads its own frame throughout."""
    served = _server(boundary, tmp_path)
    try:
        html = served.get("/sets/boundary/site/index.html")
        manifest = served.get("/sets/boundary/site/manifest.json")
    finally:
        served.close()
    assert html[0] == 200 and manifest[0] == 200
    (tmp_path / "index.html").write_bytes(html[2])
    (tmp_path / "manifest.json").write_bytes(manifest[2])
    (tmp_path / "site.js").write_text(SITE_STUB)
    done = subprocess.run(
        ["node", str(tmp_path / "site.js"), str(tmp_path / "index.html"),
         str(tmp_path / "manifest.json"), json.dumps(FRAMES)],
        capture_output=True, text=True, timeout=60,
    )  # fmt: skip
    assert done.returncode == 0, done.stderr
    shown = json.loads(done.stdout)
    clip = next(iter(json.loads(manifest[2])["clips"].values()))
    runs = {r["id"]: r for r in clip["runs"] if r.get("frames")}
    assert shown["frames"] == 91 and shown["fps"] == pytest.approx(60, rel=1e-6)
    slow = [i for i, r in runs.items() if r["fps"] < 20]
    assert slow and all(len(runs[i]["frames"]["gap_cm"]) == 16 for i in slow)
    for f, state in shown["out"].items():
        f = int(f)
        for row in state["rows"]:
            run = runs[row["id"]]
            gaps = run["frames"]["gap_cm"]
            k = nearest(f, clip["fps"], run["fps"])
            assert row["k"] == k, (f, row)
            covered = k < len(gaps) and (run["fps"] > 20 or f <= LAST)
            assert row["ok"] is covered, (f, row)
            assert row["gap"] == (gaps[k] if covered else None), (f, row)
            assert ("This run has no frame" in state["zoom"][row["id"]]) is (not covered)
    for i in slow:  # the first tick after b's end: its nearest frame is its last, but no value
        assert next(r for r in shown["out"]["61"]["rows"] if r["id"] == i)["k"] == 15


def test_the_page_data_keeps_each_runs_own_length_and_rate(boundary: dict[str, Any], tmp_path):
    """The page is given b's own 16 frames at 15 fps (no tail is invented to fill the 1.5 s
    timeline) beside a's 91 frames at 60 fps."""
    served = _server(boundary, tmp_path)
    try:
        table = _table(served, "boundary")
        demo = _script(served, "boundary", "demo.js", "window.EM_DEMO = ")
    finally:
        served.close()
    a, b = boundary["a"], boundary["b"]
    own = table["run_frames"]
    assert (own["a"]["n_frames"], own["a"]["fps"]) == (91, _rate(a))
    assert (own["b"]["n_frames"], own["b"]["fps"]) == (16, _rate(b))
    candidates = table["curves"]["candidates"]
    assert candidates["b"]["values"] == _values(b) and len(candidates["b"]["values"]) == 16
    frames = next(iter(demo["frames"].values()))
    assert frames["b"]["n_frames"] == 16 and frames["a"]["n_frames"] == 91


@needs_node
def test_nondividing_rates_have_strict_coverage_and_exact_native_seeks():
    shown = _rule([(28.8, 30, 25, 25), (29, 30, 25, 25), (28.799999999999997, 30, 25, 25)], [])
    exact, later, rounding = shown["frames"]
    assert exact["sample"] == 24 and not exact["ended"]
    assert later["sample"] is None and later["ended"]
    assert rounding["sample"] == 24 and not rounding["ended"]
    from evalkit.resources import PROTOTYPE_DIR

    code = (
        RULE_STUB[: RULE_STUB.index("console.log")]
        + "console.log(JSON.stringify(C.timelineFrame(24, 25, 30, 31)));"
    )
    folder = Path(__import__("tempfile").mkdtemp(prefix="ib-exact-seek-"))
    try:
        (folder / "seek.js").write_text(code)
        (folder / "cases.json").write_text("{}")
        done = subprocess.run(
            [
                "node",
                str(folder / "seek.js"),
                str(PROTOTYPE_DIR / "js" / "00_core.js"),
                str(folder / "cases.json"),
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert done.returncode == 0, done.stderr
        assert json.loads(done.stdout) == pytest.approx(28.8, abs=1e-12)
    finally:
        shutil.rmtree(folder)
