"""Evaluations of one clip made at different frame rates, shown on one page.

Real (synthetic) trials of one clip and reference are evaluated into the set `rates`: method a
with human.fps 30 (31 frames at ~30 fps), method b with human.fps 15 (16 frames at ~15 fps), and
a shorter trial with method b at 15 fps, whose physics run ends early. The first two are also
evaluated into `same`, both at 30 fps. Every evaluation keeps its own rate, frame count and stored
arrays (nothing is resampled, interpolated or extended), and the page places every run on one
timeline by time: at 0.5 s the 30 fps run shows its frame 15 and a 15 fps run its own recorded
frame nearest 0.5 s, never its frame 15 (1.0 s). Images, 3D seeks, captions, readouts, flags,
jumps, the chart, the flagged-frames export, Apply and the static site follow the same routing; a
run at one rate keeps the plain frame timeline. A curves file that matches its record but is
malformed leaves its result out with a safe reason, and the page keeps the valid neighbour.
"""

import base64
import csv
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
from test_evaluation_sets import _bundle, _handshake, _script, _table, fmt  # noqa: E402
from test_results_server import LIVE_STUB, Client, _viewer_build  # noqa: E402

from interactionbench.evaluation import evaluate  # noqa: E402
from interactionbench.evaluation.server import ResultsApp  # noqa: E402
from interactionbench.execution import run_attempt  # noqa: E402

needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
FRAMES = (0, 15, 16, 20, 30)  # timeline frames checked: 0.5 s is frame 15 at 30 fps


@pytest.fixture(scope="module")
def rates(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    base = tmp_path_factory.mktemp("rates") / "two rates"
    paths = write_trial(base / "trial")
    setup = json.loads(paths["setup"].read_text())
    first, done = run_attempt(paths["setup"], "first")
    assert done["status"] == "completed"
    second, done = run_attempt(paths["setup"], "second")
    assert done["status"] == "completed"
    cut = paths["setup"].with_name("setup-short.json")
    cut.write_text(json.dumps({**setup, "simulation": {**setup["simulation"], "ticks": 120}}))
    short, _ = run_attempt(cut, "short")
    folder = paths["config"].parent

    def run(outcome: Path, name: str, method: str, fps: int) -> Any:
        document = yaml.safe_load(paths["config"].read_text())
        document.update(name=name, method=method, options={"plots": False})  # frames rendered
        document["human"] = {**document["human"], "fps": fps}
        config = folder / f"{name}-{method}-{outcome.name}.yaml"
        config.write_text(yaml.safe_dump(document))
        result = evaluate(outcome, config)
        assert result.status == "completed", result.reason
        return result

    results = {
        "rates": {
            "a": run(first, "rates", "a", 30),
            "b": run(second, "rates", "b", 15),
            "short": run(short, "rates", "b", 15),  # the newest b: its kinematic column
        },
        "same": {"a": run(first, "same", "a", 30), "b": run(second, "same", "b", 30)},
    }
    return {**paths, "first": first, "second": second, "short": short, "results": results}


def _server(rates: dict[str, Any], tmp_path: Path, viewer: bool = False) -> Client:
    build = _viewer_build(tmp_path / "viewer build") if viewer else None
    return Client(ResultsApp([rates["runs"]], state=tmp_path / "state", web_viewer=build))


def _own(result: Any) -> dict[str, Any]:
    return dict(json.loads((result.directory / "gap_curves.json").read_text()))


def _rate(result: Any) -> float:
    return float(result.record["results"]["clip"]["fps"])


def _physics_values(result: Any) -> list[float]:
    """The per-frame physics hand gap of one evaluation's own run, as its own file stores it."""
    method = result.record["outcome"]["method"]
    (key,) = [k for k in _own(result)["candidates"] if k.startswith(f"{method}_physics_")]
    return list(_own(result)["candidates"][key]["values"])


def nearest(frame: int, timeline_fps: float, fps: float) -> int:
    """The page's explicit mapping (00_core.js ownFrameAt): the run's own recorded frame nearest
    the time of the timeline's frame, round(frame / timeline_fps * fps), halves rounded up."""
    return math.floor(frame / timeline_fps * fps + 0.5)


def _live(served: Client, name: str, actions: list[Any], tmp_path: Path) -> dict[str, Any]:
    """The set page under node, talking to the results server, driven through `actions`
    (test_results_server.LIVE_STUB)."""
    page = _bundle(served, name, tmp_path)
    (tmp_path / "spec.json").write_text(json.dumps({"actions": actions}))
    (tmp_path / "live.js").write_text(LIVE_STUB)
    done = subprocess.run(
        ["node", str(tmp_path / "live.js"), str(page), f"{served.base}/sets/{name}/",
         str(tmp_path / "spec.json")],
        capture_output=True, text=True, timeout=300,
    )  # fmt: skip
    assert done.returncode == 0, done.stderr
    return dict(json.loads(done.stdout))


# The viewers of a test: the human, a's and b's kinematic references and (with 3D panes) b's
# short physics run; `from` picks the viewer whose flags drive the timeline. Ready 3D panes get a
# viewer that records every seek (the page sends one per new frame).
SETUP = """(() => {
  const r = vw(), base = r.tiles[0], clip = base.clip;
  const short = Object.keys(DEMO.physics[clip].b).find((m) => DEMO.viewer.mode_names[m].endsWith('run short'));
  const tile = (method, mode) => ({ ...base, kind: 'robot', editing: false, method, mode });
  r.tiles = [{ ...base, kind: 'human' }, tile('a', 'kinematic'), tile('b', 'kinematic'), ...(%(physics)s ? [tile('b', short)] : [])];
  r.count = r.tiles.length; r.from = %(from)d; r.frame = 0; render();
  globalThis.__seeks = globalThis.__seeks || [];
  globalThis.__fake = () => (ui.v3 || []).forEach((x) => { x.ready = true; x.frame.contentWindow = { ibViewer: { seek: (k) => __seeks.push([x.tl.method + ':' + (x.tl.mode === 'kinematic' ? 'kinematic' : 'short'), k]) } }; });
  __fake(); vsync();
  return JSON.stringify({ n: ui.v.g.n, fps: ui.v.g.fps, mixed: !!ui.v.g.mixed, short, note: windowNote(ui.v.g) });
})()"""  # noqa: E501 (embedded JavaScript kept on long lines)
STATE = """JSON.stringify({ frame: vw().frame, text: ui.v.text.textContent, seeks: __seeks.splice(0),
  imgs: (ui.imgs || []).map((x) => ({ run: x.c.run, src: x.img.src, cap: x.cap.textContent, label: x.svg && x.svg.style.display !== 'none' ? x.label.textContent : null })),
  v3: (ui.v3 || []).map((x) => ({ run: x.tl.method + ':' + (x.tl.mode === 'kinematic' ? 'kinematic' : 'short'), sent: x.sent, cap: x.cap.textContent, gap: x.gap.textContent })) })"""  # noqa: E501 (embedded JavaScript kept on long lines)
LIMIT = "JSON.stringify(gapLimit(gapSeries(vw().tiles[2]).cv, typeById(vw().tiles[2].type)))"
TICKS = (
    "JSON.stringify(document.getElementById('root').all((e) => e.className === 'flag')"
    ".map((e) => [e.getAttribute('title'), e.getAttribute('style')]))"
)
PLAYED = "JSON.stringify(flagTimeline(ui.v.g, flagsOf(vw())).play)"
CHART = (
    "JSON.stringify({ CH, lines: document.getElementById('root').all((e) => e.tagName === "
    "'polyline').map((e) => e.getAttribute('points').split(' ').map((p) => p.split(',')"
    ".map(Number))) })"
)


def _frames(physics: bool, frm: int = 3) -> list[dict[str, Any]]:
    actions: list[dict[str, Any]] = [
        {"hash": "#viewer"},
        {"eval": SETUP % {"physics": "true" if physics else "false", "from": frm}},
    ]
    for f in FRAMES:
        actions += [{"input": "Pause at a frame", "value": str(f)}, {"eval": STATE}]
    return actions


def _states(snaps: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    states = [json.loads(s["eval"]) for s in snaps if "eval" in s and '"imgs"' in str(s["eval"])]
    return {s["frame"]: s for s in states}


# ---- what the page is given -------------------------------------------------------------------


def test_each_evaluation_keeps_its_own_rate_frame_count_and_values(
    rates: dict[str, Any], tmp_path: Path
):
    """The page data keeps every evaluation's own rate and frame count beside its own stored
    arrays: the 15 fps curves are neither resampled to 30 fps nor extended to 31 frames, and the
    short physics run keeps only the frames it observed."""
    a, b, short = (rates["results"]["rates"][k] for k in ("a", "b", "short"))
    fa, fb = _rate(a), _rate(b)
    assert fa == pytest.approx(30, rel=1e-6) and fb == pytest.approx(15, rel=1e-6)
    assert _rate(short) == fb and fa != fb
    served = _server(rates, tmp_path, viewer=True)
    try:
        table = _table(served, "rates")
        demo = _script(served, "rates", "demo.js", "window.EM_DEMO = ")
    finally:
        served.close()
    clip = table["clip_id"]
    assert table["run_frames"]["a"]["fps"] == fa and table["run_frames"]["a"]["n_frames"] == 31
    assert table["run_frames"]["b"]["fps"] == fb and table["run_frames"]["b"]["n_frames"] == 16
    candidates = table["curves"]["candidates"]
    assert candidates["a"]["values"] == _own(a)["candidates"]["a"]["values"]
    assert candidates["b"]["values"] == _own(short)["candidates"]["b"]["values"]
    assert candidates["b"]["values"] == _own(b)["candidates"]["b"]["values"]
    assert (candidates["a"]["fps"], candidates["a"]["n_frames"]) == (fa, 31)
    assert (candidates["b"]["fps"], candidates["b"]["n_frames"]) == (fb, 16)
    assert len(candidates["a"]["values"]) == 31 and len(candidates["b"]["values"]) == 16
    physics = {k: c for k, c in candidates.items() if "_physics_" in k}
    assert len(physics) == 3
    for result in (a, b, short):
        values = _physics_values(result)
        (match,) = [c for c in physics.values() if c["values"] == values]
        assert match["fps"] == _rate(result)
    cut = _physics_values(short)
    assert len(cut) < 16
    (kept,) = [c for c in physics.values() if c["values"] == cut]
    assert kept["frames_observed"] == len(cut)  # no tail is invented
    # every 3D replay and every rendered frame set keeps its own rate and frame count
    timing, replays = demo["viewer3d"]["timing"], demo["viewer3d"]["replays"][clip]
    assert timing[replays["a"]["kinematic"]] == {"n_frames": 31, "fps": fa}
    assert timing[replays["b"]["kinematic"]] == {"n_frames": 16, "fps": fb}
    ended = short.record["results"]["viewer"]["physics"]["frames"]
    assert ended < 16
    assert {(v["n_frames"], v["fps"]) for k, v in timing.items() if k.startswith("p")} == {
        (31, fa),
        (16, fb),
        (ended, fb),
    }
    assert demo["frames"][clip]["a"]["n_frames"] == 31
    assert demo["frames"][clip]["b"]["n_frames"] == 16
    assert demo["frames"][clip]["a"]["fps"] == pytest.approx(fa, abs=1e-6)
    assert demo["frames"][clip]["b"]["fps"] == pytest.approx(fb, abs=1e-6)


# ---- one timeline, every run at its own time --------------------------------------------------


@needs_node
def test_rendered_frames_show_each_runs_own_frame_at_the_shared_time(
    rates: dict[str, Any], tmp_path: Path
):
    """Rendered-frame panes of the 30 fps and 15 fps runs on one timeline: at every time each
    pane loads its own frame nearest that time (at 0.5 s frame 15 and frame 7 or 8, at 0.67 s 20
    and 10, at 1.0 s 30 and 15), its caption names that frame and its time, the hand gap drawn on
    it is its own stored value there, and the 15 fps run never reads as ended before its time."""
    a, b = rates["results"]["rates"]["a"], rates["results"]["rates"]["b"]
    fa, fb = _rate(a), _rate(b)
    va, vb = _own(a)["candidates"]["a"]["values"], _own(b)["candidates"]["b"]["values"]
    served = _server(rates, tmp_path)
    try:
        demo = _script(served, "rates", "demo.js", "window.EM_DEMO = ")
        run = _live(served, "rates", _frames(physics=False), tmp_path)
    finally:
        served.close()
    snaps = run["snaps"]
    g = json.loads(snaps[1]["eval"])
    assert g["n"] == 31 and g["fps"] == fa and g["mixed"] is True
    assert "different frame rates" in g["note"] and "at 15 fps" in g["note"]
    human_fps = demo["frames"][next(iter(demo["frames"]))]["human"]["fps"]
    states = _states(snaps)
    assert sorted(states) == sorted(FRAMES)
    assert nearest(15, fa, fb) in (7, 8) and nearest(16, fa, fb) == 8
    assert (nearest(20, fa, fb), nearest(30, fa, fb)) == (10, 15)
    for f, state in states.items():
        k = nearest(f, fa, fb)
        panes = {p["run"]: p for p in state["imgs"]}
        assert set(panes) == {"human", "a", "b"}
        assert panes["a"]["src"].split("?")[0].endswith(f"/a/{f:04d}.jpg"), panes["a"]
        assert panes["b"]["src"].split("?")[0].endswith(f"/b/{k:04d}.jpg"), panes["b"]
        own_human = nearest(f, fa, human_fps)
        assert panes["human"]["src"].split("?")[0].endswith(f"/human/{own_human:04d}.jpg")
        assert (
            f"31 frames at {demo['frames'][next(iter(demo['frames']))]['a']['fps']} fps"
            in (panes["a"]["cap"])
        )
        assert f"frame {f} ({f / fa:.2f} s)" in panes["a"]["cap"]
        assert f"frame {k} ({k / fb:.2f} s)" in panes["b"]["cap"], panes["b"]["cap"]
        assert "run ended" not in panes["a"]["cap"] + panes["b"]["cap"]
        # the hand gap drawn on each picture: its own stored value at its own frame
        assert panes["a"]["label"].startswith(f"{fmt(va[f])} cm"), (f, panes["a"])
        assert panes["b"]["label"].startswith(f"{fmt(vb[k])} cm"), (f, panes["b"])
        # the readout of viewer 3 (b): its own frame and time, its own stored value
        assert state["text"].startswith(f"Frame {f} of 31 frames · {f / fa:.2f} s")
        assert (
            f"Hand gap now (Viewer 3: its frame {k}, {k / fb:.2f} s): {fmt(vb[k])} cm"
            in (state["text"])
        ), state["text"]


@needs_node
def test_3d_panes_seek_each_replay_to_its_own_frame_and_end_by_time(
    rates: dict[str, Any], tmp_path: Path
):
    """3D panes (a stand-in viewer build records the seeks): the 30 fps replay is sent the
    timeline's frame and each 15 fps replay its own frame nearest that time. The short physics run
    ends when the timeline passes its last recorded frame in time (not at its frame count on the
    30 fps grid); readouts past its observed frames say "no data", never a neighbour's value."""
    a, b, short = (rates["results"]["rates"][k] for k in ("a", "b", "short"))
    fa, fb = _rate(a), _rate(b)
    vb = _own(b)["candidates"]["b"]["values"]
    cut = _physics_values(short)
    ended = short.record["results"]["viewer"]["physics"]["frames"]
    served = _server(rates, tmp_path, viewer=True)
    actions = _frames(physics=True)
    actions += [
        {"change": "Jump using the flags of", "target": {"value": "4"}},
        {"eval": "(() => { __fake(); vsync(); return 1; })()"},
    ]
    for f in (12, 30):
        actions += [{"input": "Pause at a frame", "value": str(f)}, {"eval": STATE}]
    try:
        run = _live(served, "rates", actions, tmp_path)
    finally:
        served.close()
    snaps = run["snaps"]
    states = [json.loads(s["eval"]) for s in snaps if "eval" in s and '"imgs"' in str(s["eval"])]
    assert len(states) == len(FRAMES) + 2
    for state in states[: len(FRAMES)]:
        f, k = state["frame"], nearest(state["frame"], fa, fb)
        panes = {p["run"]: p for p in state["v3"]}
        assert set(panes) == {"a:kinematic", "b:kinematic", "b:short"}
        assert panes["a:kinematic"]["sent"] == f and panes["b:kinematic"]["sent"] == k
        assert panes["b:short"]["sent"] == min(k, ended - 1)
        assert (
            f"16 frames at {fb:.2f} fps · frame {k} ({k / fb:.2f} s)" in panes["b:kinematic"]["cap"]
        )
        assert "run ended" not in panes["b:kinematic"]["cap"]
        assert panes["b:kinematic"]["gap"].startswith(f"Hand gap now: {fmt(vb[k])} cm")
        if k > ended - 1:
            assert f"run ended at frame {ended - 1}" in panes["b:short"]["cap"]
        else:
            assert f"frame {k} ({k / fb:.2f} s)" in panes["b:short"]["cap"]
            assert "run ended" not in panes["b:short"]["cap"]
            if k < len(cut):
                assert panes["b:short"]["gap"].startswith(f"Hand gap now: {fmt(cut[k])} cm")
            else:  # a replayed frame without an observed gap: said, never a neighbour's value
                assert panes["b:short"]["gap"] == f"Hand gap now: no data at frame {k}"
        # every seek the page sent at this frame: the replay's own frame
        for name, frame in state["seeks"]:
            want = {"a:kinematic": f, "b:kinematic": k, "b:short": min(k, ended - 1)}[name]
            assert frame == want, (state["frame"], name, frame)
    # the fixed-frame grid would end the short run at timeline frame `ended`; by time it plays on
    assert nearest(16, fa, fb) <= ended - 1 < 16
    # the readout of the short physics run (viewer 4): its own frame; past its observed frames
    # (and past its end) "no data"
    early, late = states[-2], states[-1]
    k12 = nearest(12, fa, fb)
    assert (
        f"Hand gap now (Viewer 4: its frame {k12}, {k12 / fb:.2f} s): {fmt(cut[k12])} cm"
        in (early["text"])
    )
    assert "Hand gap now (Viewer 4: its frame 15, 1.00 s): no data" in late["text"]
    assert len(cut) <= 15


@needs_node
def test_flags_jumps_chart_and_export_use_each_runs_own_frames_and_time(
    rates: dict[str, Any], tmp_path: Path
):
    """With the 15 fps run picked for the flags: its flagged frames are ticked at their times,
    "Jump to worst frame" goes to its worst frame's time, every curve of the chart is drawn at its
    own rate (the 16-frame curves end where the 31-frame ones do, at 1.0 s), and the
    flagged-frames export lists its own frames with its own times and stored values."""
    a, b = rates["results"]["rates"]["a"], rates["results"]["rates"]["b"]
    fa, fb = _rate(a), _rate(b)
    vb = _own(b)["candidates"]["b"]["values"]
    served = _server(rates, tmp_path)
    try:
        window = _table(served, "rates")["run_frames"]["b"]["window"]
        actions = _frames(physics=False)[:2] + [
            {"eval": LIMIT},
            {"eval": TICKS},
            {"eval": PLAYED},
            {"eval": CHART},
            {"button": "Jump to worst frame", "enabled": True},
            {"eval": "vw().frame"},
            {"hash": "#results"},
            {"button": "Export"},
            {"change": "Metrics summary (CSV)", "target": {"checked": False}},
            {"change": "Flagged frames (CSV)", "target": {"checked": True}},
            {"button": "Download", "enabled": True},
        ]
        run = _live(served, "rates", actions, tmp_path)
    finally:
        served.close()
    evals = [s["eval"] for s in run["snaps"] if "eval" in s]
    limit, ticks, played = json.loads(evals[1]), json.loads(evals[2]), json.loads(evals[3])
    chart, jumped = evals[4], evals[5]
    frames = range(window[0], min(window[1], len(vb)))
    flagged = [k for k in frames if vb[k] > limit["cm"]]
    worst = max(frames, key=lambda k: (vb[k], -k))
    assert flagged and worst in frames

    def at(k: int) -> int:  # a frame of b on the 31-frame timeline at its time
        return min(30, nearest(k, fb, fa))

    def percent(f: int) -> str:  # the page's number text (JavaScript: 50, not 50.0)
        value = 100 * f / 30
        return f"{int(value)}%" if value == int(value) else f"{value!r}%"

    assert [t for t, _ in ticks] == [f"flagged frame {k} ({k / fb:.2f} s)" for k in flagged]
    assert [s for _, s in ticks] == [f"left:{percent(at(k))}" for k in flagged]
    assert jumped == at(worst)
    # "Only play flagged frames": every timeline frame whose nearest frame of b is flagged
    assert played == [f for f in range(31) if nearest(f, fa, fb) in set(flagged)]
    # the chart: every series on one time axis, each at its own rate (31 values: 30 fps; 16:
    # 15 fps): the human, its scaled series and the two shown runs, the 16-value curves ending
    # where the 31-value ones do, at 1.0 s (on a frame axis they would end halfway)
    drawn = json.loads(chart)
    ch = drawn["CH"]
    right, left, total = ch["W"] - ch["R"], ch["L"], max(30 / fa, 15 / fb)
    ends = [(len(points), points[-1][0]) for points in drawn["lines"]]
    assert {n for n, _ in ends} == {31, 16} and len(ends) == 4
    for n, x in ends:
        own = fa if n == 31 else fb
        assert x == pytest.approx(left + (right - left) * ((n - 1) / own) / total, abs=0.15), n
    assert all(x == pytest.approx(right, abs=0.15) for n, x in ends if n in (16, 31))
    # the export: b's own frames, times and values
    (download,) = run["downloads"]
    text = base64.b64decode(download["data"]).decode()
    rows = list(csv.DictReader(line for line in text.splitlines() if not line.startswith("#")))
    mine = [r for r in rows if r["viewer"] == "Viewer 3"]
    assert [int(r["frame"]) for r in mine] == flagged
    assert [r["time_s"] for r in mine] == [f"{k / fb:.3f}" for k in flagged]
    assert [float(r["value"]) for r in mine] == [vb[k] for k in flagged]
    theirs = [r for r in rows if r["viewer"] == "Viewer 2"]  # a: its own 30 fps frames
    assert all(r["time_s"] == f"{int(r['frame']) / fa:.3f}" for r in theirs) and theirs


@needs_node
def test_apply_keeps_each_evaluations_rate_and_the_viewer_follows_it(
    rates: dict[str, Any], tmp_path: Path
):
    """Apply computes every evaluation of the clip again at its own rate: the applied report,
    curves and physics runs keep 30 and 15 fps, and the Viewer reads the applied numbers at each
    run's own frame and time."""
    a, b = rates["results"]["rates"]["a"], rates["results"]["rates"]["b"]
    fa, fb = _rate(a), _rate(b)
    served = _server(rates, tmp_path)
    try:
        clip = _table(served, "rates")["clip_id"]
        edited = _handshake()
        edited["trigger"] = {**edited["trigger"], "tau_m": 0.28, "k_frames": 3}
        status, applied = served.post("/sets/rates/api/apply", {"clip": clip, "scenario": edited})
        assert status == 200, applied
        table = next(t for t in applied["data"]["tables"] if t["clip_id"] == clip)
        assert (table["run_frames"]["a"]["fps"], table["run_frames"]["a"]["n_frames"]) == (fa, 31)
        assert (table["run_frames"]["b"]["fps"], table["run_frames"]["b"]["n_frames"]) == (fb, 16)
        curves = table["curves"]["candidates"]
        assert (curves["a"]["fps"], len(curves["a"]["values"])) == (fa, 31)
        assert (curves["b"]["fps"], len(curves["b"]["values"])) == (fb, 16)
        assert sorted(c["fps"] for k, c in curves.items() if "_physics_" in k) == [fb, fb, fa]
        body = json.dumps(applied)
        install = (
            f"(() => {{ st.applied = appliedState({body}, shown()[0], {{ kind: 'rules', "
            "applied: [], notApplied: [] }); return !!st.applied.table.curves; })()"
        )
        actions = [{"hash": "#viewer"}, {"eval": install}, *_frames(physics=False)[1:]]
        run = _live(served, "rates", actions, tmp_path)
    finally:
        served.close()
    snaps = run["snaps"]
    assert [s["eval"] for s in snaps if "eval" in s][0] is True
    vb = curves["b"]["values"]
    window = table["run_frames"]["b"]["window"]
    worst = max(range(window[0], min(window[1], 16)), key=lambda k: (vb[k], -k))
    for f, state in _states(snaps).items():
        k = nearest(f, fa, fb)
        panes = {p["run"]: p for p in state["imgs"]}
        assert panes["b"]["src"].split("?")[0].endswith(f"/b/{k:04d}.jpg")
        assert (
            f"Hand gap now (Viewer 3: its frame {k}, {k / fb:.2f} s): {fmt(vb[k])} cm"
            in (state["text"])
        )
        assert f"Worst: {fmt(vb[worst])} cm at frame {worst} ({worst / fb:.2f} s)" in state["text"]


# ---- one rate: the frame timeline as it always was --------------------------------------------


SAME = """JSON.stringify({ g: { n: ui.v.g.n, fps: ui.v.g.fps, mixed: !!ui.v.g.mixed }, note: windowNote(ui.v.g),
  shown: [0, 16, 30].map((f) => { vw().frame = f; vsync(); return { text: ui.v.text.textContent, imgs: ui.imgs.map((x) => [x.c.run, x.img.src, x.cap.textContent, x.svg && x.svg.style.display !== 'none' ? x.label.textContent : null]) }; }) })"""  # noqa: E501 (embedded JavaScript kept on long lines)
LEGACY = """(() => {
  // a page built before evaluations kept their own rate: no rate or series on the candidates, no replay timing
  DATA.tables.forEach((t) => { if (t.curves) Object.values(t.curves.candidates).forEach((c) => { delete c.fps; delete c.human_scaled; }); });
  if (DEMO.viewer3d) delete DEMO.viewer3d.timing;
  render(); return 1;
})()"""  # noqa: E501 (embedded JavaScript kept on long lines)


@needs_node
def test_one_rate_keeps_the_plain_frame_timeline_and_legacy_page_data(
    rates: dict[str, Any], tmp_path: Path
):
    """Both runs at 30 fps (the report keeps 29.99999940000001, the rendered-frame index
    29.999999: one rate): every pane shows the timeline's frame, captions and readouts have no
    per-run times, and the window note says nothing about rates. Page data without per-candidate
    rates or replay timing (a page built before) reads exactly the same."""
    a, b = rates["results"]["same"]["a"], rates["results"]["same"]["b"]
    assert _rate(a) == _rate(b)
    va, vb = _own(a)["candidates"]["a"]["values"], _own(b)["candidates"]["b"]["values"]
    served = _server(rates, tmp_path)
    try:
        demo = _script(served, "same", "demo.js", "window.EM_DEMO = ")
        clip = next(iter(demo["frames"]))
        assert demo["frames"][clip]["a"]["fps"] != _rate(a)  # written with 6 decimals
        actions = [
            {"hash": "#viewer"},
            {"eval": SETUP % {"physics": "false", "from": 3}},
            {"eval": SAME},
            {"eval": LEGACY},
            {"eval": SETUP % {"physics": "false", "from": 3}},
            {"eval": SAME},
        ]
        run = _live(served, "same", actions, tmp_path)
    finally:
        served.close()
    evals = [s["eval"] for s in run["snaps"] if "eval" in s]
    now, legacy = json.loads(evals[1]), json.loads(evals[4])
    assert now == legacy
    assert now["g"] == {"n": 31, "fps": _rate(a), "mixed": False}
    assert "frame rates" not in now["note"]
    for f, shown in zip((0, 16, 30), now["shown"], strict=True):
        assert shown["text"].startswith(f"Frame {f} of 31 frames · {f / _rate(a):.2f} s")
        assert f" · Hand gap now: {fmt(vb[f])} cm · Worst: " in shown["text"]
        assert "its frame" not in shown["text"] and " s)" not in shown["text"]
        for run_name, src, cap, label in shown["imgs"]:
            assert src.split("?")[0].endswith(f"/{run_name}/{f:04d}.jpg")
            assert cap.endswith(f"frame {f}"), cap  # no per-run time with one rate
            values = {"a": va, "b": vb}.get(run_name)
            if values is not None:
                assert label.startswith(f"{fmt(values[f])} cm")


# ---- the static site of the set ----------------------------------------------------------------


SITE_STUB = r"""
const fs = require('fs'), vm = require('vm');
const [html, manifest] = process.argv.slice(2);
const script = fs.readFileSync(html, 'utf8').split('<script>')[1].split('</script>')[0];
const els = {};
const el = (id) => els[id] || (els[id] = { id, innerHTML: '', textContent: '', hidden: false, style: {}, clientWidth: 0, clientHeight: 0, value: '',
  classList: { add() {}, remove() {}, contains: () => false }, setAttribute() {}, addEventListener() {}, setPointerCapture() {}, appendChild() {}, showModal() {}, close() {},
  querySelector: () => null, querySelectorAll: () => [], getBoundingClientRect: () => ({ left: 0, width: 1 }) });
const document = { getElementById: el, querySelectorAll: () => [], createElement: () => el('x' + Math.random()), addEventListener() {} };
const sb = { document, window: { addEventListener() {} }, console, fetch: () => Promise.resolve({ ok: true, json: async () => JSON.parse(fs.readFileSync(manifest, 'utf8')) }) };
vm.createContext(sb);
vm.runInContext(script + '\n;globalThis.__site = { st, frameRows, renderInspector, renderTimeline, clipObj, drawZoom };', sb);
setTimeout(() => {
  const S = sb.__site, out = {};
  for (const f of [0, 16, 20, 30]) {
    S.st.frame = f; S.renderInspector();
    const zoom = {};
    for (const x of S.frameRows(f)) { S.st.zrun = x.r.id; S.drawZoom(); zoom[x.r.id] = els.mside.innerHTML; }
    out[f] = { rows: S.frameRows(f).map((x) => ({ id: x.r.id, k: x.k, gap: x.gap, ok: x.ok })), html: els.insp.innerHTML, zoom };
  }
  S.renderTimeline();
  console.log(JSON.stringify({ out, frames: S.clipObj().frames, fps: S.clipObj().fps, timeline: els.tlsvg.innerHTML }));
}, 50);
"""  # noqa: E501 (embedded JavaScript kept on long lines)


@needs_node
@pytest.mark.parametrize("name", ["rates", "same"])
def test_the_static_site_reads_each_run_at_its_own_time(
    rates: dict[str, Any], tmp_path: Path, name: str
):
    """The set's static site (index.html with its manifest) reads every run's per-frame arrays at
    the run's own frame nearest the clip frame's time: a 15 fps run is never read at the 30 fps
    frame number nor shown as ended halfway; runs at one rate are read at the frame itself."""
    served = _server(rates, tmp_path)
    try:
        html = served.get(f"/sets/{name}/site/index.html")
        manifest = served.get(f"/sets/{name}/site/manifest.json")
    finally:
        served.close()
    assert html[0] == 200 and manifest[0] == 200
    (tmp_path / "index.html").write_bytes(html[2])
    (tmp_path / "manifest.json").write_bytes(manifest[2])
    (tmp_path / "site.js").write_text(SITE_STUB)
    done = subprocess.run(
        ["node", str(tmp_path / "site.js"), str(tmp_path / "index.html"),
         str(tmp_path / "manifest.json")],
        capture_output=True, text=True, timeout=60,
    )  # fmt: skip
    assert done.returncode == 0, done.stderr
    shown = json.loads(done.stdout)
    clip = next(iter(json.loads(manifest[2])["clips"].values()))
    runs = {r["id"]: r for r in clip["runs"] if r.get("frames")}
    assert shown["frames"] == 31 and shown["fps"] == clip["fps"]
    mixed = name == "rates"
    assert any(abs(r["fps"] - clip["fps"]) > 1e-3 for r in runs.values()) is mixed
    for f, state in shown["out"].items():
        f = int(f)
        for row in state["rows"]:
            run = runs[row["id"]]
            k = nearest(f, clip["fps"], run["fps"]) if mixed else f
            assert row["k"] == k, (f, row)
            gaps = run["frames"]["gap_cm"]
            assert row["ok"] is (k < len(gaps))
            assert row["gap"] == (gaps[k] if k < len(gaps) else None)
            zoom = state["zoom"][row["id"]]  # the zoom panel of the run at this frame
            if row["k"] != f:
                assert f"(its frame {k}, {k / run['fps']:.2f} s)" in state["html"]
                if row["ok"]:
                    assert f"own frame {k} ({k / run['fps']:.2f} s, {run['fps']:.2f} fps)" in zoom
            assert ("This run has no frame" in zoom) is (not row["ok"])
        if not mixed:
            assert "its frame" not in state["html"]
            assert not any("own frame" in z for z in state["zoom"].values())
    slow = [r for r in shown["out"]["30"]["rows"] if runs[r["id"]]["fps"] < 20]
    assert (len(slow) > 0) is mixed
    for row in slow:  # a completed 15 fps run is at its own last frame at 1.0 s, not ended
        if len(runs[row["id"]]["frames"]["gap_cm"]) == 16:
            assert row["k"] == 15 and row["ok"] is True
    assert "NaN" not in shown["timeline"]


# The overview page's own script with its data and a document that absorbs every DOM call: the
# hand-gap chart of one clip (curves(c)) as the page draws it.
OVERVIEW_STUB = r"""
const fs = require('fs'), vm = require('vm');
const [html, data, clip] = process.argv.slice(2);
const script = fs.readFileSync(html, 'utf8').split('<script>')[1].split('</script>')[0];
const stub = () => { const store = {}; return new Proxy(function () {}, { get: (t, k) => (k === Symbol.toPrimitive ? () => '' : k in store ? store[k] : (store[k] = stub())), set: (t, k, v) => { store[k] = v; return true; }, apply: () => stub() }); };
const sb = { window: {}, document: stub(), location: { hash: '' }, console };
vm.createContext(sb);
vm.runInContext(fs.readFileSync(data, 'utf8'), sb);
vm.runInContext(script + '\n;globalThis.__chart = curves(D.clips[' + JSON.stringify(clip) + ']);', sb);
console.log(JSON.stringify(sb.__chart));
"""  # noqa: E501 (embedded JavaScript kept on long lines)


@needs_node
@pytest.mark.parametrize("name", ["rates", "same"])
def test_the_overview_draws_each_run_at_its_own_rate(
    rates: dict[str, Any], tmp_path: Path, name: str
):
    """The set's overview keeps every kinematic and physics series' own rate, and its hand-gap
    chart draws each at its own times: a 15 fps curve spans the clip like the 30 fps one (it is
    not squeezed into the first half of the 30 fps frame axis); at one rate nothing moves."""
    import re

    served = _server(rates, tmp_path)
    try:
        html = served.get(f"/sets/{name}/site/overview.html")
        data = served.get(f"/sets/{name}/site/overview_data.js")
    finally:
        served.close()
    assert html[0] == 200 and data[0] == 200
    overview = json.loads(data[2].decode().split(" = ", 1)[1].rstrip().rstrip(";"))
    clip, view = next(iter(overview["clips"].items()))
    series = view["series"]
    results = rates["results"][name]
    assert {m: r["fps"] for m, r in series["runs"].items()} == {
        "a": _rate(results["a"]),
        "b": _rate(results["b"]),
    }
    assert sorted(r["fps"] for r in series["physics"].values()) == sorted(
        _rate(r) for r in results.values()
    )
    (tmp_path / "overview.html").write_bytes(html[2])
    (tmp_path / "overview_data.js").write_bytes(data[2])
    (tmp_path / "overview.js").write_text(OVERVIEW_STUB)
    done = subprocess.run(
        ["node", str(tmp_path / "overview.js"), str(tmp_path / "overview.html"),
         str(tmp_path / "overview_data.js"), clip],
        capture_output=True, text=True, timeout=60,
    )  # fmt: skip
    assert done.returncode == 0, done.stderr
    svg = json.loads(done.stdout)
    paths = re.findall(r'<path d="([^"]*)"([^>]*)>', svg)
    solid = [d for d, rest in paths if "dasharray" not in rest]  # the kinematic runs

    def x(frame: float) -> float:  # the chart's x of a clip frame (W 900, padding 40 and 10)
        return 40 + 850 * frame / series["frames"]

    lasts = {}
    for d in solid:
        points = re.findall(r"[ML]([\d.]+),", d)
        lasts[len(points)] = float(points[-1])
    for method, run in series["runs"].items():
        n = len(run["gap_cm"])
        scale = series["fps"] / run["fps"] if abs(run["fps"] - series["fps"]) > 1e-3 else 1
        assert lasts[n] == pytest.approx(x((n - 0.5) * scale), abs=0.15), method
        assert lasts[n] > 850  # both curves reach the end of the clip


# ---- a malformed but consistent curves file -----------------------------------------------------


DAMAGE: dict[str, Any] = {
    "self-check-list": lambda d: d.update(self_check=["a"]),
    "self-check-entry-text": lambda d: d["self_check"].update(a="ok"),
    "self-check-mean-text": lambda d: d["self_check"]["a"].update(mean_over_window_cm="44"),
    "self-check-note-number": lambda d: d["self_check"]["a"].update(note=5),
    "candidate-scaled-ratio-text": lambda d: d["candidates"]["a"].update(
        human_scaled={**d["human_scaled"], "ratio": "1"}
    ),
    "candidate-scaled-values-text": lambda d: d["candidates"]["a"].update(
        human_scaled={**d["human_scaled"], "values": ["x"]}
    ),
    "candidate-fps-zero": lambda d: d["candidates"]["a"].update(fps=0),
    "candidate-fps-text": lambda d: d["candidates"]["a"].update(fps="30"),
    "candidate-frames-negative": lambda d: d["candidates"]["a"].update(n_frames=-1),
    "candidate-value-text": lambda d: d["candidates"]["a"]["values"].__setitem__(3, "x"),
    "candidate-windows-reversed": lambda d: d["candidates"]["a"].update(windows=[[10, 5]]),
    "candidate-pair-out-of-range": lambda d: d["candidates"]["a"]["pair_idx"].__setitem__(0, 7),
    "candidate-ratio-source-number": lambda d: d["candidates"]["a"].update(ratio_source=1),
    "physics-fall-negative": lambda d: next(
        c for k, c in d["candidates"].items() if "_physics_" in k
    ).update(fall_s=-1),
    "candidates-empty": lambda d: d.update(candidates={}),
    "fps-text": lambda d: d.update(fps="30"),
    "human-raw-text": lambda d: d["human_raw"].__setitem__(0, "x"),
    "human-scaled-missing": lambda d: d.pop("human_scaled"),
    "human-scaled-ratio-missing": lambda d: d["human_scaled"].pop("ratio"),
    "human-pair-text": lambda d: d["human_pair_idx"].__setitem__(0, "3"),
    "threshold-missing": lambda d: d.pop("threshold_cm"),
    "rule-list": lambda d: d.update(rule=[]),
    "metric-number": lambda d: d.update(metric=5),
}


def _rewrite(result: Path, edit: Any) -> None:
    """Change the result's gap_curves.json with `edit` and list its new bytes in the record, so
    the files and the record stay consistent (the verifier accepts it; only the shape is wrong)."""
    from interactionbench.evaluation.artifacts import file_digest

    path = result / "gap_curves.json"
    document = json.loads(path.read_text())
    edit(document)
    path.write_text(json.dumps(document))
    record = json.loads((result / "evaluation.json").read_text())
    entry = record["outputs"]["gap_curves.json"]
    entry["sha256"] = file_digest(path)
    if "size" in entry:
        entry["size"] = path.stat().st_size
    (result / "evaluation.json").write_text(json.dumps(record))


def _pair(rates: dict[str, Any], root: Path) -> tuple[Path, Path]:
    """Copies of the two full-length Outcomes (methods a and b of the set `rates`)."""
    shutil.copytree(rates["first"], root / "a" / "first")
    shutil.copytree(rates["second"], root / "b" / "second")
    found = [
        next((root / n / o / "evaluations").glob("rates-*"))
        for n, o in (("a", "first"), ("b", "second"))
    ]
    return found[0], found[1]


@needs_node
@pytest.mark.parametrize("damage", sorted(DAMAGE))
def test_a_malformed_but_consistent_curves_file_is_left_out_beside_its_valid_neighbour(
    rates: dict[str, Any], tmp_path: Path, damage: str
):
    """One result's curves file is changed in a field the page, the merge or the static site
    reads, and its record is updated to match (record and output checks pass): the set page is
    still built and served, that result is left out with a reason that names the field and no
    local path, the valid neighbour keeps its curves, and the page runs."""
    from interactionbench.evaluation.artifacts import record_problems, verify_outputs
    from interactionbench.evaluation.curves import problem

    root = tmp_path / "malformed curves"
    bad, good = _pair(rates, root)
    assert problem(json.loads((bad / "gap_curves.json").read_text())) is None
    _rewrite(bad, DAMAGE[damage])
    record = json.loads((bad / "evaluation.json").read_text())
    assert record_problems(record) == [] and verify_outputs(bad, record) == []
    why = problem(json.loads((bad / "gap_curves.json").read_text()))
    assert why is not None, damage
    app = ResultsApp([root], state=tmp_path / "state")
    served = Client(app)
    try:
        page = app.page("rates")
        assert [i.folder for i in page.items] == [good]
        demo = _script(served, "rates", "demo.js", "window.EM_DEMO = ")
        (left,) = demo["left_out"]
        assert left == {"run": "malformed curves: a/first", "reason": why}
        assert f"Left out of this set: malformed curves: a/first ({why})" in demo["banner"]
        assert str(tmp_path) not in json.dumps(demo)
        table = _table(served, "rates")
        assert table["columns"] == ["b"] and "b" in table["curves"]["candidates"]
        assert served.get("/sets/rates/data.js")[0] == 200
        assert served.get("/sets/rates/site/manifest.json")[0] == 200
        run = _live(served, "rates", [{"hash": "#viewer"}, {"eval": "ui.v.text.textContent"}],
                    tmp_path)  # fmt: skip
    finally:
        served.close()
    shown = [s["eval"] for s in run["snaps"] if "eval" in s][0]
    assert shown.startswith("Frame 0 of 16 frames") and "Hand gap now" in shown


def test_legitimate_curve_documents_pass_the_check(rates: dict[str, Any], tmp_path: Path):
    """What evaluations and the merge really write is accepted: every stored export (kinematic
    and physics curves, a physics run that ended early), a self-check of a clip without a contact
    window, no self-check, and the combined page document with per-candidate rates and series."""
    from interactionbench.evaluation.curves import problem

    documents = [_own(r) for group in rates["results"].values() for r in group.values()]
    for document in documents:
        assert problem(document) is None
        no_window = json.loads(json.dumps(document))
        no_window["self_check"] = {
            key: {"mean_over_window_cm": None, "stored_in_report_cm": None, "note": "no window"}
            for key in document["candidates"]
        }
        assert problem(no_window) is None
        absent = {k: v for k, v in document.items() if k != "self_check"}
        assert problem(absent) is None and problem({**absent, "self_check": None}) is None
    served = _server(rates, tmp_path)
    try:
        merged = _table(served, "rates")["curves"]
    finally:
        served.close()
    assert all("fps" in c and "human_scaled" in c for c in merged["candidates"].values())
    assert problem(merged) is None


def test_a_curves_file_of_other_runs_is_named_and_the_result_still_shown(
    rates: dict[str, Any], tmp_path: Path
):
    """A well-formed curves file whose curves are not of its result's method: the result's report
    and physics stay on the page, its curves are not shown as its own, and the banner says so;
    the neighbour's curves are kept."""
    root = tmp_path / "other curves"
    bad, good = _pair(rates, root)

    def rename(document: dict[str, Any]) -> None:
        document["candidates"] = {
            key.replace("a", "z", 1): value for key, value in document["candidates"].items()
        }
        document["self_check"] = {
            key.replace("a", "z", 1): value for key, value in document["self_check"].items()
        }

    _rewrite(bad, rename)
    app = ResultsApp([root], state=tmp_path / "state")
    served = Client(app)
    try:
        assert sorted(i.folder.name for i in app.page("rates").items) == sorted(
            [bad.name, good.name]
        )
        demo = _script(served, "rates", "demo.js", "window.EM_DEMO = ")
        table = _table(served, "rates")
    finally:
        served.close()
    assert demo["left_out"] == []
    assert (
        "Hand-gap curves not shown: first (gap_curves.json has no curve of this run)"
        in (demo["banner"])
    )
    assert sorted(table["columns"]) == ["a", "b"]
    assert "b" in table["curves"]["candidates"] and "a" not in table["curves"]["candidates"]
    assert not any(k.startswith("z") for k in table["curves"]["candidates"])
