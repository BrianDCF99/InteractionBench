"""Evaluation sets whose evaluations were made with their own settings, shown together.

Two real (synthetic) trials of one clip are evaluated into several sets, each evaluation with its
own configuration: its own height ratio, its own robot profile (two valid profiles that differ only
in the link of the `right_wrist` role: a schema-valid robustness fixture, not a proposed mapping),
or its own scenario file (a custom name, or the built-in name with its own contact pair and trim).
The results page, Apply, the scaled-human readouts and the static site must keep every
evaluation's own inputs and reference; the reference's retargeter is recorded the way
InteractionBench records it (`identity.name` only).
"""

import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("yaml")
pytest.importorskip("matplotlib")
pytest.importorskip("mujoco")

import yaml  # noqa: E402
from evaluation_fixtures import ROBOT_YAML, write_trial  # noqa: E402
from test_results_server import Client  # noqa: E402

from interactionbench.evaluation import evaluate  # noqa: E402
from interactionbench.evaluation.server import ResultsApp  # noqa: E402
from interactionbench.execution import run_attempt  # noqa: E402

OMNI = {
    "identity": {"name": "omni", "builtin": False, "distribution": {"name": "t", "version": "0"}}
}
ELBOW_YAML = ROBOT_YAML.replace(
    "right_wrist: right_wrist_yaw_link", "right_wrist: right_elbow_link"
)
needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")


@pytest.fixture(scope="module")
def pair(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Two completed trials of one clip, evaluated into the sets `ratios` (height ratio 0.5 for
    method a, 1.0 for b), `profiles` (b with the elbow profile), `custom` (a scenario file named
    my-handshake; b with the elbow profile) and `left-hands` (a file keeping the name handshake
    with a left-wrist pair and a longer trim)."""
    from evalkit.resources import SCENARIOS_DIR

    assert ELBOW_YAML != ROBOT_YAML
    base = tmp_path_factory.mktemp("sets") / "two outcomes"
    paths = write_trial(base / "trial", retargeter=OMNI)
    first, done = run_attempt(paths["setup"], "first")
    assert done["status"] == "completed"
    second, done = run_attempt(paths["setup"], "second")
    assert done["status"] == "completed"
    folder = paths["config"].parent
    (folder / "robots" / "mini-elbow.yaml").write_text(ELBOW_YAML)
    scenarios = folder / "scenarios"
    scenarios.mkdir()
    handshake = (SCENARIOS_DIR / "handshake.yaml").read_text()
    custom = handshake.replace("name: handshake", "name: my-handshake", 1)
    (scenarios / "my-handshake.yaml").write_text(custom)
    left = handshake.replace("{a: right_wrist, b: right_wrist}", "{a: left_wrist, b: left_wrist}")
    left = left.replace("hold_trim_frac: 0.2", "hold_trim_frac: 0.3")
    assert left != handshake and "name: handshake" in left
    (scenarios / "left-hands.yaml").write_text(left)
    configs: dict[str, Path] = {}

    def run(outcome: Path, name: str, method: str, **changes: Any) -> Any:
        document = yaml.safe_load(paths["config"].read_text())
        options = {"plots": False, "frames": False, **changes.pop("options", {})}
        document.update(name=name, method=method, options=options, **changes)
        config = folder / f"{name}-{method}.yaml"
        config.write_text(yaml.safe_dump(document))
        result = evaluate(outcome, config)
        assert result.status == "completed", result.reason
        configs.setdefault(name, config)
        return result

    elbow = "robots/mini-elbow.yaml"
    own = "scenarios/my-handshake.yaml"
    results = {
        "ratios": [
            run(first, "ratios", "a", options={"height_ratio": 0.5}),
            run(second, "ratios", "b", options={"height_ratio": 1.0}),
        ],
        "profiles": [run(first, "profiles", "a"), run(second, "profiles", "b", robot=elbow)],
        "custom": [
            run(first, "custom", "a", scenario=own),
            run(second, "custom", "b", scenario=own, robot=elbow),
        ],
        "left-hands": [run(first, "left-hands", "a", scenario="scenarios/left-hands.yaml")],
    }
    return {**paths, "first": first, "second": second, "results": results, "configs": configs}


@pytest.fixture
def client(pair: dict[str, Any], tmp_path: Path) -> Any:
    app = ResultsApp(
        [pair["runs"]],
        state=tmp_path / "state",
        evaluation_configs=list(pair["configs"].values()),
        web_viewer=None,
    )
    served = Client(app)
    yield served
    served.close()


def _script(client: Client, name: str, file: str, prefix: str) -> Any:
    text = client.get(f"/sets/{name}/{file}")[2].decode()
    return json.loads(text.split(prefix, 1)[1].split(";\n", 1)[0])


def _table(client: Client, name: str) -> dict[str, Any]:
    data = _script(client, name, "data.js", "window.EM_DATA.data = ")
    (table,) = data["tables"]
    return dict(table)


def _site_script(client: Client, name: str, file: str) -> Any:
    status, _, body = client.get(f"/sets/{name}/site/{file}")
    assert status == 200, body[:300]
    text = body.decode()
    return json.loads(text.split(" = ", 1)[1].rstrip().rstrip(";"))


def _own_curves(result: Any) -> dict[str, Any]:
    return dict(json.loads((result.directory / "gap_curves.json").read_text()))


def _method(result: Any) -> str:
    return str(result.record["outcome"]["method"])


def _handshake() -> dict[str, Any]:
    from evalkit.resources import SCENARIOS_DIR

    return dict(yaml.safe_load((SCENARIOS_DIR / "handshake.yaml").read_text()))


# ---- the method labels: the recorded retargeter identity -------------------------------------


def test_columns_are_named_after_the_recorded_retargeter_identity(client: Client):
    """The reference records its retargeter as `identity.name` (omni): the page and the overview
    name the columns OmniRetarget, while the columns themselves stay the evaluated methods."""
    demo = _script(client, "profiles", "demo.js", "window.EM_DEMO = ")
    assert demo["viewer"]["methods"] == ["a", "b"]
    assert demo["viewer"]["method_names"] == {"a": "OmniRetarget", "b": "OmniRetarget"}
    assert demo["labels"]["a"] == "OmniRetarget, kinematic"
    overview = _site_script(client, "profiles", "overview_data.js")
    assert overview["methods"] == ["a", "b"]
    assert overview["display"]["a"] == overview["display"]["b"] == "OmniRetarget"


def test_column_labels_read_the_recorded_name_then_the_identity_then_the_method():
    from interactionbench.evaluation.webui import _column_names, retargeter_name

    def item(key: str, method: str, retargeter: Any) -> Any:
        return SimpleNamespace(key=key, method=method, results={"retargeter": retargeter})

    items = [
        item("k1", "ib_omni", {"identity": {"name": "omni"}}),  # the identity only
        item("k2", "ib_gmr", {"name": "gmr"}),  # an older provenance: a flat name only
        item("k3", "m3", {"name": "omni", "identity": {"name": "omni"}}),  # as written
        item("k7", "m7", {"name": "gmr", "identity": {"name": "omni"}}),  # an edited name
        item("k4", "m4", {"name": "gmr", "identity": "not an object"}),
        item("k5", "ib_x", None),  # nothing recorded: the method
        item("k6", "ib_omni", {"identity": {"name": "omni"}}),
    ]
    columns = {"k1": "ib_omni", "k2": "ib_gmr", "k3": "m3", "k4": "m4", "k5": "ib_x"}
    columns["k7"] = "m7"
    columns["k6"] = "ib_omni~a1b2c3"  # another reference of the method: its prefix is kept
    labels = _column_names(items, columns)  # type: ignore[arg-type]
    assert labels == {
        "ib_omni": "OmniRetarget",
        "ib_gmr": "GMR",
        "m3": "OmniRetarget",
        "m4": "GMR",
        "m7": "GMR",
        "ib_x": "IB_X",
        "ib_omni~a1b2c3": "OmniRetarget (a1b2c3)",
    }
    assert retargeter_name({"retargeter": {"identity": {"name": ""}, "name": "gmr"}}) == "gmr"
    assert retargeter_name({"retargeter": {"identity": {"name": "omni"}, "name": ""}}) == "omni"
    assert retargeter_name({}) is None and retargeter_name({"retargeter": []}) is None


# ---- Apply with each evaluation's own robot profile --------------------------------------------


def test_apply_exports_every_evaluations_curves_with_its_own_robot_profile(
    client: Client, pair: dict[str, Any], tmp_path: Path
):
    """Both evaluations have hand-gap curves, computed with their own robot profiles. Applying
    the unchanged scenario computes every curve again with each evaluation's own profile: no
    column or physics run is dropped, every value and every curve's own metadata come out as
    stored. The exporter's legacy single-profile export of the combined report still checks
    itself, and refuses: one profile cannot reproduce both evaluations."""
    from evalkit.scenarios.scenario import load_scenario
    from evalkit.tools import export_gap_curves

    table = _table(client, "profiles")
    clip = table["clip_id"]
    stored = table["curves"]
    runs = {r.record["outcome"]["method"]: r for r in pair["results"]["profiles"]}
    keys = set(stored["candidates"])
    assert {"a", "b"} <= keys and len([k for k in keys if "_physics_" in k]) == 2
    for method, result in runs.items():
        own = _own_curves(result)
        assert stored["candidates"][method]["values"] == own["candidates"][method]["values"]
    # the profiles differ where it matters: the hand gaps are not the same
    assert stored["candidates"]["a"]["values"] != stored["candidates"]["b"]["values"]
    status, applied = client.post(
        "/sets/profiles/api/apply", {"clip": clip, "scenario": _handshake()}
    )
    assert status == 200, applied
    assert applied["curves"] == {"status": "available", "reason": None}
    again = next(t for t in applied["data"]["tables"] if t["clip_id"] == clip)["curves"]
    assert set(again["candidates"]) == keys
    fields = ("values", "windows", "n_frames", "ratio", "ratio_source", "pair_idx", "fall_s",
              "fall_frame", "frames_observed", "coverage_note", "human_scaled")  # fmt: skip
    for key, curve in stored["candidates"].items():
        for field in fields:
            assert again["candidates"][key].get(field) == curve.get(field), (key, field)
    assert set(again["self_check"]) == {"a", "b"}
    for method in ("a", "b"):
        check = again["self_check"][method]
        assert abs(check["mean_over_window_cm"] - check["stored_in_report_cm"]) <= 0.05
    # the legacy export with a single robot profile for the combined report: its self-check
    folder = client.app.state / applied["folder"]
    with pytest.raises(export_gap_curves.ExportError, match="self-check failed for b"):
        export_gap_curves.export(
            str(folder / "report.json"),
            str(folder / "clips"),
            str(tmp_path / "site" / "legacy"),
            None,
            str(pair["robot"]),
            site=tmp_path / "site",
            echo=lambda _line: None,
            scenario=load_scenario("handshake"),
        )
    # a changed trigger: every evaluation's curves are computed again, none dropped
    edited = _handshake()
    edited["trigger"] = {**edited["trigger"], "tau_m": 0.28, "k_frames": 3}
    status, changed = client.post("/sets/profiles/api/apply", {"clip": clip, "scenario": edited})
    assert status == 200, changed
    new = next(t for t in changed["data"]["tables"] if t["clip_id"] == clip)
    assert set(new["curves"]["candidates"]) == keys
    for method in ("a", "b"):
        assert new["curves"]["candidates"][method]["windows"] == [
            new["run_frames"][method]["window"]
        ]


# ---- each run's own scaled human ---------------------------------------------------------------


# The set page under node: for viewer 2 showing method a, then b, the readout, the flagged
# worst/best frames and the chart of the "difference from the human" and hand-gap replays, with
# an optional Apply response (argv[3]) as the page's applied state.
SCALING_STUB = r"""
const fs = require('fs'), vm = require('vm');
class El {
  constructor(tag) { this.tagName = tag; this.children = []; this.attrs = {}; this.className = ''; this._text = ''; this.style = { setProperty() {} }; this.listeners = {}; this.value = ''; }
  setAttribute(k, v) { this.attrs[k] = String(v); } getAttribute(k) { return this.attrs[k]; }
  addEventListener(k, f) { this.listeners[k] = f; }
  append(...c) { for (const x of c) if (x !== null && x !== undefined) this.children.push(typeof x === 'string' ? Object.assign(new El('#text'), { _text: x }) : x); }
  prepend(...c) { this.append(...c); } replaceWith() {} remove() {}
  replaceChildren(...c) { this.children = []; this.append(...c); }
  set textContent(v) { this.children = []; this._text = String(v); }
  get textContent() { return this._text + this.children.map((c) => c.textContent).join(''); }
  all(f, out = []) { for (const c of this.children) { if (f(c)) out.push(c); c.all(f, out); } return out; }
  focus() {}
}
const byId = { top: new El('header'), tabs: new El('nav'), root: new El('main') };
const document = { body: new El('body'), createElement: (t) => new El(t), createElementNS: (n, t) => new El(t), getElementById: (i) => byId[i], addEventListener() {} };
class Img { set src(v) { this._src = v; } get src() { return this._src; } }
const sb = { document, location: { hash: '#viewer', protocol: 'http:', hostname: '127.0.0.1' }, window: { addEventListener() {}, fetch: async () => ({ ok: true, json: async () => ({ types: [] }) }) },
  performance: { now: () => 0 }, requestAnimationFrame: () => 0, cancelAnimationFrame() {}, setTimeout: () => 0, clearTimeout() {}, Image: Img, console, URLSearchParams };
sb.fetch = sb.window.fetch;
vm.createContext(sb);
const src = fs.readFileSync(process.argv[2], 'utf8').replace(/window\./g, 'globalThis.window.');
vm.runInContext('globalThis.window = this.window;' + src, sb);
const ask = (e) => vm.runInContext(e, sb);
if (process.argv[3]) { sb.__body = JSON.parse(fs.readFileSync(process.argv[3], 'utf8')); ask("st.applied = appliedState(__body, shown()[0], { kind: 'rules', applied: [], notApplied: [] })"); }
const out = {};
for (const method of ['a', 'b']) {
  ask(`(() => { const r = vw(), base = r.tiles[0]; r.count = 2; r.tiles[1] = { ...base, kind: 'robot', editing: false, method: ${JSON.stringify(method)}, mode: 'kinematic' }; r.from = 2; })()`);
  out[method] = {};
  for (const replay of ['far_human', 'hand_gap']) {
    ask(`vw().replay = ${JSON.stringify(replay)}`);
    out[method][replay] = ask(`(() => { const r = vw(), fl = flagsOf(r), card = replayCard(r, fl); return { perFrame: replaySpec(r).perFrame, readout: gapReadout(r, 0), worst: fl.worst, best: fl.best, card: card.textContent, key: candKey(anyRun(r.tiles[1])), applied: !!st.applied }; })()`);
  }
}
console.log(JSON.stringify(out));
"""  # noqa: E501 (embedded JavaScript kept on long lines)


def _bundle(client: Client, name: str, folder: Path) -> Path:
    """The set page as the browser runs it: the generated scripts, then js/*.js in page order."""
    from evalkit.resources import PROTOTYPE_DIR, WEB_DIR

    scripts = [
        client.get(f"/sets/{name}/{f}")[2].decode() for f in ("config.js", "data.js", "demo.js")
    ]
    order = [
        line.split('src="', 1)[1].split('"', 1)[0]
        for line in (PROTOTYPE_DIR / "index.html").read_text().splitlines()
        if 'src="js/' in line
    ]
    shared = {
        "js/05_builder.js": WEB_DIR / "builder_core.js",
        "js/10_rules.js": WEB_DIR / "rules_core.js",
    }
    code = [shared.get(n, PROTOTYPE_DIR / n).read_text() for n in order]
    path = folder / "page.js"
    path.write_text("\n".join(scripts + code).replace('"use strict";', ""))
    return path


def fmt(value: float) -> str:
    """The page's `fmt` (00_core.js) for values from 0.001 to 1e5: three significant digits."""
    return format(float(f"{value:.3g}"), "g")


def _expected(result: Any, window: list[int]) -> dict[str, Any]:
    """From one evaluation's own gap_curves.json: the difference from its own scaled human at
    frame 0, and the worst and best frames of that difference in its window (first of equals)."""
    own = _own_curves(result)
    values = own["candidates"][_method(result)]["values"]
    human = own["human_scaled"]["values"]
    diff = [abs(v - h) for v, h in zip(values, human, strict=False)]
    frames = range(window[0], min(window[1], len(values)))
    worst = max(frames, key=lambda f: (diff[f], -f))
    best = min(frames, key=lambda f: (diff[f], f))
    return {"d0": diff[0], "worst": worst, "best": best, "ratio": own["human_scaled"]["ratio"]}


def test_every_curve_keeps_its_own_evaluations_scaled_human(client: Client, pair: dict[str, Any]):
    """Two evaluations of one clip with height ratios 0.5 and 1.0: the combined curves keep each
    evaluation's exact scaled-human series, ratio and source on its own curves (and the shared
    series of a single export as the fallback), before and after an unchanged Apply."""
    table = _table(client, "ratios")
    curves = table["curves"]
    a, b = pair["results"]["ratios"]
    for result, ratio in ((a, 0.5), (b, 1.0)):
        own = _own_curves(result)
        method = _method(result)
        assert own["human_scaled"]["ratio"] == ratio
        for key, candidate in curves["candidates"].items():
            if key == method or key.startswith(f"{method}_physics_"):
                assert candidate["human_scaled"] == own["human_scaled"], key
    assert curves["candidates"]["a"]["human_scaled"] != curves["candidates"]["b"]["human_scaled"]
    # the single-export layout stays: the shared series is one evaluation's own (the fallback)
    assert curves["human_scaled"] in (
        _own_curves(a)["human_scaled"],
        _own_curves(b)["human_scaled"],
    )
    status, applied = client.post(
        "/sets/ratios/api/apply", {"clip": table["clip_id"], "scenario": _handshake()}
    )
    assert status == 200, applied
    again = next(t for t in applied["data"]["tables"] if t["clip_id"] == table["clip_id"])
    for key, candidate in curves["candidates"].items():
        assert again["curves"]["candidates"][key]["human_scaled"] == candidate["human_scaled"]
        assert again["curves"]["candidates"][key]["values"] == candidate["values"]


@needs_node
def test_the_viewer_compares_each_run_with_its_own_scaled_human(
    client: Client, pair: dict[str, Any], tmp_path: Path
):
    """The Viewer's "difference from the human" readout, its worst and best frames and the chart
    use the chosen run's own scaled human (ratio 0.5 for a, 1.0 for b), never the other run's,
    and the hand-gap chart names that run's ratio; the same after an unchanged Apply."""
    table = _table(client, "ratios")
    a, b = pair["results"]["ratios"]
    expected = {_method(r): _expected(r, table["run_frames"][_method(r)]["window"]) for r in (a, b)}
    # The single shared series of the combined curves is one evaluation's own: for the other
    # method it is the wrong reference, which the readout must never use.
    shared = table["curves"]["human_scaled"]["values"]
    wrong = {
        m: abs(_own_curves(r)["candidates"][m]["values"][0] - shared[0])
        for r, m in ((a, "a"), (b, "b"))
    }
    other = next(m for m in wrong if fmt(wrong[m]) != fmt(expected[m]["d0"]))
    status, applied = client.post(
        "/sets/ratios/api/apply", {"clip": table["clip_id"], "scenario": _handshake()}
    )
    assert status == 200, applied
    (tmp_path / "applied.json").write_text(json.dumps(applied))
    (tmp_path / "stub.js").write_text(SCALING_STUB)
    page = _bundle(client, "ratios", tmp_path)
    for extra in ([], [str(tmp_path / "applied.json")]):
        done = subprocess.run(
            ["node", str(tmp_path / "stub.js"), str(page), *extra],
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert done.returncode == 0, done.stderr
        shown = json.loads(done.stdout)
        for method, want in expected.items():
            far, gap = shown[method]["far_human"], shown[method]["hand_gap"]
            assert far["perFrame"] and far["key"] == method and far["applied"] == bool(extra)
            assert f"Difference from the human now: {fmt(want['d0'])} cm" in far["readout"]
            assert (far["worst"], far["best"]) == (want["worst"], want["best"])
            assert f"at frame {want['worst']}" in far["readout"]
            assert f"human scaled to the robot's size (× {want['ratio']:.3f}" in gap["card"]
        assert fmt(wrong[other]) not in shown[other]["far_human"]["readout"].split("Worst")[0]
        assert shown["a"]["far_human"]["readout"] != shown["b"]["far_human"]["readout"]


# ---- the static site: each evaluation's kept scenario and robot profile ------------------------


def _primary(result: Any) -> dict[str, Any]:
    records = json.loads((result.directory / "report.json").read_text())
    return dict(next(r for r in records if r["keypoint_profile"] == "anatomical"))


def _arrays(result: Any, robot_from: Any, scenario: Any) -> dict[str, Any]:
    """`evalkit.site.run_arrays` of one evaluation's converted clip at its stored ratio."""
    from evalkit.io import load_npz
    from evalkit.robot_config import load_robot_config
    from evalkit.site import run_arrays

    record = _primary(result)
    res = record["result"]
    clip = load_npz(result.directory / "common" / f"{record['clip_id']}_{_method(result)}.npz")
    robot = load_robot_config(robot_from.directory / "inputs" / "robot.yaml")
    ratio = res["meta"]["height_ratio_robot_over_human"]
    return dict(run_arrays(clip, scenario, robot.with_profile("anatomical"), ratio))


def test_the_static_site_uses_each_evaluations_kept_custom_scenario_and_profile(
    client: Client, pair: dict[str, Any]
):
    """A scenario file named my-handshake (not a packaged name): the site is built from the
    scenario each evaluation kept, and each method's per-frame arrays come from its own robot
    profile (the other method's profile gives other arrays). The overview and the builder are
    the same set's: its scenario, methods and clip."""
    from evalkit.scenarios.scenario import load_scenario
    from evalkit.site import stored_trigger

    status, _, body = client.get("/sets/custom/site/manifest.json")
    assert status == 200, body[:400]
    manifest = json.loads(body)
    (clip,) = manifest["clips"]
    entry = manifest["clips"][clip]
    assert entry["scenario"] == "my-handshake"
    runs = {r["method"]: r for r in entry["runs"]}
    assert set(runs) == {"a", "b"}
    a, b = pair["results"]["custom"]
    for result in (a, b):
        res = _primary(result)["result"]
        kept = load_scenario(result.directory / "inputs" / "scenario.yaml", stored_trigger(res))
        assert kept.name == "my-handshake"
        assert runs[_method(result)]["frames"] == _arrays(result, result, kept)["frames"]
    kept_b = load_scenario(
        b.directory / "inputs" / "scenario.yaml", stored_trigger(_primary(b)["result"])
    )
    other = _arrays(b, a, kept_b)  # b's clip with a's (the first evaluation's) profile
    assert other["frames"]["gap_cm"] != runs["b"]["frames"]["gap_cm"]
    overview = _site_script(client, "custom", "overview_data.js")
    view = overview["clips"][clip]
    assert view["scenario"] == "my-handshake" and view["check"]["status"] in ("ok", "flag")
    assert view["check"]["tau_m"] == kept_b.tau_m
    assert {m: r["gap_cm"] for m, r in view["series"]["runs"].items()} == {
        m: r["frames"]["gap_cm"] for m, r in runs.items()
    }
    assert overview["methods"] == ["a", "b"]
    presets = _site_script(client, "custom", "builder_presets.js")
    assert set(presets) == {"my-handshake"} and presets["my-handshake"]["clip"] == clip
    for page in ("index.html", "overview.html", "builder.html"):
        assert client.get(f"/sets/custom/site/{page}")[0] == 200


def test_the_static_site_keeps_a_changed_definition_under_a_built_in_name(
    client: Client, pair: dict[str, Any]
):
    """A scenario file that keeps the name handshake but has its own contact pair (left wrists)
    and trim: the site uses that kept definition, not the packaged handshake of the same name
    (whose right-wrist pair gives other contact frames on this clip)."""
    from evalkit.scenarios.scenario import load_scenario
    from evalkit.site import scenario_from_result, stored_trigger

    (result,) = pair["results"]["left-hands"]
    res = _primary(result)["result"]
    kept = load_scenario(result.directory / "inputs" / "scenario.yaml", stored_trigger(res))
    builtin = scenario_from_result(res)
    assert kept.name == builtin.name == "handshake"
    assert kept.contact_pairs != builtin.contact_pairs and kept.hold_trim_frac == 0.3
    manifest = json.loads(client.get("/sets/left-hands/site/manifest.json")[2])
    (entry,) = manifest["clips"].values()
    (run,) = entry["runs"]
    own = _arrays(result, result, kept)
    assert run["frames"] == own["frames"] and entry["human"] == own["human"]
    assert "left_wrist<->left_wrist" in entry["contact_definition"]
    packaged = _arrays(result, result, builtin)
    assert packaged["human"]["contact"] != entry["human"]["contact"]
    # the overview checks the human reference with the kept definition too
    from evalkit.scenario_check import check_clip

    overview = _site_script(client, "left-hands", "overview_data.js")
    ((clip, view),) = overview["clips"].items()
    npz = result.directory / "common" / f"{clip}_{_method(result)}.npz"
    own_check = check_clip(
        clip, npz, None, scenario=str(result.directory / "inputs" / "scenario.yaml")
    )
    packaged_check = check_clip(clip, npz, None, scenario="handshake")
    assert view["check"]["windows"] == json.loads(json.dumps(own_check.get("windows", [])))
    assert own_check.get("windows", []) != packaged_check.get("windows", [])
