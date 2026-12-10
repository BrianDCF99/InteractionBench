"""Full results (report.json) of the chosen viewers: each viewer's own evaluation, by identity.

Real (synthetic) trials of one reference and method with the built-in PD controller: run IDs pd-a
(gain 35), pd-b (gain 90) and pd-c (gain 120), run in that order. The set `handshake-mini` is the
fixture configuration evaluated for pd-a and pd-b (pd-b, evaluated last, is the column's newest
evaluation, whose records are the kinematic column). The set `repeats` evaluates all three with a
robot profile that has a second keypoint profile, pd-a at its own frame rate (15 fps) and pd-b and
pd-c at 30 fps (pd-c is the newest): two repeats of the controller that are neither the column's
newest, and an evaluation whose own numbers and frames differ from the column's.

The page's own Export panel and Download button run under Node against the real results server.
A physics viewer exports its own run's report (its own physics section and source), never the
column's newest; several physics viewers export each distinct run once and nothing else; a
kinematic viewer exports its column's records. Passing targets are the verdicts of each record's
own numbers. The same holds after Apply (the scenario the clip was evaluated with, and a changed
one) and after Reset. The exported file reads as a report.json in the evaluator.
"""

import base64
import json
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("yaml")
pytest.importorskip("matplotlib")
pytest.importorskip("mujoco")

import yaml  # noqa: E402
from evaluation_fixtures import ROBOT_YAML, write_trial  # noqa: E402
from test_evaluation_sets import _bundle, _script  # noqa: E402
from test_results_server import LIVE_STUB, Client, _handshake  # noqa: E402

from interactionbench.evaluation import evaluate  # noqa: E402
from interactionbench.evaluation.server import ResultsApp  # noqa: E402
from interactionbench.execution import run_attempt  # noqa: E402

needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
GAINS = {"pd-a": 35, "pd-b": 90, "pd-c": 120}
# The fixture robot with a second keypoint profile (the wrists at the elbows): a schema-valid
# robustness fixture, so every evaluation has two records, not a proposed mapping.
TWO_PROFILES = ROBOT_YAML + (
    "keypoint_profiles:\n  elbows:\n    left_wrist: left_elbow_link\n"
    "    right_wrist: right_elbow_link\n"
)
NEW_KEYS = ("exported_from", "passing_targets")


def _evaluate(outcome: Path, config: Path) -> Any:
    """`evaluate`, started in a new second: records keep their finish time to the second and the
    page's newest evaluation of a column is the latest finished, so each evaluation here is
    unambiguously newer than the one before."""
    from interactionbench.evaluation.artifacts import now

    start = now()
    while now() == start:
        time.sleep(0.05)
    return evaluate(outcome, config)


@pytest.fixture(scope="module")
def runs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    base = tmp_path_factory.mktemp("report export") / "three runs"
    paths = write_trial(base / "trial")
    setup = json.loads(paths["setup"].read_text())
    outcomes = {}
    for run_id, kp in GAINS.items():
        settings = {"kp": kp, "kd": 6, "period_ticks": 1}
        changed = paths["setup"].with_name(f"setup-{run_id}.json")
        controller = {"name": "pd", "settings": settings}
        changed.write_text(json.dumps({**setup, "controller": controller}))
        outcomes[run_id], done = run_attempt(changed, run_id)
        assert done["status"] == "completed"
    fixture = {r: _evaluate(outcomes[r], paths["config"]) for r in ("pd-a", "pd-b")}
    folder = paths["config"].parent
    (folder / "robots" / "mini-two.yaml").write_text(TWO_PROFILES)
    repeats = {}
    for run_id, fps in (("pd-a", 15), ("pd-b", 30), ("pd-c", 30)):
        document = yaml.safe_load(paths["config"].read_text())
        document.update(name="repeats", robot="robots/mini-two.yaml")
        document.update(options={"plots": False, "frames": False})
        document["human"] = {**document["human"], "fps": fps}
        config = folder / f"repeats-{run_id}.yaml"
        config.write_text(yaml.safe_dump(document))
        repeats[run_id] = _evaluate(outcomes[run_id], config)
    for result in [*fixture.values(), *repeats.values()]:
        assert result.status == "completed", result.reason
    return {**paths, "outcomes": outcomes, "fixture": fixture, "repeats": repeats}


def _served(runs: dict[str, Any], tmp_path: Path) -> Client:
    return Client(ResultsApp([runs["runs"]], state=tmp_path / "state"))


def _stored(result: Any, roots: Any) -> list[dict[str, Any]]:
    """The evaluation's report.json records as every page of the server shows them: exactly as
    stored, with local folders redacted."""
    from interactionbench.evaluation.redact import redact

    return list(redact(json.loads((result.directory / "report.json").read_text()), roots))


def _run_id(record: dict[str, Any]) -> str:
    (block,) = record["result"]["physics_ib"].values()
    return str(block["source"]["run_id"])


def _modes(served: Client, name: str) -> tuple[str, str, dict[str, str]]:
    """(clip, column, {run ID: its mode on the page}) from the page's physics blocks."""
    demo = _script(served, name, "demo.js", "window.EM_DEMO = ")
    ((clip, per_column),) = demo["physics"].items()
    ((column, blocks),) = per_column.items()
    return clip, column, {b["source"]["run_id"]: mode for mode, b in blocks.items()}


# Choose the viewers (method, mode) of the page and open a fresh export panel.
CHOOSE = """(() => {
  const r = vw(), base = r.tiles.find((t) => t.kind) || r.tiles[0];
  r.tiles = %s.map(([method, mode]) => ({ ...base, kind: 'robot', editing: false, method, mode }));
  r.count = r.tiles.length; r.frame = 0; st.rs = null; render();
  return JSON.stringify(exportRuns().map((x) => [x.i + 1, x.tl.mode, !!x.phys]));
})()"""
FULL_ONLY = [
    {"hash": "#results"},
    {"button": "Export"},
    {"change": "Metrics summary (CSV)", "target": {"checked": False}},
    {"change": "Physics results (CSV)", "target": {"checked": False}},
    {"change": "Full results (report.json)", "target": {"checked": True}},
    {"button": "Download", "enabled": True},
]


def _choose(tiles: list[tuple[str, str]]) -> list[dict[str, Any]]:
    return [{"eval": CHOOSE % json.dumps(tiles)}, *FULL_ONLY]


def _live(served: Client, name: str, actions: list[Any], tmp_path: Path) -> dict[str, Any]:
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


def _downloads(run: dict[str, Any]) -> list[list[dict[str, Any]]]:
    for download in run["downloads"]:
        assert download["name"].endswith("_report.json"), download["name"]
    return [json.loads(base64.b64decode(d["data"])) for d in run["downloads"]]


def _without_new_keys(record: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in record.items() if k not in NEW_KEYS}


def _by_run(records: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    found: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        found.setdefault(_run_id(record), []).append(record)
    return found


def _keys(served: Client, name: str) -> dict[str, str]:
    """{run ID: the evaluation key of its evaluation in the set}, from the server's own page."""
    return {str(i.summary.get("run_id")): i.key for i in served.app.page(name).items}


# ---- what the page is given -------------------------------------------------------------------


def test_every_evaluation_is_on_the_page_by_its_identity(runs: dict[str, Any], tmp_path: Path):
    """The page holds every evaluation by its evaluation key: the column's newest names the
    column's records; every other one (an older run, a repeat of the controller) keeps its own
    full records, exactly as stored, and its own table."""
    served = _served(runs, tmp_path)
    roots = served.app.redact_roots
    try:
        data = _script(served, "repeats", "data.js", "window.EM_DATA.data = ")
        clip, column, modes = _modes(served, "repeats")
        keys = _keys(served, "repeats")
    finally:
        served.close()
    entries = {e["run"]: e for e in data["evaluations"]}
    assert sorted(entries) == ["pd-a", "pd-b", "pd-c"]
    for run_id, entry in entries.items():
        result = runs["repeats"][run_id]
        assert entry["id"] == keys[run_id] and entry["mode"] == modes[run_id]
        assert (entry["clip"], entry["column"]) == (clip, column)
        assert entry["evaluation_id"] == result.record["evaluation_id"]
        assert entry["representative"] is (run_id == "pd-c")
    assert entries["pd-c"]["records_in"] == "reports" and "records" not in entries["pd-c"]
    assert data["reports"] == _stored(runs["repeats"]["pd-c"], roots)
    for run_id in ("pd-a", "pd-b"):
        own = entries[run_id]
        assert own["records"] == _stored(runs["repeats"][run_id], roots)
        assert {r["keypoint_profile"] for r in own["records"]} == {"anatomical", "elbows"}
        assert {_run_id(r) for r in own["records"]} == {run_id}
        assert own["table"]["columns"] == [column]
    fa = entries["pd-a"]["table"]["run_frames"][column]["fps"]
    assert fa == pytest.approx(15, rel=1e-6)  # pd-a's own table is at its own rate
    curves = json.loads((runs["repeats"]["pd-a"].directory / "gap_curves.json").read_text())
    shown = entries["pd-a"]["table"]["curves"]["candidates"][column]["values"]
    assert shown == curves["candidates"][column]["values"]


# ---- the export -------------------------------------------------------------------------------


@needs_node
def test_a_physics_viewer_exports_its_own_runs_report_not_the_newest(
    runs: dict[str, Any], tmp_path: Path
):
    """The reported defect: pd-a and pd-b evaluated with the fixture configuration; only the
    physics viewer of pd-a (the older run) is chosen, with Full results only. The file holds
    pd-a's own records exactly as stored (physics_ib.pd.source.run_id pd-a), never pd-b's; the
    physics viewer of pd-b exports pd-b's."""
    served = _served(runs, tmp_path)
    roots = served.app.redact_roots
    try:
        clip, column, modes = _modes(served, "handshake-mini")
        keys = _keys(served, "handshake-mini")
        assert set(modes) == {"pd-a", "pd-b"}
        actions = [{"hash": "#viewer"}]
        actions += _choose([(column, modes["pd-a"])]) + _choose([(column, modes["pd-b"])])
        run = _live(served, "handshake-mini", actions, tmp_path)
    finally:
        served.close()
    older, newer = _downloads(run)
    for records, run_id in ((older, "pd-a"), (newer, "pd-b")):
        result = runs["fixture"][run_id]
        assert records and {_run_id(r) for r in records} == {run_id}
        assert [_without_new_keys(r) for r in records] == _stored(result, roots)
        for record in records:
            assert record["exported_from"] == {
                "evaluation": keys[run_id],
                "evaluation_id": result.record["evaluation_id"],
                "run": run_id,
                "column": column,
                "viewers": [{"viewer": 1, "shown_as": "physics run", "mode": modes[run_id]}],
                "applied": None,
            }
    assert "pd-b" not in json.dumps(older)
    for local in {str(runs["runs"].parent), str(runs["runs"].resolve().parent)}:
        assert local not in json.dumps([older, newer])  # redacted, as on every page


@needs_node
def test_two_repeats_and_mixed_viewers_export_each_chosen_evaluation_once(
    runs: dict[str, Any], tmp_path: Path
):
    """Set `repeats`: the physics viewers of pd-a and pd-b (two repeats of one controller, neither
    the column's newest) export both runs' own records, every keypoint profile, and nothing of
    pd-c. A kinematic viewer with the physics viewer of pd-a exports the column's records (pd-c's
    evaluation, named as the kinematic reference) and pd-a's; a kinematic viewer with the physics
    viewer of pd-c exports pd-c's evaluation once, named for both viewers. A viewer that is not
    ticked exports nothing."""
    served = _served(runs, tmp_path)
    roots = served.app.redact_roots
    try:
        clip, column, modes = _modes(served, "repeats")
        a, b, c = (modes[r] for r in ("pd-a", "pd-b", "pd-c"))
        actions = [{"hash": "#viewer"}]
        actions += _choose([(column, a), (column, b)])
        actions += _choose([(column, "kinematic"), (column, a)])
        actions += _choose([(column, "kinematic"), (column, c)])
        actions += [{"eval": CHOOSE % json.dumps([(column, a), (column, b), (column, c)])}]
        actions += FULL_ONLY[:-1] + [
            {"change": "Viewer 3", "target": {"checked": False}},
            {"button": "Download", "enabled": True},
        ]
        run = _live(served, "repeats", actions, tmp_path)
    finally:
        served.close()
    repeats, mixed, same, unticked = _downloads(run)
    stored = {r: _stored(runs["repeats"][r], roots) for r in ("pd-a", "pd-b", "pd-c")}
    profiles = {"anatomical", "elbows"}
    shown = _by_run(repeats)
    assert sorted(shown) == ["pd-a", "pd-b"]
    for run_id, records in shown.items():
        assert [_without_new_keys(r) for r in records] == stored[run_id]
        assert {r["keypoint_profile"] for r in records} == profiles
        assert {r["exported_from"]["run"] for r in records} == {run_id}
    assert "pd-c" not in json.dumps(repeats)
    shown = _by_run(mixed)
    assert sorted(shown) == ["pd-a", "pd-c"]
    assert [_without_new_keys(r) for r in shown["pd-c"]] == stored["pd-c"]
    assert [_without_new_keys(r) for r in shown["pd-a"]] == stored["pd-a"]
    assert shown["pd-c"][0]["exported_from"]["viewers"] == [
        {"viewer": 1, "shown_as": "kinematic reference", "mode": "kinematic"}
    ]
    assert shown["pd-a"][0]["exported_from"]["viewers"] == [
        {"viewer": 2, "shown_as": "physics run", "mode": a}
    ]
    assert "pd-b" not in json.dumps(mixed)
    assert [_without_new_keys(r) for r in same] == stored["pd-c"]  # once, for both viewers
    assert same[0]["exported_from"]["viewers"] == [
        {"viewer": 1, "shown_as": "kinematic reference", "mode": "kinematic"},
        {"viewer": 2, "shown_as": "physics run", "mode": c},
    ]
    assert sorted(_by_run(unticked)) == ["pd-a", "pd-b"]


# A passing target on the hand gap (its per-frame metric), set as the Rules tab stores it.
TARGET = """(() => {
  const ty = typeById(vw().tiles[0].type), doc = linesDoc(ty), metric = DATA.tables[0].curves.metric;
  const cand = { ...doc, rules: [{ id: 'r1', metric, must_be: 'at_most', value: { value: 20, unit: 'cm', source: 'guess' } }] };
  const ok = RulesCore.validate(cand, rlTagged(ty)).ok; st.rules[ty.id] = cand; return JSON.stringify({ ok, metric });
})()"""  # noqa: E501 (embedded JavaScript kept on long lines)


@needs_node
def test_passing_targets_are_the_verdicts_of_each_records_own_numbers(
    runs: dict[str, Any], tmp_path: Path
):
    """With a passing target on the hand gap, pd-a's exported records carry pd-a's own verdict:
    its own value and its own worst frame (at its own 15 fps), not the column's (pd-c at 30 fps,
    whose records carry their own)."""
    from evalkit.page_data import page_data_from_records

    served = _served(runs, tmp_path)
    roots = served.app.redact_roots
    try:
        clip, column, modes = _modes(served, "repeats")
        actions = [{"hash": "#viewer"}, {"eval": TARGET}]
        actions += _choose([(column, "kinematic"), (column, modes["pd-a"])])
        run = _live(served, "repeats", actions, tmp_path)
    finally:
        served.close()
    target = json.loads(run["snaps"][1]["eval"])
    assert target["ok"] is True
    (records,) = _downloads(run)
    shown = _by_run(records)

    def expected(run_id: str) -> tuple[float, int]:
        result = runs["repeats"][run_id]
        (table,) = page_data_from_records(_stored(result, roots))["tables"]
        row = next(r for g in table["groups"] for r in g["rows"] if r["key"] == target["metric"])
        curve = json.loads((result.directory / "gap_curves.json").read_text())["candidates"]
        values, windows = curve[column]["values"], curve[column]["windows"]
        frames = [i for w in windows for i in range(w[0], min(w[1], len(values)))]
        worst = max(frames, key=lambda i: (values[i], -i))
        return float(row["cells"][0]["value"]), worst

    worst = {}
    for run_id in ("pd-a", "pd-c"):
        value, worst[run_id] = expected(run_id)
        for record in shown[run_id]:
            verdict = record["passing_targets"]
            assert verdict["column"] == column
            (got,) = verdict["targets"]
            assert got["metric"] == target["metric"] and got["target"] == 20
            assert got["value"] == pytest.approx(value) and got["worst_frame"] == worst[run_id]
            assert got["state"] == ("meets target" if value <= 20 else "does not meet target")
    assert worst["pd-a"] != worst["pd-c"]  # 15 fps frames, not the column's 30 fps frames


def _install(body: dict[str, Any]) -> str:
    """The page's own appliedState with an Apply answer of the server (as postApply sets it)."""
    return (
        f"(() => {{ st.applied = appliedState({json.dumps(body)}, shown()[0], {{ kind: 'rules', "
        "applied: [], notApplied: [] }); return !!st.applied.evaluations; })()"
    )


@needs_node
def test_after_apply_each_viewer_exports_its_own_units_applied_report(
    runs: dict[str, Any], tmp_path: Path
):
    """Apply (the scenario the clip was evaluated with, then a changed trigger) computes every
    evaluation of the clip again; the answer names each unit by its evaluation. Exported after
    each Apply: the physics viewers of pd-a and pd-b give their own applied records (their own run
    in the physics section, the applied scenario) and nothing of pd-c; a kinematic viewer with pd-a
    gives the column's applied records and pd-a's. With the evaluated scenario every applied record
    equals the stored one. Reset exports the stored records again."""
    served = _served(runs, tmp_path)
    roots = served.app.redact_roots
    try:
        clip, column, modes = _modes(served, "repeats")
        keys = _keys(served, "repeats")
        a, b = modes["pd-a"], modes["pd-b"]
        apply = "/sets/repeats/api/apply"
        status, same = served.post(apply, {"clip": clip, "scenario": _handshake()})
        assert status == 200, same
        edited = _handshake()
        edited["trigger"] = {**edited["trigger"], "tau_m": 0.28, "k_frames": 3}
        status, changed = served.post(apply, {"clip": clip, "scenario": edited})
        assert status == 200, changed
        actions: list[dict[str, Any]] = [{"hash": "#viewer"}]
        for body in (same, changed):
            actions += [{"eval": _install(body)}]
            actions += _choose([(column, a), (column, b)])
            actions += _choose([(column, "kinematic"), (column, a)])
        actions += [{"eval": "(() => { st.applied = null; return 'reset'; })()"}]
        actions += _choose([(column, a), (column, b)])
        run = _live(served, "repeats", actions, tmp_path)
    finally:
        served.close()
    for body in (same, changed):
        units = {u["run"]: u for u in body["evaluations"]}
        assert sorted(units) == ["pd-a", "pd-b", "pd-c"]
        for run_id, unit in units.items():
            assert unit["id"] == keys[run_id] and unit["mode"] == modes[run_id]
            assert unit["representative"] is (run_id == "pd-c") and unit["physics"] is True
        for run_id in ("pd-a", "pd-b"):
            assert {_run_id(r) for r in units[run_id]["records"]} == {run_id}
            assert {r["keypoint_profile"] for r in units[run_id]["records"]} == {
                "anatomical",
                "elbows",
            }
        assert units["pd-c"]["records_in"] == "reports"
        assert {_run_id(r) for r in body["reports"]} == {"pd-c"}
    evals = [s["eval"] for s in run["snaps"] if "eval" in s and not str(s["eval"]).startswith("[")]
    assert evals == [True, True, "reset"]
    exports = _downloads(run)
    assert len(exports) == 5
    stored = {r: _stored(runs["repeats"][r], roots) for r in ("pd-a", "pd-b", "pd-c")}
    for body, (repeats, mixed) in ((same, exports[0:2]), (changed, exports[2:4])):
        units = {u["run"]: u for u in body["evaluations"]}
        tau = body["scenario"]["trigger"]["tau_m"]
        shown = _by_run(repeats)
        assert sorted(shown) == ["pd-a", "pd-b"]
        for run_id, records in shown.items():
            assert [_without_new_keys(r) for r in records] == units[run_id]["records"]
            assert all(r["result"]["scenario"]["tau_m"] == tau for r in records)
            assert all(r["exported_from"]["applied"] == body["folder"] for r in records)
            assert all(r["exported_from"]["evaluation"] == keys[run_id] for r in records)
        shown = _by_run(mixed)
        assert sorted(shown) == ["pd-a", "pd-c"]
        assert [_without_new_keys(r) for r in shown["pd-c"]] == body["reports"]
        assert [_without_new_keys(r) for r in shown["pd-a"]] == units["pd-a"]["records"]
        if body is same:  # the evaluated scenario: every number as stored
            for run_id, records in _by_run(repeats).items():
                assert [r["result"]["physics_ib"] for r in records] == [
                    r["result"]["physics_ib"] for r in stored[run_id]
                ]
        else:
            before = [r["result"]["physics_ib"]["pd"]["interaction"] for r in stored["pd-a"]]
            after = [r["result"]["physics_ib"]["pd"]["interaction"] for r in shown["pd-a"]]
            assert after != before
    reset = _by_run(exports[4])
    assert [_without_new_keys(r) for r in reset["pd-a"]] == stored["pd-a"]
    assert [_without_new_keys(r) for r in reset["pd-b"]] == stored["pd-b"]
    assert all(r["exported_from"]["applied"] is None for r in exports[4])


@needs_node
def test_the_exported_file_reads_as_a_report_in_the_evaluator(runs: dict[str, Any], tmp_path: Path):
    """The file of two repeats is a report.json the evaluator reads: one column per exported
    evaluation (the second named as the evaluator names a repeated variant), every value as its
    own stored record has it."""
    from evalkit.page_data import page_data_from_records
    from evalkit.summary import read_records

    served = _served(runs, tmp_path)
    roots = served.app.redact_roots
    try:
        clip, column, modes = _modes(served, "repeats")
        chosen = [(column, modes["pd-a"]), (column, modes["pd-b"])]
        actions = [{"hash": "#viewer"}, *_choose(chosen)]
        run = _live(served, "repeats", actions, tmp_path)
    finally:
        served.close()
    path = tmp_path / "exported.json"
    path.write_bytes(base64.b64decode(run["downloads"][0]["data"]))
    (table,) = page_data_from_records(read_records([path]))["tables"]
    assert table["columns"] == [column, f"{column}#2"]
    for i, run_id in enumerate(("pd-a", "pd-b")):
        (own,) = page_data_from_records(_stored(runs["repeats"][run_id], roots))["tables"]
        mine = [[row["cells"][i] for row in g["rows"]] for g in table["groups"]]
        assert mine == [[row["cells"][0] for row in g["rows"]] for g in own["groups"]], run_id


@needs_node
def test_a_chosen_viewer_without_records_is_named_never_left_out_silently(
    runs: dict[str, Any], tmp_path: Path
):
    """A kinematic viewer of the column and a viewer on a method that has no evaluation of the
    clip: the file holds the column's records (pd-c's evaluation), and the export's message names
    the viewer that has none, instead of leaving it out silently."""
    served = _served(runs, tmp_path)
    roots = served.app.redact_roots
    try:
        clip, column, modes = _modes(served, "repeats")
        actions = [{"hash": "#viewer"}, *_choose([(column, "kinematic"), ("nobody", "kinematic")])]
        run = _live(served, "repeats", actions, tmp_path)
    finally:
        served.close()
    (records,) = _downloads(run)
    assert [_without_new_keys(r) for r in records] == _stored(runs["repeats"]["pd-c"], roots)
    assert {r["exported_from"]["viewers"][0]["viewer"] for r in records} == {1}
    name = run["downloads"][0]["name"]
    after = run["snaps"][-1]["text"].split(f"Downloaded {name}.", 1)[1]
    end = "no report records are on this page, so Full results has none for it."
    assert end in after
    message = after.split(end, 1)[0] + end  # the message alone, not the page text after it
    assert message.startswith(" Viewer 2 (") and f"clip {clip}" in message
    assert "Viewer 1" not in message and message.count("Viewer ") == 1
