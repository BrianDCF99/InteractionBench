"""User rules over report.json values: synthetic fixtures only (no dataset, no clip files). Python
and the page's JS core run the same cases."""

import copy
import hashlib
import json
import shutil
import subprocess

import pytest
from evaluator_paths import PKG as ROOT
from test_metrics_page import _run_page
from test_summary import _run

from evalkit import rules as R
from evalkit import summary as S
from evalkit.cli import main

CORE = ROOT / "web" / "rules_core.js"


def V(value, unit="cm", source="guess"):
    return {"value": value, "unit": unit, "source": source}


def rule(i, metric, must, value, unit="cm", **extra):
    return {"id": i, "metric": metric, "must_be": must, "value": V(value, unit), **extra}


def doc(*rules, itype="handshake"):
    return {"rules_version": 1, "interaction_type": itype, "rules": list(rules)}


@pytest.fixture
def report(tmp_path):
    (tmp_path / "in").mkdir()
    p = tmp_path / "in" / "report.json"
    p.write_text(
        json.dumps(
            [
                _run("gmr", 0.294, 10.2, 14.3, success=False),
                _run("omni", 0.154, 0.0, 0.0665, awd=0.0991),
            ],
            indent=2,
        )
    )
    return p


@pytest.fixture
def tables(report):
    return S.build(S.read_records([report]))


GAP, OVER, SOLE = (
    "hand_gap_wrist_rr_handshake",
    "sphere_inter_robot_penetration",
    "foot_penetration_max_depth",
)
CASES = [
    doc(
        rule("gap", GAP, "at_most", 20),
        rule("over", OVER, "at_most", 5),
        rule("sole", SOLE, "at_most", 20),
        rule("jpe", "jpe", "at_most", 1, ""),
    ),
    doc(
        rule("a", "awd", "at_least", 0.1, "m"),
        rule("g", GAP, "at_most", 20, share_of_window=V(80, "percent")),
    ),
    doc(rule("x", "hand_gap_wrist_min4_hug", "at_most", 20, "")),
]


def test_counts_per_candidate_and_not_run_is_never_counted(tables):
    v = R.validate(CASES[0], tables)
    (res,) = R.evaluate_all(v, tables)
    st = [[c["status"] for c in r["cells"]] for r in res["rows"]]
    assert st == [
        ["not met", "met"],
        ["not met", "met"],
        ["met", "met"],
        ["not evaluated", "not evaluated"],
    ]
    assert res["counts"] == [
        {"met": 1, "evaluated": 3, "not_evaluated": 1},
        {"met": 3, "evaluated": 3, "not_evaluated": 1},
    ]
    assert [R.count_text(k) for k in res["counts"]] == [
        "rules met 1 of 3 (1 not evaluated)",
        "rules met 3 of 3 (1 not evaluated)",
    ]
    assert (
        "n/a" in res["rows"][3]["cells"][0]["reason"]
        and res["rows"][3]["cells"][0]["value"] is None
    )


def test_na_and_a_cell_turned_not_run_are_not_evaluated(tables):
    (res,) = R.evaluate_all(R.validate(CASES[2], tables), tables)
    assert [c["status"] for c in res["rows"][0]["cells"]] == ["not evaluated"] * 2 and "n/a" in res[
        "rows"
    ][0]["cells"][0]["reason"]
    assert res["counts"][0] == {"met": 0, "evaluated": 0, "not_evaluated": 1}
    t = copy.deepcopy(tables)
    row = R.metric_rows(t[0])[GAP]
    row["cells"][0] = {"value": None, "status": "not_run", "reason": "needs a thing"}
    row["cells"][1] = {
        "value": None,
        "status": "ran",
        "reason": "ran; no single value (see report.json)",
    }
    (res,) = R.evaluate_all(
        R.validate(doc(rule("g", GAP, "at_most", 1000)), t), t
    )  # 1000 cm: would be met by any number
    assert [c["status"] for c in res["rows"][0]["cells"]] == ["not evaluated"] * 2 and res[
        "counts"
    ][0]["met"] == 0 == res["counts"][1]["met"]
    assert "needs a thing" in res["rows"][0]["cells"][0]["reason"]


def test_share_of_window_has_no_curve_in_report_json_so_it_is_not_evaluated(tables):
    (res,) = R.evaluate_all(R.validate(CASES[1], tables), tables)
    assert [c["status"] for c in res["rows"][0]["cells"]] == [
        "met",
        "not met",
    ]  # awd at least 0.1 m: 0.19 met, 0.099 not
    assert [c["status"] for c in res["rows"][1]["cells"]] == [
        "not evaluated"
    ] * 2 and "per-frame curve" in res["rows"][1]["cells"][0]["reason"]


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_share_passing_targets_use_stored_curves_in_both_python_and_browser(tables):
    table = copy.deepcopy(tables[0])
    table["curves"] = {
        "metric": GAP,
        "candidates": {
            table["columns"][0]: {"values": [10, 20, 40, 10], "windows": [[0, 4]]},
            table["columns"][1]: {"values": [30, 30, 40, 0], "windows": [[0, 4]]},
        },
    }
    document = doc(rule("share", GAP, "at_most", 20, share_of_window=V(75, "percent")))
    result = R.evaluate(R.validate(document, [table]), table)
    cells = result["rows"][0]["cells"]
    assert [c["status"] for c in cells] == ["met", "not met"]
    assert [c["value"] for c in cells] == [75, 25]
    (js,) = run_js({"cases": [document], "tables": [table]})
    assert js["counts"] == [result["counts"]]
    assert js["statuses"] == [[[c["status"] for c in cells]]]


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
@pytest.mark.parametrize("bad", ["short", "null", "overlap", "negative", "wrong_metric"])
def test_share_targets_do_not_turn_incomplete_or_malformed_curves_into_verdicts(tables, bad):
    table = copy.deepcopy(tables[0])
    table["curves"] = {
        "metric": GAP,
        "candidates": {
            column: {"values": [10, 20, 40, 10], "windows": [[0, 4]]} for column in table["columns"]
        },
    }
    curve = table["curves"]["candidates"][table["columns"][0]]
    if bad == "short":
        curve["values"] = [10, 20]
    elif bad == "null":
        curve["values"][1] = None
    elif bad == "overlap":
        curve["windows"] = [[0, 3], [2, 4]]
    elif bad == "negative":
        curve["windows"] = [[-1, 4]]
    else:
        table["curves"]["metric"] = "some_other_quantity"
    document = doc(rule("share", GAP, "at_most", 20, share_of_window=V(75, "percent")))
    result = R.evaluate(R.validate(document, [table]), table)
    cells = result["rows"][0]["cells"]
    assert cells[0]["status"] == "not evaluated" and cells[0]["value"] is None
    assert cells[1]["status"] == ("not evaluated" if bad == "wrong_metric" else "met")
    (js,) = run_js({"cases": [document], "tables": [table]})
    assert js["statuses"] == [[[c["status"] for c in cells]]]
    assert js["counts"] == [result["counts"]]


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_a_share_target_still_fails_when_one_frame_exceeds_its_hard_limit(tables):
    table = copy.deepcopy(tables[0])
    table["curves"] = {
        "metric": GAP,
        "candidates": {
            column: {"values": [10, 10, 10, 100], "windows": [[0, 4]]}
            for column in table["columns"]
        },
    }
    document = doc(
        rule("share", GAP, "at_most", 20, share_of_window=V(75, "percent"), hard_limit=V(80))
    )
    result = R.evaluate(R.validate(document, [table]), table)
    for cell in result["rows"][0]["cells"]:
        assert cell["status"] == "fails"
        assert cell["value"] == cell["worst_value"] == 100
        assert cell["worst_frame"] == 3 and cell["limit"] == 80
        assert not cell.get("share")  # the failing value is a distance, not a percentage
    (js,) = run_js({"cases": [document], "tables": [table]})
    assert js["statuses"] == [[["fails", "fails"]]]
    assert js["counts"] == [result["counts"]]


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
@pytest.mark.parametrize(
    ("last", "limit", "value", "unit"), [(40, None, 75, "percent"), (100, 80, 100, "cm")]
)
def test_exported_share_verdicts_keep_the_declared_share_and_correct_value_unit(
    tables, last, limit, value, unit
):
    table = copy.deepcopy(tables[0])
    table["curves"] = {
        "metric": GAP,
        "candidates": {
            column: {"values": [10, 10, 10, last], "windows": [[0, 4]]}
            for column in table["columns"]
        },
    }
    extra = {"share_of_window": V(75, "percent")}
    if limit is not None:
        extra["hard_limit"] = V(limit)
    document = doc(rule("share", GAP, "at_most", 20, **extra))
    python = R.verdicts(R.validate(document, [table]), table)
    for candidate in python:
        (target,) = candidate["targets"]
        assert target["share_of_window"] == V(75, "percent")
        assert target["unit"] == "cm"  # the passing distance target
        assert target["value"] == value and target["value_unit"] == unit
    script = (
        "const C=require(process.argv[1]);"
        "const p=JSON.parse(require('fs').readFileSync(0));"
        "console.log(JSON.stringify(C.verdicts(p.doc,p.table)));"
    )
    result = subprocess.run(
        ["node", "-e", script, str(CORE)],
        input=json.dumps({"doc": document, "table": table}),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == python


def bad(tables, d):
    with pytest.raises(R.RulesError) as e:
        R.validate(d, tables)
    return e.value.errors


def test_unknown_metric_wrong_unit_unknown_keys_are_rejected_with_the_key_path(tables):
    errs = bad(
        tables,
        doc(
            rule("a", "no_such_metric", "at_most", 1),
            rule("b", GAP, "at_most", 1, "m"),
            rule("c", GAP, "at_most", 1),
        ),
    )
    assert any(e.startswith("rules[0].metric: no_such_metric is not a metric") for e in errs)
    assert any(
        e.startswith("rules[1].value.unit: 'm' differs from the unit of " + GAP) and "'cm'" in e
        for e in errs
    )
    assert not any(e.startswith("rules[2]") for e in errs)
    d = doc(rule("a", GAP, "at_most", 1, colour="red"))
    d["extra"] = 1
    d["rules"][0]["value"]["note"] = "x"
    errs = bad(tables, d)
    assert {
        "extra: unknown key",
        "rules[0].colour: unknown key",
        "rules[0].value.note: unknown key",
    } <= set(errs)
    errs = bad(
        tables,
        doc(
            rule("a", GAP, "sideways", 1),
            {**rule("a", GAP, "at_most", 1), "value": V(1, "cm", "hunch")},
        ),
    )
    assert (
        any(e.startswith("rules[0].must_be") for e in errs)
        and any(e.startswith("rules[1].value.source") for e in errs)
        and any("duplicate id" in e for e in errs)
    )
    assert any(
        e.startswith("rules[0].share_of_window: only offered")
        for e in bad(
            tables, doc(rule("a", "awd", "at_most", 1, "m", share_of_window=V(80, "percent")))
        )
    )
    assert any(
        e.startswith("interaction_type: no clip of type hug") for e in bad(tables, doc(itype="hug"))
    )


def test_export_then_import_gives_identical_rules(tables):
    for d in CASES + [doc(rule("t", GAP, "at_least", 0.000125)), doc()]:
        d = R.validate(d, tables) if d["rules"] and d["rules"][0]["metric"] != "x" else d
        text = R.dump(d)
        assert R.load_text(text) == d
        assert R.dump(R.load_text(text)) == text
    assert R.load_text(json.dumps(CASES[0])) == CASES[0]  # JSON is read too


def test_summary_rules_leaves_report_json_byte_identical_and_prints_no_verdict(
    report, tmp_path, capsys
):
    f = tmp_path / "rules.yaml"
    f.write_text(R.dump(CASES[0]))
    before = hashlib.sha256(report.read_bytes()).hexdigest()
    assert main(["summary", str(report), "--no-color", "--rules", str(f)]) == 0
    out = capsys.readouterr().out
    assert hashlib.sha256(report.read_bytes()).hexdigest() == before
    assert (
        "gmr: rules met 1 of 3 (1 not evaluated)" in out
        and "omni: rules met 3 of 3 (1 not evaluated)" in out
    )
    assert "jpe: jpe at most 1 [guess]" in out and "not evaluated: n/a:" in out
    assert "overall" in out and "no overall" in out.lower() and "Built-in rule (not yours)" in out
    assert main(["summary", str(report), "--json", "--rules", str(f)]) == 0
    assert json.loads(capsys.readouterr().out)["results"][0]["counts"][0]["met"] == 1
    assert hashlib.sha256(report.read_bytes()).hexdigest() == before


def test_summary_rules_bad_file_exits_naming_the_key_path(report, tmp_path):
    f = tmp_path / "rules.yaml"
    f.write_text(R.dump(doc(rule("a", GAP, "at_most", 1, "m"))))
    with pytest.raises(SystemExit) as e:
        main(["summary", str(report), "--rules", str(f)])
    assert "rules[0].value.unit" in str(e.value)


def test_summary_cli_attaches_read_only_window_curves(report, tmp_path, capsys):
    """The actual command uses frame counts, rather than thresholding the mean."""
    rules = tmp_path / "reader.yaml"
    rules.write_text(R.dump(doc(rule("gap", GAP, "at_most", 20, share_of_window=V(70, "percent")))))
    curves = tmp_path / "gap_curves.json"
    curves.write_text(
        json.dumps(
            {
                "clip_id": "377",
                "metric": GAP,
                "fps": 30,
                "candidates": {
                    "gmr": {"values": [10, 20, 15, 100], "windows": [[0, 4]], "ratio": 0.7},
                    "omni": {"values": [30, 20, 35, 100], "windows": [[0, 4]], "ratio": 0.9},
                },
            }
        )
    )
    paths = [report, rules, curves]
    before = [p.read_bytes() for p in paths]
    args = ["summary", str(report), "--rules", str(rules), "--curves", str(curves)]
    assert main(args + ["--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    cells = result["results"][0]["rows"][0]["cells"]
    assert [(c["status"], c["value"]) for c in cells] == [("met", 75), ("not met", 25)]
    assert result["tables"][0]["curves"]["candidates"]["omni"]["ratio"] == 0.9
    assert main(args + ["--no-color"]) == 0
    text = capsys.readouterr().out
    # a share is a percentage of window frames, never shown as if it were a distance
    assert "gmr: met (75% of window)" in text and "omni: not met (25% of window)" in text
    assert [p.read_bytes() for p in paths] == before


def _curves_file(path, candidates, clip="377"):
    path.write_text(
        json.dumps({"clip_id": clip, "metric": GAP, "fps": 30, "candidates": candidates})
    )
    return path


TARGET_RULES = doc(
    rule("share", GAP, "at_most", 20, share_of_window=V(70, "percent")),
    rule("ceiling", GAP, "at_most", 20, hard_limit=V(80)),
    rule("over", OVER, "at_most", 5),
)
TARGET_CURVES = {
    "gmr": {"values": [10, 20, 15, 100], "windows": [[0, 4]]},
    "omni": {"values": [30, 20, 35, 5], "windows": [[0, 4]]},
}


def test_summary_targets_report_writes_the_page_export_shape_without_touching_inputs(
    report, tmp_path, capsys
):
    """The command-line counterpart of the page's Full results export: each record gains only
    passing_targets, computed from the same stored curve. Whole-clip values: gmr gap 29.4 cm and
    overlap 10.2 cm; omni gap 15.4 cm and overlap 0.0 cm."""
    rules = tmp_path / "reader.json"
    rules.write_text(json.dumps(TARGET_RULES))
    curves = _curves_file(tmp_path / "gap_curves.json", TARGET_CURVES)
    out = tmp_path / "report_with_targets.json"
    inputs = (report, rules, curves)
    before = [p.read_bytes() for p in inputs]
    args = ["summary", str(report), "--rules", str(rules), "--curves", str(curves)]
    assert main(args + ["--targets-report", str(out), "--no-color"]) == 0
    text = capsys.readouterr().out
    assert [p.read_bytes() for p in inputs] == before
    assert "gmr: met (75% of window)" in text and "omni: not met (50% of window)" in text
    assert "gmr: fails (100 cm at frame 3; hard limit 80 cm)" in text
    assert "omni: met (15.4 cm)" in text and "gmr: not met (10.2 cm)" in text
    written, originals = json.loads(out.read_text()), json.loads(report.read_text())
    assert len(written) == len(originals) == 2
    by_column = {}
    for original, record in zip(originals, written, strict=True):
        assert {k: v for k, v in record.items() if k != "passing_targets"} == original
        by_column[original["variant"]] = record["passing_targets"]
    gmr, omni = by_column["gmr"]["targets"], by_column["omni"]["targets"]
    assert [t["state"] for t in gmr] == ["meets target", "fails", "does not meet target"]
    assert [t["state"] for t in omni] == ["does not meet target", "meets target", "meets target"]
    assert (gmr[0]["value"], gmr[0]["value_unit"], gmr[0]["share_of_window"]["value"]) == (
        75,
        "percent",
        70,
    )
    assert (gmr[1]["value"], gmr[1]["worst_frame"], gmr[1]["hard_limit"]) == (100, 3, 80)
    assert (omni[1]["value"], omni[1]["worst_value"], omni[1]["worst_frame"]) == (15.4, 35, 2)
    assert "value_unit" not in gmr[1] and "share_of_window" not in gmr[2]
    assert by_column["gmr"]["counts"] == {
        "meets_target": 1,
        "does_not_meet_target": 1,
        "fails": 1,
        "not_evaluated": 0,
    }


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_summary_targets_report_equals_the_page_cores_verdicts(report, tmp_path, capsys):
    rules = tmp_path / "reader.yaml"
    rules.write_text(R.dump(TARGET_RULES))
    curves = _curves_file(tmp_path / "gap_curves.json", TARGET_CURVES)
    out = tmp_path / "with_targets.json"
    args = ["summary", str(report), "--rules", str(rules), "--curves", str(curves)]
    assert main(args + ["--targets-report", str(out), "--json"]) == 0
    table = json.loads(capsys.readouterr().out)["tables"][0]
    script = (
        "const C=require(process.argv[1]);const p=JSON.parse(require('fs').readFileSync(0));"
        "console.log(JSON.stringify(C.verdicts(p.doc,p.table)));"
    )
    done = subprocess.run(
        ["node", "-e", script, str(CORE)],
        input=json.dumps({"doc": TARGET_RULES, "table": table}),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert done.returncode == 0, done.stderr
    browser = json.loads(done.stdout)
    for record in json.loads(out.read_text()):
        assert record["passing_targets"] == browser[table["columns"].index(record["variant"])]


def test_summary_targets_report_never_overwrites_and_needs_rules(report, tmp_path):
    rules = tmp_path / "reader.yaml"
    rules.write_text(R.dump(TARGET_RULES))
    kept = tmp_path / "kept.json"
    kept.write_text("keep")
    with pytest.raises(SystemExit) as error:
        main(["summary", str(report), "--rules", str(rules), "--targets-report", str(kept)])
    assert str(error.value).startswith("summary:") and "already exists" in str(error.value)
    assert kept.read_text() == "keep"
    new = tmp_path / "new.json"
    with pytest.raises(SystemExit) as error:
        main(["summary", str(report), "--targets-report", str(new)])
    assert "--rules" in str(error.value) and not new.exists()


def test_summary_curves_accept_the_upstream_and_repeated_forms(report, tmp_path, capsys):
    rules = tmp_path / "reader.yaml"
    rules.write_text(R.dump(TARGET_RULES))
    first = _curves_file(tmp_path / "377.json", TARGET_CURVES)
    other = _curves_file(tmp_path / "1137.json", TARGET_CURVES, clip="1137")
    base = ["summary", str(report), "--rules", str(rules)]
    results = []
    for curves in (
        ["--curves", str(first), str(other)],
        ["--curves", str(first), "--curves", str(other)],
    ):
        assert main(base + curves + ["--json"]) == 0
        results.append(json.loads(capsys.readouterr().out)["results"])
    assert results[0] == results[1]
    assert [c["status"] for c in results[0][0]["rows"][0]["cells"]] == ["met", "not met"]
    with pytest.raises(SystemExit) as error:
        main(base + ["--curves", str(first), str(first), "--json"])
    assert "duplicate curves for clip 377" in str(error.value)


def test_attach_curves_preserves_metadata_and_rejects_ambiguous_clip_documents(tables):
    curves = {
        "clip_id": "377",
        "metric": GAP,
        "candidates": {"gmr": {"values": [10], "windows": [[0, 1]], "profile": "custom"}},
        "options": {"normalization": "kept"},
    }
    original = copy.deepcopy(curves)
    R.attach_curves(tables, [curves])
    assert tables[0]["curves"] == curves
    tables[0]["curves"]["candidates"]["gmr"]["values"][0] = 99
    assert curves == original
    with pytest.raises(ValueError, match="duplicate.*377"):
        R.attach_curves(tables, [curves, curves])


@pytest.mark.parametrize(
    "bad",
    [
        {
            "schema": "interaction-eval.gap-curves.v2",
            "schema_version": 2,
            "clip_id": "377",
            "metric": GAP,
            "candidates": {},
        },
        {"clip_id": "377", "metric": GAP, "candidates": []},
        {"metric": GAP, "candidates": {}},
        [],
    ],
)
def test_summary_cli_rejects_bad_curve_document_without_traceback(report, tmp_path, bad):
    path = tmp_path / "bad_curves.json"
    path.write_text(json.dumps(bad))
    with pytest.raises(SystemExit) as error:
        main(["summary", str(report), "--curves", str(path), "--json"])
    assert str(error.value).startswith("summary:")
    assert "Traceback" not in str(error.value)


def test_presets_are_valid_all_guess_and_cover_the_handshake_failure_cases(tables):
    hs = json.loads((ROOT / "web" / "presets" / "handshake.json").read_text())
    R.validate(hs, tables)
    assert {r["metric"] for r in hs["rules"]} == {GAP, OVER, SOLE}
    for name in ("handshake", "hug"):
        d = json.loads((ROOT / "web" / "presets" / f"{name}.json").read_text())
        assert d["interaction_type"] == name and all(
            r["value"]["source"] == "guess" for r in d["rules"]
        )


# ---- the page's JS core gives the same answers
# --------------------------------------------------------------------------------------------------
needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")


def run_js(payload):
    script = (
        "const C=require(process.argv[1]);const p=JSON.parse(require('fs').readFileSync(0));"
        "const out=p.cases.map(d=>{const v=C.validate(d,p.tables);return "
        "{errors:v.errors,dump:C.dump(d),parsed:C.parse(C.dump(d)).doc,"
        "counts:v.ok?C.evaluateAll(d,p.tables).map(r=>r.counts):null,statuses:v.ok?C.evaluateAll(d,p.tables).map(r=>r.rows.map(x=>x.cells.map(c=>c.status))):null}});"
        "console.log(JSON.stringify(out));"
    )
    p = subprocess.run(
        ["node", "-e", script, str(CORE)],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert p.returncode == 0, p.stderr
    return json.loads(p.stdout)


@needs_node
def test_js_core_matches_python_on_errors_dump_parse_and_counts(tables):
    cases = CASES + [
        doc(rule("a", "no_such_metric", "at_most", 1), rule("b", GAP, "at_most", 1, "m")),
        doc(rule("t", GAP, "at_least", 0.000125)),
        doc(itype="hug"),
    ]
    out = run_js({"cases": cases, "tables": tables})
    for d, js in zip(cases, out, strict=False):
        try:
            R.validate(d, tables)
            py_errs = []
        except R.RulesError as e:
            py_errs = e.errors
        assert js["errors"] == py_errs
        assert (
            js["dump"] == R.dump(d) and js["parsed"] == d
        )  # same text, and the page reads what it writes
        if not py_errs:
            assert js["counts"] == [r["counts"] for r in R.evaluate_all(d, tables)]
            assert js["statuses"] == [
                [[c["status"] for c in x["cells"]] for x in r["rows"]]
                for r in R.evaluate_all(d, tables)
            ]


@needs_node
def test_rules_tab_renders_the_steps_and_the_define_tab_keeps_its_note(tmp_path, report):
    res = _run_page(tmp_path, report, hash_="#rules")
    txt = res["rootText"]
    for s in (
        "Applies to 1 clip: 377 (InterHuman).",
        "Scenario file this page writes",
        "Export scenario and rules",
        "Load a preset",
        "Preview on clip 377",
        "Built-in rule (thresholds: basis not recorded)",
    ):
        assert s in txt, s
    assert [x[2] for x in res["tabs"]][:2] == ["Library", "Rules"]
    define = _run_page(tmp_path, report, hash_="#define")
    assert (
        "Rules here are evaluated in the page; they do not change report.json" in define["rootText"]
    )
