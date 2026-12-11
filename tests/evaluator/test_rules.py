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
        if not py_errs and not any("share_of_window" in r for r in d["rules"]):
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
