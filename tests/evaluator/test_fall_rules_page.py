"""Page side of two things: (A) the reader's own pass/fail line shown with the tool's default
verdict beside it, in the Results tab and in the exports, and
(B) the fall rule on the Rules page, with the rule in force and the default rule's fall time on
the physics card and in the physics export.

The default verdict is plain text labelled "at default threshold X (basis)": it must never colour,
order or count runs (checked here by changing it and by reading the code)."""

import csv
import io
import json
import re
import subprocess
import zipfile

import pytest
import yaml
from evaluator_paths import PKG
from test_adapters import CFG as MINI_CFG
from test_apply import _page_run
from test_hard_limit import GAP
from test_ib_adapter import MODEL, write_fixture
from test_ib_physics import kin_result, write_outcome
from test_library import user_dir  # noqa: F401  (autouse fixture: an empty configs/user/)
from test_metrics_page import needs_node
from test_physics_export_page import EXPORT, demo, rows_of, run
from test_thresholds_page import SUCCESS_BLOCK, with_thresholds
from test_viewer_page import TO_LINES

from evalkit import ib_physics as IP
from evalkit import thresholds as TH
from evalkit.adapters.ib import convert_reference
from evalkit.scenarios.scenario import load_scenario

ROOT = PKG
WEB = ROOT / "web" / "metrics_prototype"
STEPS = [
    {"hash": "#rules"},
    *[
        {"button": "Next: " + n}
        for n in ("When it happens", "How long it holds", "Metrics", "Pass/fail lines")
    ],
]


# ================================================================================================
# A: the reader's line beside the tool's default verdict
def targets_page(tmp_path, success_a=False, success_b=True, extra_lines=(), after=()):
    tmp_path.mkdir(parents=True, exist_ok=True)
    import test_metrics_page as M
    import test_summary

    p, clips = M._syn_report(tmp_path)
    site = tmp_path / "site"
    curves = M.X.export(p, out=site / "gaps", load=M._loader(clips), site=site, echo=lambda s: None)
    rep = tmp_path / "rep" / "report.json"
    rep.parent.mkdir()
    full = [
        test_summary._run("gmr", 0.294, 10.2, 14.3),
        test_summary._run("omni", 0.154, 0.0, 0.0665),
    ]
    for r in full:
        r["result"]["scenario"]["windows"] = [M.WIN]
    rep.write_text(json.dumps(full))

    def mutate(data):
        keep = data["tables"][0].get(
            "curves"
        )  # the exported per-frame curves of the page; with_thresholds adds a stand-in of its own
        with_thresholds(data)
        data["tables"][0]["curves"] = keep
        for rec, ok in zip(data["reports"], (success_a, success_b), strict=False):
            rec["result"]["in_window"]["success"]["distance_std"] = {**SUCCESS_BLOCK, "success": ok}

        from evalkit.page_data import page_data_from_records

        data["tables"][0]["success_details"] = page_data_from_records(data["reports"])["tables"][0][
            "success_details"
        ]

    acts = [
        *TO_LINES,
        {"change": "Metric", "target": {"value": GAP}},
        {"input": "Value", "value": "20"},
        {"input": "Hard limit", "value": "30"},
        {"button": "Add line"},
        *extra_lines,
        {"hash": "#results"},
        *after,
    ]
    return _page_run(tmp_path, rep, {"actions": acts}, mutate, curves=[curves])


@needs_node
def test_the_readers_line_shows_its_closest_value_frames_and_margin_and_the_tools_default_beside_it(
    tmp_path,
):
    txt = targets_page(tmp_path)["snaps"][-1]["rootText"]
    assert "Your passing targets" in txt and "fails past 30 cm" in txt
    assert re.search(
        r"yours: closest [\d.]+ cm, \d+ of \d+ window frames meet it, margin [+-][\d.]+ cm", txt
    )
    assert (
        "default: no at default threshold 0.3 m (reported); closest 30.19 cm, 0 of 74 window frames under, margin -0.19 cm"  # noqa: E501 (retained literal/expectation)
        in txt
    )  # the tool's verdict for GMR
    assert (
        "default: yes at default threshold 0.3 m (reported); closest 30.19 cm" in txt
    )  # and for OmniRetarget (the injected flag)
    assert "never colours, orders or counts the runs" in txt


@needs_node
def test_a_metric_the_tool_has_no_default_for_says_so_and_a_one_value_line_has_no_frames(tmp_path):
    txt = targets_page(
        tmp_path,
        extra_lines=[
            {"change": "Metric", "target": {"value": "awd"}},
            {"input": "Value", "value": "0.2"},
            {"button": "Add line"},
        ],
    )["snaps"][-1]["rootText"]
    assert "no default threshold for this metric" in txt
    assert re.search(
        r"yours: value [\d.]+ m \(one value for the whole clip: no frames\), margin [+-][\d.]+ m",
        txt,
    )


@needs_node
def test_the_default_verdict_never_changes_the_readers_states_order_or_counts(tmp_path):
    a = targets_page(tmp_path / "a", False, False)["snaps"][-1]["rootText"]
    b = targets_page(tmp_path / "b", True, True)["snaps"][-1]["rootText"]

    def strip(t):
        return re.sub(
            r"default: (yes|no) at default threshold[^\n]*?window frames under, margin [+-][\d.]+ cm",  # noqa: E501 (retained literal/expectation)
            "DEFAULT",
            t,
        )

    assert a != b and "default: no" in a and "default: yes" in b
    assert strip(a) == strip(b)  # everything else, the states, the counts, the order, is identical


def test_the_default_verdict_is_plain_text_in_the_page_code():
    src = (WEB / "js" / "47_results_page.js").read_text()
    cell = src[src.index("const c = res.rows[k].cells[x.run.col]") :]
    cell = cell[: cell.index("}))")]
    assert (
        'class: "small muted", "data-kind": "default"' in cell
        and "statusChip(c)" in cell
        and "statusChip(dt" not in cell
        and "defaultVerdict" not in cell.replace("dt = lineDetails", "")
    )
    for forbidden in (".sort(", "sort(("):
        assert (
            forbidden
            not in src[src.index("function defaultVerdict") : src.index("function thresholdsCard")]
        )
    assert (
        "st_chip(" not in src[src.index("const defaultText") : src.index("function lineDetails")]
    )  # no chip, so no colour


@needs_node
def test_the_exports_carry_both_verdicts(tmp_path):
    res = targets_page(tmp_path, after=[{"button": "Export"}, {"button": "Download"}])
    text = res["blobs"][-1]
    if text.startswith("PK") or "," in text[:5] and text.split(",")[0].isdigit():
        z = zipfile.ZipFile(io.BytesIO(bytes(int(b) for b in text.split(","))))
        text = z.read(next(n for n in z.namelist() if "summary" in n)).decode()
    body = [ln for ln in text.splitlines() if not ln.startswith("#")]
    head = next(csv.reader([body[0]]))
    assert head[:8] == [
        "group",
        "metric",
        "unit",
        "your line",
        "thresholds used",
        "threshold basis",
        "threshold origin",
        "tool default threshold (basis)",
    ]
    assert any(h.endswith("yours (closest, window frames, margin)") for h in head) and any(
        h.endswith("tool default verdict") for h in head
    )
    rows = list(csv.DictReader(io.StringIO("\n".join(body))))
    gap = next(r for r in rows if "hand gap" in r["metric"].lower() or "Hand gap" in r["metric"])
    assert gap["tool default threshold (basis)"] == "at default threshold 0.3 m (reported)"
    yours = [v for k, v in gap.items() if k.endswith("yours (closest, window frames, margin)")]
    default = [v for k, v in gap.items() if k.endswith("tool default verdict")]
    assert all(
        re.search(r"closest [\d.]+ cm, \d+ of \d+ window frames meet it, margin [+-][\d.]+ cm", v)
        for v in yours
    )
    assert all(
        v.startswith("default: ")
        and "at default threshold 0.3 m (reported)" in v
        and "closest 30.19 cm, 0 of 74 window frames under, margin -0.19 cm" in v
        for v in default
    )
    other = [r for r in rows if r["metric"] != gap["metric"]]
    assert all(
        all(
            not v
            for k, v in r.items()
            if k.endswith(("yours (closest, window frames, margin)", "tool default verdict"))
        )
        for r in other
    )  # no line, nothing to compare


# ================================================================================================
# B: the fall rule on the Rules page and in the physics views
@pytest.fixture(scope="module")
def custom_blocks(tmp_path_factory):
    """Physics blocks made with the reader's own rule (pelvis 0.95 m for 0.05 s: the fall is from
    the first state), as `evalkit report --thresholds` writes them."""
    tmp = tmp_path_factory.mktemp("cphys")
    d = write_fixture(tmp)
    ref = convert_reference(
        d / "reference.json", d / MODEL, d / "import", MINI_CFG, clip_id="999", method="ib_gmr"
    )
    f = tmp / "t.yaml"
    f.write_text(
        yaml.safe_dump(
            {
                "thresholds_version": 1,
                "fall_rule": "custom",
                "values": {"fall.custom.pelvis_z_m": 0.95, "fall.custom.min_duration_s": 0.05},
            }
        )
    )
    s = TH.ThresholdSettings.load(f)
    return {
        c: json.loads(
            json.dumps(
                IP.physics_block(
                    ref,
                    write_outcome(tmp / c, d),
                    d / MODEL,
                    MINI_CFG,
                    load_scenario("handshake"),
                    kin_result(),
                    s,
                )
            )
        )
        for c in ("pd", "yahmp")
    }


@needs_node
def test_the_fall_rule_card_offers_the_three_rules_and_says_the_report_matches_the_default(
    tmp_path, page_report, blocks
):  # noqa: F811
    res = run(tmp_path, page_report, demo(blocks, ["gmr:kinematic"]), STEPS)
    t = res["snaps"][-1]["rootText"]
    for s in (
        "Fall rule (physics runs)",
        "Rule A (default): InteractionBench's, pelvis below 0.45 m for 0.2 s",
        "Rule C: the PDF's (3.4), height error above 0.25 m or rotation above 0.8 rad",
        "My own rule",
        "The numbers on this page were made with the rule you picked.",
        "In this report: first fall 0.1 s by rule A; by the default rule A: 0.1 s.",
    ):
        assert s in t, s
    assert "rule_a.pelvis_z_m 0.45 m" in t and "reported" in t and "needs a rerun" not in t


@needs_node
def test_picking_a_rule_updates_live_what_it_can_and_says_what_needs_a_rerun(
    tmp_path, page_report, blocks
):  # noqa: F811
    acts = [
        *STEPS,
        {"button": "My own rule"},
        {"input": "Pelvis height (m)", "value": "0.5"},
        {"input": "Minimum time below it (s)", "value": "0.1"},
        {"input": "Floor-contact force (N), optional", "value": "5"},
    ]
    res = run(tmp_path, page_report, demo(blocks, ["gmr:kinematic"]), acts)
    s = [x["rootText"] for x in res["snaps"]]
    assert (
        "pelvis height must be a number above 0 m" in s[5]
        and "minimum time below it must be a number above 0 s" in s[5]
    )  # an empty custom rule is refused, with the reason
    assert (
        "pelvis height 0.5 m" in s[6]
        and "minimum time 0.1 s" in s[7]
        and "floor-contact force 5 N" in s[8]
        and "your value" in s[8]
        and "guess" in s[8]
    )
    assert "pelvis height must be a number above 0 m" not in s[8]
    assert (
        "needs a rerun" in s[8]
        and "Updated live: your choice, its numbers, the basis chips and the exported file." in s[8]
    )
    assert (
        "Needs a rerun: the fall time, the AFTER A FALL marks and every number computed before or after the fall (whole-clip numbers do not change)."  # noqa: E501 (retained literal/expectation)
        in s[8]
    )
    assert "evalkit report ... --thresholds thresholds_handshake.yaml" in s[8]
    assert (
        "In this report: first fall 0.1 s by rule A" in s[8]
    )  # the numbers on the page are still the report's


@needs_node
def test_the_export_writes_the_thresholds_file_only_for_a_rule_that_is_not_the_default_and_evalkit_loads_it(  # noqa: E501 (retained literal/expectation)
    tmp_path, page_report, blocks
):  # noqa: F811
    own = [
        *STEPS,
        {"button": "My own rule"},
        {"input": "Pelvis height (m)", "value": "0.5"},
        {"input": "Minimum time below it (s)", "value": "0.1"},
        {"input": "Floor-contact force (N), optional", "value": "5"},
        {"button": "Export scenario and rules"},
    ]
    res = run(tmp_path, page_report, demo(blocks, ["gmr:kinematic"]), own)
    assert "thresholds_handshake.yaml" in res["downloads"]
    f = tmp_path / "from_page.yaml"
    f.write_text(res["blobs"][res["downloads"].index("thresholds_handshake.yaml")])
    r = TH.ThresholdSettings.load(f).fall_rule()
    assert (r.rule, r.pelvis_z_m, r.min_duration_s, r.torso_force_n, r.is_default) == (
        "custom",
        0.5,
        0.1,
        5.0,
        False,
    )
    e = TH.ThresholdSettings.load(f).entry("fall.custom.pelvis_z_m")
    assert (
        e["basis"] == "guess"
        and "set by the user on the Rules page" in e["basis_source"]
        and e["origin"]["file"] == "from_page.yaml"
    )
    c = run(
        tmp_path,
        page_report,
        demo(blocks, ["gmr:kinematic"]),
        [
            *STEPS,
            {
                "button": "Rule C: the PDF's (3.4), height error above 0.25 m or rotation above 0.8 rad"  # noqa: E501 (retained literal/expectation)
            },
            {"button": "Export scenario and rules"},
        ],
    )
    cf = tmp_path / "c.yaml"
    cf.write_text(c["blobs"][c["downloads"].index("thresholds_handshake.yaml")])
    assert (
        TH.ThresholdSettings.load(cf).fall_rule().rule == "C"
        and yaml.safe_load(cf.read_text())["fall_rule"] == "C"
    )
    default = run(
        tmp_path,
        page_report,
        demo(blocks, ["gmr:kinematic"]),
        [*STEPS, {"button": "Export scenario and rules"}],
    )
    assert "thresholds_handshake.yaml" not in default["downloads"]  # the default rule needs no file


@needs_node
def test_the_physics_card_shows_the_rule_in_force_and_the_default_rules_fall_time_beside_it(
    tmp_path, page_report, custom_blocks
):
    res = run(tmp_path, page_report, demo(custom_blocks, ["gmr:pd"]), [{"hash": "#viewer"}])
    t = res["snaps"][0]["rootText"]
    assert (
        "Fall rule in force: your rule: pelvis below 0.95 m for at least 0.05 s" in t
        and "(your rule)" in t
    )
    assert (
        "first fall by the default rule A: 0.1 s = frame 3; the numbers on this card use your rule"
        in t
    )
    assert (
        "custom.pelvis_z_m 0.95 m" in t
        and "custom.min_duration_s 0.05 s" in t
        and "guess" in t
        and "your value" in t
    )


@needs_node
def test_a_report_made_with_your_rule_is_marked_as_needing_a_rerun_when_the_page_choice_differs(
    tmp_path, page_report, custom_blocks
):
    same = [
        *STEPS,
        {"button": "My own rule"},
        {"input": "Pelvis height (m)", "value": "0.95"},
        {"input": "Minimum time below it (s)", "value": "0.05"},
    ]
    res = run(tmp_path, page_report, demo(custom_blocks, ["gmr:pd"]), same)
    s = [x["rootText"] for x in res["snaps"]]
    assert (
        "needs a rerun" in s[5]
        and "The numbers on this page were made with a different rule." in s[5]
    )  # the page still says rule A is picked: the report used custom
    assert (
        "The numbers on this page were made with the rule you picked." in s[7]
        and "needs a rerun" not in s[7]
    )  # picking the same numbers as the report: no rerun needed


@needs_node
def test_the_physics_export_shows_the_rule_in_force_and_the_default_rule_row(
    tmp_path, page_report, custom_blocks
):
    res = run(tmp_path, page_report, demo(custom_blocks, ["gmr:pd", "gmr:yahmp"]), EXPORT)
    rows = rows_of(res["blobs"][-1])
    first = {(r["controller"], r["metric"]): r for r in rows}
    f = first[("pd", "First fall (either robot)")]
    assert (
        f["value"] == "0"
        and f["threshold"]
        == "fall.rule=custom; fall.custom.pelvis_z_m=0.95 m; fall.custom.min_duration_s=0.05 s"
    )
    assert (
        f["threshold_basis"] == "guess; guess; guess"
        and f["threshold_origin"] == "user; user; user"
    )
    d = first[("pd", "First fall by the default rule A")]
    assert (
        d["value"] == "0.1"
        and d["threshold"] == "fall.rule_a.pelvis_z_m=0.45 m; fall.rule_a.min_duration_s=0.2 s"
        and "rule: pelvis below 0.45 m for at least 0.2 s" in d["note"]
    )
    assert first[("pd", "Robot 1 falls at")]["threshold"] == f["threshold"]


@needs_node
def test_the_default_physics_export_has_no_default_rule_row(tmp_path, page_report, blocks):  # noqa: F811
    rows = rows_of(run(tmp_path, page_report, demo(blocks, ["gmr:pd"]), EXPORT)["blobs"][-1])
    assert not any(
        r["metric"] == "First fall by the default rule A" for r in rows
    )  # the rule in force is the default: one first-fall row


# ================================================================================================
# the file the page writes and the file evalkit reads, the same
@needs_node
def test_js_and_python_agree_on_the_fall_rule_file(tmp_path):
    cases = [
        {"rule": "A", "pelvis": "", "min": "", "force": ""},
        {"rule": "C", "pelvis": "", "min": "", "force": ""},
        {"rule": "custom", "pelvis": "0.5", "min": "0.1", "force": ""},
        {"rule": "custom", "pelvis": "0.5", "min": "0.1", "force": "5"},
        {"rule": "custom", "pelvis": "", "min": "0.1", "force": ""},
        {"rule": "custom", "pelvis": "0", "min": "0.1", "force": ""},
        {"rule": "custom", "pelvis": "0.5", "min": "0", "force": ""},
        {"rule": "custom", "pelvis": "0.5", "min": "0.1", "force": "-1"},
        {"rule": "custom", "pelvis": "0.5", "min": "0.1", "force": "0"},
    ]
    js = r"""
const C = require(process.argv[1]), cases = JSON.parse(require('fs').readFileSync(0, 'utf8'));
console.log(JSON.stringify(cases.map((f) => [C.fallErrors(f), C.thresholdsFileText(f, 'handshake')])));
"""  # noqa: E501 (retained literal/expectation)
    o = subprocess.run(
        ["node", "-e", js, str(WEB / "js" / "41_scenario.js")],
        input=json.dumps(cases),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert o.returncode == 0, o.stderr
    for f, (errs, text) in zip(cases, json.loads(o.stdout), strict=False):
        if f["rule"] == "A":
            assert errs == [] and text is None  # the default needs no file
            continue
        p = tmp_path / "x.yaml"
        if errs:
            assert text is None
            doc = {
                "fall_rule": "custom",
                "values": {
                    k: float(v)
                    for k, v in (
                        ("fall.custom.pelvis_z_m", f["pelvis"] or "nan"),
                        ("fall.custom.min_duration_s", f["min"] or "nan"),
                        ("fall.custom.torso_force_n", f["force"] or "0"),
                    )
                },
            }
            p.write_text(yaml.safe_dump(doc))
            with pytest.raises(ValueError):  # evalkit refuses what the page calls an error
                TH.ThresholdSettings.load(p)
        else:
            p.write_text(text)
            r = TH.ThresholdSettings.load(p).fall_rule()
            assert r.rule == f["rule"] and (
                f["rule"] == "C"
                or (r.pelvis_z_m, r.min_duration_s) == (float(f["pelvis"]), float(f["min"]))
            )
            assert r.torso_force_n == (float(f["force"]) if f["force"] != "" else None)
