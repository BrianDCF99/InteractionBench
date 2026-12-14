"""Passing targets from stored frame curves: evalkit.rules, the page's rules_core.js and an
independent calculation in this file agree on generated and boundary cases.

Synthetic fixtures only. The independent calculation below is written from the documented
contract (docs/evaluator/WINDOW_SHARE.md), not from either implementation: a curve must give a
complete, ordered, in-range window of finite numbers or it is unavailable; a target includes
equality; a share is the exact fraction of window frames meeting the target; a hard limit fails on
a value strictly past it, checked on the worst window frame when a valid curve exists and on the
whole-clip number otherwise.
"""

import copy
import json
import math
import random
import shutil
import subprocess
from fractions import Fraction

import pytest
from evaluator_paths import PKG
from test_summary import _run

from evalkit import rules as R
from evalkit import summary as S

CORE = PKG / "web" / "rules_core.js"
GAP = "hand_gap_wrist_rr_handshake"
needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
STATES = {"met": "meets target", "not met": "does not meet target"}


def _table():
    records = [
        _run("gmr", 0.294, 10.2, 14.3, success=False),
        _run("omni", 0.154, 0.0, 0.0665, awd=0.0991),
    ]
    return S.build(records)[0]


def _gap_cells(table):
    return R.metric_rows(table)[GAP]["cells"]


def _is_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _window_frames(curve):
    """[(frame, value)] for a complete valid window, or None (unavailable)."""
    if not isinstance(curve, dict):
        return None
    values, windows = curve.get("values"), curve.get("windows")
    if type(values) is not list or type(windows) is not list:
        return None
    if not all(_is_number(v) for v in values):
        return None
    spans = []
    for window in windows:
        if type(window) is not list or len(window) != 2:
            return None
        if not all(_is_number(x) and float(x).is_integer() for x in window):
            return None
        start, end = int(window[0]), int(window[1])
        if start < (spans[-1][1] if spans else 0) or end < start or end > len(values):
            return None
        spans.append((start, end))
    return [(frame, values[frame]) for start, end in spans for frame in range(start, end)]


def _expected(rule, cell, curves, column):
    """One passing target as the export writes it, computed independently."""
    target = rule["value"]["value"]
    at_most = rule["must_be"] == "at_most"
    expected = {
        "id": rule["id"],
        "metric": rule["metric"],
        "must_be": rule["must_be"],
        "target": target,
        "unit": rule["value"]["unit"],
        "hard_limit": rule["hard_limit"]["value"] if "hard_limit" in rule else None,
        "state": "not evaluated",
        "value": None,
        "worst_frame": None,
        "worst_value": None,
    }
    share = rule.get("share_of_window")
    if share is not None:
        expected.update(share_of_window=dict(share), value_unit="percent")
    whole = cell.get("value")
    if cell.get("status") != "ok" or isinstance(whole, bool) or not isinstance(whole, (int, float)):
        return expected
    frames = None
    if isinstance(curves, dict) and curves.get("metric") == rule["metric"]:
        candidates = curves.get("candidates")
        if isinstance(candidates, dict):
            frames = _window_frames(candidates.get(column))
    meets = (lambda v: v <= target) if at_most else (lambda v: v >= target)
    if share is not None:
        if not frames:
            return expected
        hits = sum(meets(v) for _, v in frames)
        exact = Fraction(100 * hits, len(frames))
        # the share is the decimal written in the rules file (as the scenario share rule reads it)
        required = Fraction(str(share["value"]))
        expected["state"] = STATES["met" if exact >= required else "not met"]
        expected["value"] = 100 * hits / len(frames)
        assert math.isclose(expected["value"], float(exact), rel_tol=0, abs_tol=1e-12)
    else:
        expected["state"] = STATES["met" if meets(whole) else "not met"]
        expected["value"] = whole
    if frames:
        worst_frame, worst_value = frames[0]
        for frame, value in frames[1:]:
            if (value > worst_value) if at_most else (value < worst_value):
                worst_frame, worst_value = frame, value
        expected.update(worst_frame=worst_frame, worst_value=worst_value)
    if "hard_limit" in rule:
        limit = rule["hard_limit"]["value"]
        probe = expected["worst_value"] if frames else whole
        if (probe > limit) if at_most else (probe < limit):
            expected.update(state="fails", value=probe)
            if share is not None:
                expected["value_unit"] = rule["value"]["unit"]
    return expected


def _expected_verdicts(document, table):
    curves = table.get("curves")
    rows = R.metric_rows(table)
    output = []
    for index, column in enumerate(table["columns"]):
        targets = []
        for rule in document["rules"]:
            row = rows.get(rule["metric"])
            cell = row["cells"][index] if row is not None else {"status": "absent"}
            targets.append(_expected(rule, cell, curves, column))
        counts = {
            key: sum(t["state"] == state for t in targets)
            for key, state in (
                ("meets_target", "meets target"),
                ("does_not_meet_target", "does not meet target"),
                ("fails", "fails"),
                ("not_evaluated", "not evaluated"),
            )
        }
        output.append({"column": column, "targets": targets, "counts": counts})
    return output


VALUES = [0, 5, 10, 19.999, 20, 20, 20.001, 25, 30, 40, 80, 100]


def _curve(rng, kind):
    n = rng.randint(0, 10)
    values = [rng.choice(VALUES) for _ in range(n)]
    cuts = sorted(rng.sample(range(n + 1), k=min(n + 1, rng.choice([0, 2, 2, 4, 4]))))
    windows = [[cuts[i], cuts[i + 1]] for i in range(0, len(cuts) - 1, 2)]
    if rng.random() < 0.2 and len(windows) >= 2:
        windows[1][0] = windows[0][1]  # adjacent windows are valid
    curve = {"values": values, "windows": windows}
    if kind == "past_end":
        curve["windows"] = [[0, n + 1]]
    elif kind == "null" and n:
        curve["values"][rng.randrange(n)] = None
    elif kind == "bool" and n:
        curve["values"][rng.randrange(n)] = True
    elif kind == "text" and n:
        curve["values"][rng.randrange(n)] = "12"
    elif kind == "overlap" and n >= 3:
        curve["windows"] = [[0, 2], [1, n]]
    elif kind == "reversed" and n >= 2:
        curve["windows"] = [[2, 1]]
    elif kind == "negative":
        curve["windows"] = [[-1, n]]
    elif kind == "fractional" and n:
        curve["windows"] = [[0.5, n]]
    elif kind == "boolean_window" and n:
        curve["windows"] = [[False, n]]
    elif kind == "not_pair" and n:
        curve["windows"] = [[0, 1, 2]]
    elif kind == "no_values":
        del curve["values"]
    elif kind == "empty_window":
        curve["windows"] = [[0, 0]] if n else []
    return curve


KINDS = ["valid"] * 8 + [
    "past_end",
    "null",
    "bool",
    "text",
    "overlap",
    "reversed",
    "negative",
    "fractional",
    "boolean_window",
    "not_pair",
    "no_values",
    "empty_window",
    "missing",
]


def _rule(rng):
    must = rng.choice(["at_most", "at_least"])
    target = rng.choice([10, 20, 25, 30])
    rule = {
        "id": "r",
        "metric": GAP,
        "must_be": must,
        "value": {"value": target, "unit": "cm", "source": "guess"},
    }
    if rng.random() < 0.6:
        share = rng.choice([25, 50, 70, 75, 100, 33.3, 66.66666666666667])
        rule["share_of_window"] = {"value": share, "unit": "percent", "source": "guess"}
    if rng.random() < 0.6:
        offset = rng.choice([0, 5, 20, 60, 80])
        limit = target + offset if must == "at_most" else target - offset
        rule["hard_limit"] = {"value": limit, "unit": "cm", "source": "guess"}
    return rule


def _generated_cases(count=600, seed=20261213):
    rng = random.Random(seed)
    base = _table()
    cases = []
    for _ in range(count):
        table = copy.deepcopy(base)
        candidates = {}
        for column in table["columns"]:
            kind = rng.choice(KINDS)
            if kind != "missing":
                candidates[column] = _curve(rng, kind)
        metric = GAP if rng.random() > 0.08 else "hand_gap_wrist_min4_hug"
        table["curves"] = {"metric": metric, "candidates": candidates}
        if rng.random() < 0.1:
            del table["curves"]
        cells = _gap_cells(table)
        for cell in cells:
            roll = rng.random()
            if roll < 0.05:
                cell.update(status="not_run", value=None, reason="not run here")
            elif roll < 0.08:
                cell.update(status="ok", value=None)
            elif roll < 0.1:
                cell.update(status="ok", value=True)
        document = {"rules_version": 1, "interaction_type": "handshake", "rules": [_rule(rng)]}
        if rng.random() < 0.25:
            second = _rule(rng)
            second["id"] = "second"
            document["rules"].append(second)
        cases.append({"doc": R.validate(document, [table]), "table": table})
    return cases


def _boundary_cases():
    """Hand-picked edges: equality with the target, the share and the hard limit; tied worst
    frames; adjacent and empty windows; frames outside every window."""
    base = _table()

    def case(curves, *rules):
        table = copy.deepcopy(base)
        table["curves"] = {"metric": GAP, "candidates": curves}
        document = {"rules_version": 1, "interaction_type": "handshake", "rules": list(rules)}
        return {"doc": R.validate(document, [table]), "table": table}

    def rule(rid, must, target, **extra):
        return {
            "id": rid,
            "metric": GAP,
            "must_be": must,
            "value": {"value": target, "unit": "cm", "source": "guess"},
            **{k: {"value": v, "unit": u, "source": "guess"} for k, (v, u) in extra.items()},
        }

    half = {"share_of_window": (50, "percent")}
    return [
        # 2 of 4 frames equal the target exactly: 50% meets a 50% share, the cell is met
        case(
            {
                "gmr": {"values": [20, 30, 20, 30], "windows": [[0, 4]]},
                "omni": {"values": [20, 30, 20, 30], "windows": [[0, 2], [2, 4]]},
            },
            rule("eq", "at_most", 20, **half),
            rule("eq_least", "at_least", 30, **half),
        ),
        # a share one frame short of the requirement
        case(
            {
                "gmr": {"values": [10, 30, 30], "windows": [[0, 3]]},
                "omni": {"values": [10, 10, 30], "windows": [[0, 3]]},
            },
            rule("short", "at_most", 20, share_of_window=(66.66666666666667, "percent")),
        ),
        # the worst value equals the hard limit: not past it; tied worst frames keep the first
        case(
            {
                "gmr": {"values": [5, 80, 80, 5], "windows": [[0, 4]]},
                "omni": {"values": [5, 80.0001, 80, 5], "windows": [[0, 4]]},
            },
            rule("limit", "at_most", 20, hard_limit=(80, "cm")),
            rule("limit_share", "at_most", 20, hard_limit=(80, "cm"), **half),
        ),
        # frames outside the windows are ignored, even when they hold the extreme values
        case(
            {
                "gmr": {"values": [999, 10, 10, 999], "windows": [[1, 3]]},
                "omni": {"values": [-999, 30, 30, -999], "windows": [[1, 3]]},
            },
            rule("inside", "at_most", 20, hard_limit=(100, "cm"), share_of_window=(100, "percent")),
            rule("inside_least", "at_least", 20, hard_limit=(0, "cm")),
        ),
        # empty windows: a share is unavailable, a whole-clip target keeps its whole-clip value
        case(
            {
                "gmr": {"values": [10, 10], "windows": []},
                "omni": {"values": [10, 10], "windows": [[1, 1]]},
            },
            rule("empty_share", "at_most", 20, **half),
            rule("empty_whole", "at_most", 20, hard_limit=(30, "cm")),
        ),
        # the documented example: 70% of 21 frames needs 15 (14 do not meet it)
        case(
            {
                "gmr": {"values": [10] * 14 + [30] * 7, "windows": [[0, 21]]},
                "omni": {"values": [10] * 15 + [30] * 6, "windows": [[0, 10], [10, 21]]},
            },
            rule("seventy", "at_most", 20, share_of_window=(70, "percent")),
        ),
        # decimal shares, not their binary approximations: 0.1% of 1000 frames is one frame
        case(
            {
                "gmr": {"values": [10] + [30] * 999, "windows": [[0, 1000]]},
                "omni": {"values": [30] * 1000, "windows": [[0, 1000]]},
            },
            rule("tenth", "at_most", 20, share_of_window=(0.1, "percent")),
        ),
    ]


def _run_js(function, cases):
    script = (
        "const C=require(process.argv[1]);const p=JSON.parse(require('fs').readFileSync(0));"
        f"console.log(JSON.stringify(p.map(x=>C.{function}(x.doc,x.table))));"
    )
    done = subprocess.run(
        ["node", "-e", script, str(CORE)],
        input=json.dumps(cases),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def test_python_passing_targets_match_the_independent_calculation():
    cases = _boundary_cases() + _generated_cases()
    mismatches = [
        i
        for i, c in enumerate(cases)
        if R.verdicts(c["doc"], c["table"]) != _expected_verdicts(c["doc"], c["table"])
    ]
    assert not mismatches, mismatches[:10]
    states = {
        t["state"]
        for c in cases
        for column in R.verdicts(c["doc"], c["table"])
        for t in column["targets"]
    }
    assert states == {"meets target", "does not meet target", "fails", "not evaluated"}


def _states(column):
    return [t["state"] for t in column["targets"]]


def test_boundary_cases_give_the_documented_verdicts():
    """Whole-clip gap values of the fixture: gmr 29.4 cm, omni 15.4 cm."""
    eq, short, limit, inside, empty, seventy, tenth = (
        R.verdicts(c["doc"], c["table"]) for c in _boundary_cases()
    )
    for column in eq:  # equality with the target counts; 50% meets a 50% share
        assert _states(column) == ["meets target", "meets target"]
        assert [t["value"] for t in column["targets"]] == [50, 50]
        assert {t["value_unit"] for t in column["targets"]} == {"percent"}
    # 1 of 3 and 2 of 3 frames: both below the written 66.66666666666667%
    assert _states(short[0]) == _states(short[1]) == ["does not meet target"]
    assert short[1]["targets"][0]["value"] == 100 * 2 / 3
    # gmr's worst frame equals the hard limit (not past it); omni's is past it at frame 1
    whole, share = limit[0]["targets"]
    assert _states(limit[0]) == ["does not meet target", "meets target"]
    assert (whole["worst_frame"], whole["worst_value"], whole["value"]) == (1, 80, 29.4)
    assert (share["value"], share["value_unit"], share["worst_frame"]) == (50, "percent", 1)
    failed_whole, failed_share = limit[1]["targets"]
    assert _states(limit[1]) == ["fails", "fails"]
    assert failed_whole["value"] == failed_share["value"] == 80.0001
    assert failed_share["value_unit"] == "cm" and failed_share["worst_frame"] == 1
    assert limit[1]["counts"] == {
        "meets_target": 0,
        "does_not_meet_target": 0,
        "fails": 2,
        "not_evaluated": 0,
    }
    # frames outside the windows hold the extremes and are ignored
    assert _states(inside[0]) == ["meets target", "meets target"]
    assert [t["worst_value"] for t in inside[0]["targets"]] == [10, 10]
    assert _states(inside[1]) == ["does not meet target", "does not meet target"]
    assert [t["worst_value"] for t in inside[1]["targets"]] == [30, 30]
    # empty windows: the share is unavailable; the whole-clip target keeps the whole-clip value
    for column, whole_state in zip(empty, ["does not meet target", "meets target"], strict=True):
        unavailable, whole = column["targets"]
        assert unavailable["state"] == "not evaluated" and unavailable["value"] is None
        assert unavailable["worst_frame"] is None and whole["worst_frame"] is None
        assert whole["state"] == whole_state
    assert _states(seventy[0]) == ["does not meet target"]
    assert _states(seventy[1]) == ["meets target"]
    assert _states(tenth[0]) == ["meets target"] and tenth[0]["targets"][0]["value"] == 0.1
    assert _states(tenth[1]) == ["does not meet target"]


@needs_node
def test_browser_core_matches_python_on_every_field_of_verdicts_and_cells():
    cases = _boundary_cases() + _generated_cases()
    python = [R.verdicts(c["doc"], c["table"]) for c in cases]
    browser = _run_js("verdicts", cases)
    mismatches = [i for i, (p, b) in enumerate(zip(python, browser, strict=True)) if p != b]
    assert not mismatches, (mismatches[:10], cases[mismatches[0]] if mismatches else None)
    python_cells = [R.evaluate(c["doc"], c["table"]) for c in cases]
    browser_cells = _run_js("evaluate", cases)
    mismatches = [
        i for i, (p, b) in enumerate(zip(python_cells, browser_cells, strict=True)) if p != b
    ]
    assert not mismatches, mismatches[:10]


@needs_node
def test_browser_series_reader_is_the_one_both_verdicts_and_closeness_use():
    """The page's window reader is exported for its closeness readout; it accepts exactly the
    curves the independent reader accepts."""
    rng = random.Random(5)
    curves = [_curve(rng, kind) for kind in KINDS * 20 if kind != "missing"]
    tables = [
        {"curves": {"metric": GAP, "candidates": {"gmr": curve}}, "columns": ["gmr"]}
        for curve in curves
    ]
    script = (
        "const C=require(process.argv[1]);const p=JSON.parse(require('fs').readFileSync(0));"
        "console.log(JSON.stringify(p.map(t=>C.windowSeries(t,'gmr',"
        + json.dumps(GAP)
        + ")!==null)));"
    )
    done = subprocess.run(
        ["node", "-e", script, str(CORE)],
        input=json.dumps(tables),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout) == [_window_frames(c) is not None for c in curves]
