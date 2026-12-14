"""User-defined pass/fail rules over values already stored in report.json (`evalkit summary --rules
FILE`). Read-only.

The tool gives no verdict of its own: a rule is met, not met, or not evaluated, and a candidate
gets "rules met N of M"
(M counts only evaluated rules). A cell that is n/a, not_run or ran is NEVER counted as met or not
met. The success row of
the report is not a rule metric: it stays a built-in v1 row, listed apart.
Rules file v1 (YAML or JSON): rules_version, interaction_type, rules[] of {id, metric, must_be,
value{value, unit, source}}
and an optional share_of_window{value, unit, source} (hand gap only; needs the per-frame curve,
which report.json does not hold: pass the evaluation's gap_curves.json, see attach_curves;
without a complete valid curve the share stays not evaluated).
evalkit/web/rules_core.js mirrors this module for the page; tests/test_rules.py runs both on the
same cases.
"""

from __future__ import annotations

import math
import re
import textwrap
from decimal import Decimal
from fractions import Fraction

import yaml

RULES_VERSION = 1
MUST_BE = ("at_most", "at_least")
SOURCES = ("guess", "model_guess", "reported", "observed", "calibrated")
SHARE_METRICS = ("hand_gap_wrist_rr_handshake",)  # the only metric with an exported per-frame curve
SHARE_UNIT = "percent"
TOP_KEYS = ("rules_version", "interaction_type", "rules")
RULE_KEYS = ("id", "metric", "must_be", "value", "share_of_window", "hard_limit")
VALUE_KEYS = ("value", "unit", "source")
NAME_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
SYMBOL = {"at_most": "<=", "at_least": ">="}
WORDS = {"at_most": "at most", "at_least": "at least"}


class RulesError(ValueError):
    def __init__(self, errors):
        self.errors = list(errors)
        super().__init__("; ".join(self.errors))


def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def metric_rows(table) -> dict:
    """key -> row for the rows a rule may name: every row except the built-in success group."""
    return {r["key"]: r for g in table["groups"] if g["group"] != "success" for r in g["rows"]}


def load_text(text) -> dict:
    try:
        doc = yaml.safe_load(text)
    except yaml.YAMLError as e:
        raise RulesError(
            [
                "file: not valid YAML or JSON "
                f"({str(e).splitlines()[0] if str(e) else 'parse error'})"
            ]
        ) from e
    return doc


def _value_block(v, path, errs):
    if not isinstance(v, dict):
        errs.append(f"{path}: must be a mapping with value, unit, source")
        return None
    for k in v:
        if k not in VALUE_KEYS:
            errs.append(f"{path}.{k}: unknown key")
    for k in VALUE_KEYS:
        if k not in v:
            errs.append(f"{path}.{k}: missing")
    if "value" in v and not _num(v["value"]):
        errs.append(f"{path}.value: must be a finite number")
    if "unit" in v and not isinstance(v["unit"], str):
        errs.append(f"{path}.unit: must be text")
    if "source" in v and v["source"] not in SOURCES:
        errs.append(f"{path}.source: must be one of {', '.join(SOURCES)}")
    return v


def validate(doc, tables) -> dict:
    """The rules document, or RulesError listing every problem with its key path. `tables` are
    summary.build() tables."""
    errs = []
    if not isinstance(doc, dict):
        raise RulesError(["file: top level must be a mapping"])
    for k in doc:
        if k not in TOP_KEYS:
            errs.append(f"{k}: unknown key")
    if doc.get("rules_version") != RULES_VERSION or isinstance(doc.get("rules_version"), bool):
        errs.append(f"rules_version: must be {RULES_VERSION}")
    itype = doc.get("interaction_type")
    if not isinstance(itype, str) or not itype:
        errs.append("interaction_type: must be text such as handshake")
    rules = doc.get("rules")
    if not isinstance(rules, list):
        errs.append("rules: must be a list")
        rules = []
    same = [t for t in tables if (t.get("header") or {}).get("scenario") == itype]
    if isinstance(itype, str) and itype and not same:
        found = sorted({(t.get("header") or {}).get("scenario") for t in tables} - {None})
        errs.append(
            f"interaction_type: no clip of type {itype} in these reports "
            f"(found: {', '.join(found) or 'none'})"
        )
    keys = {}
    for t in same:
        for k, r in metric_rows(t).items():
            keys.setdefault(k, set()).add(r["unit"])
    seen = set()
    for i, r in enumerate(rules):
        p = f"rules[{i}]"
        if not isinstance(r, dict):
            errs.append(f"{p}: must be a mapping")
            continue
        for k in r:
            if k not in RULE_KEYS:
                errs.append(f"{p}.{k}: unknown key")
        rid = r.get("id")
        if not isinstance(rid, str) or not NAME_RE.match(rid):
            errs.append(f"{p}.id: must be letters, digits, _ . - only")
        elif rid in seen:
            errs.append(f"{p}.id: duplicate id {rid}")
        else:
            seen.add(rid)
        if r.get("must_be") not in MUST_BE:
            errs.append(f"{p}.must_be: must be one of {', '.join(MUST_BE)}")
        v = (
            _value_block(r.get("value"), f"{p}.value", errs)
            if "value" in r
            else (errs.append(f"{p}.value: missing") or None)
        )
        m = r.get("metric")
        if not isinstance(m, str) or not m:
            errs.append(f"{p}.metric: missing")
        elif same and m not in keys:
            errs.append(f"{p}.metric: {m} is not a metric in the data")
        elif (
            same
            and isinstance(v, dict)
            and isinstance(v.get("unit"), str)
            and v["unit"] not in keys[m]
        ):
            errs.append(
                f"{p}.value.unit: {v['unit']!r} differs from the unit of {m} in "
                f"the data ({', '.join(repr(u) for u in sorted(keys[m]))})"
            )
        if (
            "hard_limit" in r
            # the automatic-fail value: same unit as the target, and PAST it (above for at_most,
            # below
            # for at_least)
        ):
            hl = _value_block(r["hard_limit"], f"{p}.hard_limit", errs)
            if (
                isinstance(hl, dict)
                and isinstance(v, dict)
                and isinstance(hl.get("value"), (int, float))
                and isinstance(v.get("value"), (int, float))
            ):
                if hl.get("unit") != v.get("unit"):
                    errs.append(
                        f"{p}.hard_limit.unit: must equal the "
                        f"unit of the target ({v.get('unit')!r})"
                    )
                if (
                    (hl["value"] < v["value"])
                    if r.get("must_be") == "at_most"
                    else (hl["value"] > v["value"])
                ):
                    errs.append(
                        f"{p}.hard_limit.value: must be "
                        f"{'at least' if r.get('must_be') == 'at_most' else 'at most'} "
                        "the target (past it the clip fails)"
                    )
        if "share_of_window" in r:
            s = _value_block(r["share_of_window"], f"{p}.share_of_window", errs)
            if isinstance(s, dict):
                if s.get("unit") != SHARE_UNIT:
                    errs.append(f"{p}.share_of_window.unit: must be {SHARE_UNIT}")
                if _num(s.get("value")) and not 0 < s["value"] <= 100:
                    errs.append(f"{p}.share_of_window.value: must be above 0 and at most 100")
            if isinstance(m, str) and m not in SHARE_METRICS:
                errs.append(
                    f"{p}.share_of_window: only offered for "
                    f"{', '.join(SHARE_METRICS)} (the only metric with a per-frame curve)"
                )
    if errs:
        raise RulesError(errs)
    return doc


def _window_values(table, candidate, metric):
    """A complete, valid native-frame window, or None for missing/malformed coverage."""
    curves = table.get("curves")
    if not isinstance(curves, dict) or curves.get("metric") != metric:
        return None
    candidates = curves.get("candidates")
    curve = candidates.get(candidate) if isinstance(candidates, dict) else None
    if not isinstance(curve, dict):
        return None
    values, windows = curve.get("values"), curve.get("windows")
    if not isinstance(values, list) or not isinstance(windows, list):
        return None
    if any(
        isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
        for v in values
    ):
        return None
    output, previous = [], 0
    for window in windows:
        if (
            not isinstance(window, (list, tuple))
            or len(window) != 2
            or any(
                isinstance(v, bool)
                or not isinstance(v, (int, float))
                or not math.isfinite(v)
                or int(v) != v
                for v in window
            )
        ):
            return None
        start, end = map(int, window)
        if start < previous or end < start or end > len(values):
            return None
        output.extend((frame, values[frame]) for frame in range(start, end))
        previous = end
    return output


def share_met(hits: int, frames: int, share) -> bool:
    """hits / frames is at least `share` percent, reading `share` as the decimal written in the
    rules file (as the scenario share rule does), so no floating-point rounding decides a frame
    count: 2 of 3 frames do not meet 66.66666666666667%, and 1 of 1000 frames meets 0.1%.
    rules_core.js `shareMet` is the same comparison."""
    return Fraction(100 * hits, frames) >= Fraction(str(share))


def _unavailable_share(column) -> str:
    return (
        f"share of window needs a complete valid per-frame curve for {column}; "
        "report.json alone does not hold it"
    )


def evaluate(doc, table) -> dict:
    """{'columns', 'rows': [{'rule', 'cells': [{'status': met|not met|fails|not evaluated,
    'value', 'reason', 'share'?, 'worst_frame'?, 'worst_value'?, 'limit'?}]}],
    'counts': [{'met', 'evaluated', 'not_evaluated', 'fails'?}]}

    A target is met when its value equals it. A share target counts window frames of the
    column's complete, valid stored curve (`_window_values`); a missing or incomplete curve leaves
    it not evaluated. The worst window frame comes from that same curve, and a hard limit fails
    on a value strictly past it: the worst frame when the curve is valid, otherwise the
    whole-clip number. rules_core.js `evaluate` is the same, field for field."""
    rows = metric_rows(table)
    with_limit = any(
        "hard_limit" in r for r in doc["rules"]
    )  # counts gets a `fails` key only then, so the older shape is unchanged
    out_rows, counts = (
        [],
        [
            dict(met=0, evaluated=0, not_evaluated=0, **({"fails": 0} if with_limit else {}))
            for _ in table["columns"]
        ],
    )
    for rule in doc["rules"]:
        row = rows.get(rule["metric"])
        cells = []
        for i in range(len(table["columns"])):
            if row is None:
                c = {
                    "status": "not evaluated",
                    "value": None,
                    "reason": f"{rule['metric']} is not in this report",
                }
            else:
                cell = row["cells"][i]
                value = cell["value"]
                if (
                    cell["status"] != "ok"
                    or isinstance(value, bool)
                    or not isinstance(value, (int, float))
                ):
                    why = cell.get("reason") or "no value computed"
                    c = {
                        "status": "not evaluated",
                        "value": None,
                        "reason": {"na": "n/a: ", "not_run": "not run: ", "ran": ""}.get(
                            cell["status"], ""
                        )
                        + why,
                    }
                elif "share_of_window" in rule:
                    series = _window_values(table, table["columns"][i], rule["metric"])
                    if series:
                        limit = rule["value"]["value"]
                        hits = sum(
                            value <= limit if rule["must_be"] == "at_most" else value >= limit
                            for _, value in series
                        )
                        met = share_met(hits, len(series), rule["share_of_window"]["value"])
                        c = {
                            "status": "met" if met else "not met",
                            "value": 100 * hits / len(series),
                            "reason": "",
                            "share": True,
                        }
                    else:
                        c = {
                            "status": "not evaluated",
                            "value": None,
                            "reason": _unavailable_share(table["columns"][i]),
                        }
                else:
                    lim = rule["value"]["value"]
                    ok = value <= lim if rule["must_be"] == "at_most" else value >= lim
                    c = {"status": "met" if ok else "not met", "value": value, "reason": ""}
            if c["status"] != "not evaluated":
                series = _window_values(table, table["columns"][i], rule["metric"])
                if series:
                    choose = max if rule["must_be"] == "at_most" else min
                    frame, worst = choose(series, key=lambda item: item[1])
                    c.update(worst_frame=frame, worst_value=worst)
                if "hard_limit" in rule:
                    limit = rule["hard_limit"]["value"]
                    probe = c.get("worst_value", c["value"])
                    if probe > limit if rule["must_be"] == "at_most" else probe < limit:
                        c.update(status="fails", value=probe, limit=limit)
                        c.pop("share", None)  # the failing value is in metric units
            cells.append(c)
            k = counts[i]
            if c["status"] == "not evaluated":
                k["not_evaluated"] += 1
            else:
                k["evaluated"] += 1
                k["met"] += c["status"] == "met"
                if "fails" in k:
                    k["fails"] += c["status"] == "fails"
        out_rows.append({"rule": rule, "cells": cells})
    return {
        "clip_id": table["clip_id"],
        "columns": table["columns"],
        "rows": out_rows,
        "counts": counts,
    }


def attach_curves(tables, curves) -> None:
    """Attach exported native-frame curves by clip without changing input documents.

    All metadata and explicit physics candidates are kept. Missing candidates or
    incomplete windows stay unevaluated; this function never pads or rescales them.
    Duplicate clip documents are ambiguous and must be combined by their producer.
    """
    from copy import deepcopy

    from .schemas import check

    by_clip = {}
    for curve in curves:
        check(curve, "gap_curves", "gap_curves.json")
        clip = curve.get("clip_id")
        if isinstance(clip, bool) or not isinstance(clip, (str, int)) or not str(clip):
            raise ValueError("gap_curves.json: clip_id must identify a clip")
        if not isinstance(curve.get("metric"), str) or not curve["metric"]:
            raise ValueError("gap_curves.json: metric must be a metric key")
        if not isinstance(curve.get("candidates"), dict):
            raise ValueError("gap_curves.json: candidates must be an object")
        if str(clip) in by_clip:
            raise ValueError(f"gap_curves.json: duplicate curves for clip {clip}")
        by_clip[str(clip)] = curve
    for table in tables:
        curve = by_clip.get(str(table["clip_id"]))
        if curve is not None:
            table["curves"] = deepcopy(curve)


def evaluate_all(doc, tables) -> list:
    return [
        evaluate(doc, t)
        for t in tables
        if (t.get("header") or {}).get("scenario") == doc["interaction_type"]
    ]


def verdicts(doc, table) -> list:
    """Per-column passing targets, matching the browser's full-report export contract."""
    result = evaluate(doc, table)
    states = {
        "met": "meets target",
        "not met": "does not meet target",
        "fails": "fails",
        "not evaluated": "not evaluated",
    }
    output = []
    for index, column in enumerate(table["columns"]):
        targets = []
        for row in result["rows"]:
            rule, cell = row["rule"], row["cells"][index]
            value = rule["value"]
            target = {
                "id": rule["id"],
                "metric": rule["metric"],
                "must_be": rule["must_be"],
                "target": value["value"],
                "unit": value["unit"],
                "hard_limit": rule["hard_limit"]["value"] if "hard_limit" in rule else None,
                "state": states[cell["status"]],
                "value": cell.get("value"),
                "worst_frame": cell.get("worst_frame"),
                "worst_value": cell.get("worst_value"),
            }
            if "share_of_window" in rule:
                target.update(
                    share_of_window=dict(rule["share_of_window"]),
                    value_unit=value["unit"] if cell["status"] == "fails" else SHARE_UNIT,
                )
            targets.append(target)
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


def with_passing_targets(doc, records, tables) -> list:
    """The report.json records, each gaining only the new key `passing_targets` (`verdicts` of its
    column), as the page's Full results export writes them. A record gains it when its clip has a
    table of the rules' interaction type holding its column and the rules are not empty; every
    other record and every existing key is returned unchanged. Inputs are not modified."""
    output = []
    for record in records:
        table = next(
            (
                t
                for t in tables
                if str(t["clip_id"]) == str(record.get("clip_id"))
                and (t.get("header") or {}).get("scenario") == doc["interaction_type"]
                and record.get("variant") in t["columns"]
            ),
            None,
        )
        if table is None or not doc["rules"]:
            output.append(record)
            continue
        column = table["columns"].index(record["variant"])
        output.append({**record, "passing_targets": verdicts(doc, table)[column]})
    return output


def _cell_text(rule, cell) -> str:
    """met (75% of window) / not met (15.4 cm) / fails (100 cm at frame 3; hard limit 80 cm)."""
    unit = rule["value"]["unit"]

    def amount(x):
        return f"{x:.3g} {unit}".rstrip()

    if cell["status"] == "fails":
        where = f" at frame {cell['worst_frame']}" if "worst_frame" in cell else ""
        return f"fails ({amount(cell['value'])}{where}; hard limit {amount(cell['limit'])})"
    if cell.get("share"):
        return f"{cell['status']} ({cell['value']:.3g}% of window)"
    return f"{cell['status']} ({amount(cell['value'])})"


def rule_text(rule) -> str:
    v = rule["value"]
    s = (
        f"{rule['metric']} {WORDS[rule['must_be']]} {v['value']:g} {v['unit']}".rstrip()
        + f" [{v['source']}]"
    )
    if "hard_limit" in rule:
        s += (
            f"; fails past {rule['hard_limit']['value']:g} "
            f"{rule['hard_limit']['unit']} [{rule['hard_limit']['source']}]"
        )
    if "share_of_window" in rule:
        s += (
            f" for at least {rule['share_of_window']['value']:g}% of the "
            f"window [{rule['share_of_window']['source']}]"
        )
    return s


def count_text(k) -> str:
    return (
        f"rules met {k['met']} of {k['evaluated']}" + f" ({k['not_evaluated']} not evaluated)"
        if k["not_evaluated"]
        else f"rules met {k['met']} of {k['evaluated']}"
    )


def render(doc, results, skipped=(), width=88) -> str:
    L = [
        f"Rules: interaction type {doc['interaction_type']}, rules_version {doc['rules_version']}",
        "Your rules, evaluated over values stored in report.json. The "
        "tool gives no overall verdict.",
    ]
    for sk in skipped:
        L.append(f"skipped clip {sk['clip_id']} (scenario {sk['scenario']})")
    for res in results:
        cols = res["columns"]
        L += ["", f"clip {res['clip_id']}   " + "   ".join(cols)]
        for r in res["rows"]:
            L += textwrap.wrap(
                f"{r['rule']['id']}: " + rule_text(r["rule"]),
                width,
                initial_indent="  ",
                subsequent_indent="      ",
            )
            for col, c in zip(cols, r["cells"], strict=False):
                if c["status"] == "not evaluated":
                    L += textwrap.wrap(
                        f"{col}: not evaluated: {c['reason']}",
                        width,
                        initial_indent="      ",
                        subsequent_indent="        ",
                    )
                else:
                    L.append(f"      {col}: {_cell_text(r['rule'], c)}")
        L.append(
            "  "
            + "; ".join(
                f"{col}: {count_text(k)}" for col, k in zip(cols, res["counts"], strict=False)
            )
        )
    return "\n".join(L)


# ---- file text: the same block style the page exports
# --------------------------------------------------------------------------------------------------


def _num_text(x) -> str:
    """Plain decimal, never an exponent (YAML 1.1 reads 1e-05 as text)."""
    return str(int(x)) if float(x).is_integer() else format(Decimal(repr(float(x))), "f")


def _vtext(v) -> str:
    return "{{value: {}, unit: {}, source: {}}}".format(
        _num_text(v["value"]),
        v["unit"] if v["unit"] != "" else "''",
        v["source"],
    )


def dump(doc) -> str:
    L = [
        f"rules_version: {doc['rules_version']}",
        f"interaction_type: {doc['interaction_type']}",
        "rules:" if doc["rules"] else "rules: []",
    ]
    for r in doc["rules"]:
        L += [
            f"  - id: {r['id']}",
            f"    metric: {r['metric']}",
            f"    must_be: {r['must_be']}",
            f"    value: {_vtext(r['value'])}",
        ]
        if "hard_limit" in r:
            L.append(f"    hard_limit: {_vtext(r['hard_limit'])}")
        if "share_of_window" in r:
            L.append(f"    share_of_window: {_vtext(r['share_of_window'])}")
    return "\n".join(L) + "\n"
