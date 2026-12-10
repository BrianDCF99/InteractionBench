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
which report.json does not hold).
evalkit/web/rules_core.js mirrors this module for the page; tests/test_rules.py runs both on the
same cases.
"""

from __future__ import annotations

import math
import re
import textwrap
from decimal import Decimal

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


def evaluate(doc, table) -> dict:
    """{'columns', 'rows': [{'rule', 'cells': [{'status': met|not met|not evaluated, 'value',
    'reason'}]}], 'counts': [{'met', 'evaluated', 'not_evaluated'}]}"""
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
                if cell["status"] != "ok" or cell["value"] is None:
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
                    c = {
                        "status": "not evaluated",
                        "value": None,
                        "reason": "share of window needs the per-frame curve, which report.json "
                        "does not hold (the page has it)",
                    }
                else:
                    lim, v = rule["value"]["value"], cell["value"]
                    ok = v <= lim if rule["must_be"] == "at_most" else v >= lim
                    c = {"status": "met" if ok else "not met", "value": v, "reason": ""}
                    if (
                        "hard_limit" in rule
                        # past the hard limit: the clip fails (whole-clip numbers here; the page
                        # also
                        # checks every frame of a per-frame metric)
                    ):
                        hl = rule["hard_limit"]["value"]
                        if v > hl if rule["must_be"] == "at_most" else v < hl:
                            c = {"status": "fails", "value": v, "reason": "", "limit": hl}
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


def evaluate_all(doc, tables) -> list:
    return [
        evaluate(doc, t)
        for t in tables
        if (t.get("header") or {}).get("scenario") == doc["interaction_type"]
    ]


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
                    L.append(f"      {col}: {c['status']} ({c['value']:.3g})")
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
