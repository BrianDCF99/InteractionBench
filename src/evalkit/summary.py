"""Terminal summary of report.json files (`evalkit summary`) and the short check-scenarios view.

Formatting layer only. It READS report.json (never writes or rewrites it) and reuses
`selection.headline`,
`selection.applies` and `selection.metric_status` for values and reasons, so no number is computed
here.
Row grouping comes from configs/metric_groups.yaml; a registry key missing there lands in "other".
"""

from __future__ import annotations

import json
import math
import os
import textwrap
from dataclasses import dataclass
from pathlib import Path

import yaml

from .registry import load_registry
from .resources import CONFIG_DIR
from .schemas import check_records
from .selection import applies, headline, metric_status

WIDTH = 88
NAME_W = 46
VAL_W = 8
BAR_W = 12
PRIMARY_PROFILE = "anatomical"
BUILTIN_TITLE = "Built-in rule (not yours)"
BUILTIN_ROW = (
    "built-in rule"  # the row's name; the basis of its thresholds is appended (builtin_row_title)
)


def builtin_row_title(h) -> str:
    """The built-in success row's name, with what its thresholds rest on (from the report's
    recorded basis), not a blanket 'guessed'."""
    st = (h or {}).get("success_thresholds")
    if not st:
        return f"{BUILTIN_ROW} (basis not recorded)"
    from .thresholds import BASES

    n = {b: sum(1 for v in st.values() if v["basis"] == b) for b in BASES}
    return f"{BUILTIN_ROW} (" + ", ".join(f"{b} {n[b]}" for b in BASES if n[b]) + ")"


def builtin_thresholds_line(h) -> str:
    """One line naming each success threshold with its basis and whether its value is the shipped
    default."""
    st = (h or {}).get("success_thresholds")
    if not st:
        return ""
    return "  thresholds: " + "; ".join(
        f"{k.split('.', 1)[1]} {v['value']}{(' ' + v['unit']) if v['unit'] else ''} [{v['basis']}, {v['origin_kind']}]"  # noqa: E501 (retained literal/expectation)
        for k, v in st.items()
    )


GROUPS_PATH = CONFIG_DIR / "metric_groups.yaml"
GROUP_ORDER = ("success", "matches_human", "contact_cost", "motion_quality", "physical", "other")
_ANSI = {"bold": "1", "dim": "2", "green": "32", "yellow": "33"}


@dataclass(frozen=True)
class Style:
    color: bool = False
    unicode: bool = True

    @property
    def full(self):
        return "█" if self.unicode else "#"

    @property
    def zero(self):
        return "·" if self.unicode else "."

    @property
    def mid(self):
        return "▒" if self.unicode else "+"

    def paint(self, text: str, *names: str) -> str:
        if not self.color or not names:
            return text
        return "\x1b[" + ";".join(_ANSI[n] for n in names) + "m" + text + "\x1b[0m"


def make_style(stream, no_color: bool = False) -> Style:
    """Colour only on a TTY with NO_COLOR unset and no --no-color; block characters only if the
    stream can encode them."""
    tty = bool(getattr(stream, "isatty", lambda: False)())
    try:
        "█▒·".encode(getattr(stream, "encoding", None) or "ascii")
        uni = True
    except (UnicodeEncodeError, LookupError):
        uni = False
    return Style(color=tty and not no_color and "NO_COLOR" not in os.environ, unicode=uni)


def load_groups(path=None) -> dict:
    d = yaml.safe_load(Path(path or GROUPS_PATH).read_text()) or {}
    return {
        "titles": d.get("titles") or {},
        "labels": d.get("labels") or {},
        "key_group": {k: g for g, ks in (d.get("groups") or {}).items() for k in ks},
    }


def read_records(paths) -> list:
    """Flat list of report.json records from the given files. Files are opened read-only."""
    out = []
    for p in paths:
        with open(p, encoding="utf-8") as fh:
            data = json.load(fh)
        if not isinstance(data, list) or any(
            not isinstance(r, dict) or "result" not in r for r in data
        ):
            raise ValueError(f"{p}: not a report.json (expected a list of run records)")
        out += check_records(data, str(p))
    return out


def _num(x):
    return (
        x if isinstance(x, (int, float)) and not isinstance(x, bool) and not math.isnan(x) else None
    )


def _cell(key, res, reg):
    """List of cells for one registry key on one run:
    [{'name','value','unit','better','degenerate'}] or one status cell."""
    why = metric_status(key, res, reg)
    if why:
        return {
            "status": "na" if not applies(key, res, reg) else "not_run",
            "reason": why,
            "heads": [],
        }
    return {
        "status": "ok",
        "reason": "",
        "heads": [
            dict(zip(("name", "value", "unit", "better", "degenerate"), h, strict=False))
            for h in headline(key, res)
        ],
    }


def build(records, registry=None, groups=None) -> list:
    """One table per clip: header facts, one column per primary-profile run, rows grouped as in
    metric_groups.yaml."""
    reg = registry or load_registry()
    g = groups or load_groups()
    prof = (
        PRIMARY_PROFILE
        if any(r.get("keypoint_profile") == PRIMARY_PROFILE for r in records)
        else (records[0].get("keypoint_profile") if records else None)
    )
    tables = []
    for cid in dict.fromkeys(str(r["clip_id"]) for r in records):
        runs = [
            r for r in records if str(r["clip_id"]) == cid and r.get("keypoint_profile") == prof
        ]
        labels, seen = [], {}
        for r in runs:
            n = seen[r["variant"]] = seen.get(r["variant"], 0) + 1
            labels.append(r["variant"] if n == 1 else f"{r['variant']}#{n}")
        by_group = {k: [] for k in GROUP_ORDER}
        for key in reg:
            if reg[key].get("alias_of"):
                continue  # an alias row would repeat its target's row
            by_group.setdefault(g["key_group"].get(key, "other"), []).append(key)
        out_groups = []
        for grp in GROUP_ORDER:
            rows = []
            for key in by_group.get(grp, []):
                cells = [_cell(key, r["result"], reg) for r in runs]
                n_rows = max([len(c["heads"]) for c in cells] + [1])
                for i in range(n_rows):
                    heads = [c["heads"][i] if i < len(c["heads"]) else None for c in cells]
                    first = next((h for h in heads if h), None)
                    row_cells = []
                    for c, h in zip(cells, heads, strict=False):
                        if c["status"] != "ok":
                            row_cells.append(
                                {"value": None, "status": c["status"], "reason": c["reason"]}
                            )
                        elif h is None:
                            row_cells.append(
                                {
                                    "value": None,
                                    "status": "ran",
                                    "reason": "ran; no single value (see report.json)",
                                }
                            )
                        elif _num(h["value"]) is None:
                            row_cells.append(
                                {"value": None, "status": "not_run", "reason": "no value computed"}
                            )
                        else:
                            row_cells.append(
                                {
                                    "value": float(h["value"]),
                                    "status": "ok",
                                    "reason": "",
                                    "degenerate": bool(h["degenerate"]),
                                }
                            )
                    name = (first["name"] if first else key).replace("_", " ")
                    # later rows of a multi-headline key get the headline name as key, so JSON keys
                    # are unique
                    row_key = (
                        key
                        if i == 0
                        else (first["name"] if first and first["name"] != key else f"{key}#{i + 1}")
                    )
                    rows.append(
                        {
                            "key": row_key,
                            "name": name,
                            "label": (g.get("labels") or {}).get(name, name),
                            "unit": first["unit"] if first else "",
                            "better": first["better"] if first else "none",
                            "cells": row_cells,
                        }
                    )
            if rows:
                out_groups.append({"group": grp, "title": g["titles"].get(grp, grp), "rows": rows})
        tables.append(
            {
                "clip_id": cid,
                "header": _header(runs, labels),
                "columns": labels,
                "groups": out_groups,
            }
        )
    return tables


def _header(runs, labels) -> dict:
    if not runs:
        return {}
    res = runs[0]["result"]
    m, sc = res["meta"], res.get("scenario") or {}
    fps, T = m["fps"], m["n_frames"]
    wins = []
    for i, (s, e) in enumerate(sc.get("windows") or []):
        ph = (sc.get("phases") or [{}] * (i + 1))[i]
        hold = ph.get("hold")
        wins.append(
            {
                "start_s": s / fps,
                "end_s": e / fps,
                "frames": e - s,
                "hold_start_s": hold[0] / fps if hold else None,
                "hold_end_s": hold[1] / fps if hold else None,
                "cut_off_by_clip_end": e >= T,
            }
        )
    # {"candidates": [labels], "text": full text}; the same text from several runs is one entry
    warns = []
    for lab, r in zip(labels, runs, strict=False):
        for w in list(r["result"].get("warnings") or []) + list(sc.get("warnings") or []):
            e = next((x for x in warns if x["text"] == w), None)
            if e is None:
                warns.append({"candidates": [lab], "text": w})
            elif lab not in e["candidates"]:
                e["candidates"].append(lab)
    th = m.get("thresholds") or {}
    succ = {
        k: {
            "value": v["value"],
            "unit": v["unit"],
            "basis": v["basis"],
            "origin_kind": (v.get("origin") or {}).get("kind"),
        }
        for k, v in th.items()
        if k.startswith("success.")
    }
    return {
        "scenario": m["scenario"],
        "tuned": sc.get("tuned"),
        "basis_summary": sc.get("basis_summary"),
        "success_thresholds": succ,
        "robot": m.get("robot"),
        "source": m.get("source"),
        "scale": [
            {
                "candidate": lab,
                "ratio": r["result"]["meta"]["height_ratio_robot_over_human"],
                "source": r["result"]["meta"]["height_ratio_source"],
            }
            for lab, r in zip(labels, runs, strict=False)
        ],
        "windows": wins,
        "n_frames": T,
        "fps": fps,
        "warnings": warns,
    }


# ---- rendering
# --------------------------------------------------------------------------------------------------


def _fmt(v) -> str:
    return "0" if v == 0 else f"{v:.3g}"


def _bar(v, vmax, bw, st: Style) -> str:
    if v == 0:
        return st.zero
    n = max(1, round(bw * abs(v) / vmax)) if vmax else 1
    return st.full * min(n, bw)


def _wrap(text, indent) -> list:
    return textwrap.wrap(text, WIDTH, initial_indent=indent, subsequent_indent=indent + "  ") or [
        indent
    ]


def _warn_kind(text: str) -> str:
    head = text.split(": ", 1)[0]
    return head if len(head) <= 72 else textwrap.shorten(text, 72, placeholder="...")


def _warning_lines(warns, n_cols, verbose) -> list:
    """Short form: one line per warning kind with the candidates it hit and a count; --verbose:
    every full text."""

    def who(c):
        return "all" if n_cols > 1 and len(c) == n_cols else ", ".join(c)

    if verbose:
        out = []
        for w in warns:
            out += _wrap(f"warning ({who(w['candidates'])}): " + w["text"], "  ")
        return out
    kinds = {}
    for w in warns:
        k = kinds.setdefault(_warn_kind(w["text"]), {"candidates": [], "n": 0})
        k["n"] += 1
        k["candidates"] += [c for c in w["candidates"] if c not in k["candidates"]]
    out = []
    for kind, k in kinds.items():
        out += _wrap(
            f"warning ({who(k['candidates'])}): {kind}" + (f"  x{k['n']}" if k["n"] > 1 else ""),
            "  ",
        )
    return out + (["  (full warning text: --verbose)"] if kinds else [])


def render(table, st: Style, verbose: bool = False) -> str:
    h, cols = table["header"], table["columns"]
    n = max(1, len(cols))
    bw = min(BAR_W, max(4, (WIDTH - NAME_W) // n - 1 - VAL_W))
    cw = bw + 1 + VAL_W
    L = []

    def lab(s):
        return st.paint(f"{s:<12}", "dim")

    L.append(f"{lab('clip')}{table['clip_id']}")
    if not h:
        return "\n".join(L + ["no runs for this clip"])
    L.append(
        f"{lab('scenario')}{h['scenario']}"
        + ("   " + st.paint("untuned", "yellow") if h["tuned"] is False else "")
    )
    L.append(f"{lab('reference')}human reference stored in the clip file")
    L.append(
        f"{lab('candidates')}{'  '.join(cols)}   "
        + st.paint(f"{h['robot']}, source {h['source']}", "dim")
    )
    ratios = {round(s["ratio"], 3) for s in h["scale"]}
    if len(ratios) == 1:
        s0 = h["scale"][0]
        L += [
            ln if i else lab("scale") + ln[12:]
            for i, ln in enumerate(
                textwrap.wrap(
                    f"{'':<12}robot / human height {s0['ratio']:.2f} ({s0['source']})",
                    WIDTH,
                    subsequent_indent=" " * 14,
                )
            )
        ]
    else:
        L.append(
            f"{lab('scale')}robot / human height "
            + "  ".join(f"{s['candidate']} {s['ratio']:.2f}" for s in h["scale"])
        )
    if not h["windows"]:
        L.append(f"{lab('window')}none")
    for w in h["windows"]:
        hold = (
            f"   hold {w['hold_start_s']:.2f} to {w['hold_end_s']:.2f} s"
            if w["hold_start_s"] is not None
            else ""
        )
        cut = "   cut off by clip end" if w["cut_off_by_clip_end"] else ""
        L.append(
            f"{lab('window')}{w['start_s']:.2f} to {w['end_s']:.2f} s "
            f"({w['frames']} frames){hold}{cut}"
        )
    L += _warning_lines(h["warnings"], len(cols), verbose)
    used = {}
    # the built-in success row is not a headline: it comes last under its own heading (the user's
    # rules are the verdict)
    ordered = [g for g in table["groups"] if g["group"] != "success"] + [
        g for g in table["groups"] if g["group"] == "success"
    ]
    for gi, grp in enumerate(ordered):
        title = BUILTIN_TITLE if grp["group"] == "success" else grp["title"]
        pad = (
            (" " * (NAME_W - len(title)) + "".join(f"{c[: cw - 1]:<{cw}}" for c in cols))
            if gi == 0 or grp["group"] == "success"
            else ""
        )
        L += ["", st.paint(title, "bold") + pad]
        for row in grp["rows"]:
            vals = [c["value"] for c in row["cells"] if c["value"] is not None]
            vmax = max((abs(v) for v in vals), default=0)
            if grp["group"] == "success":
                title, texts = builtin_row_title(h), []
                for c in row["cells"]:
                    texts.append("n/a" if c["value"] is None else ("yes" if c["value"] else "no"))
                line = f"  {title[: NAME_W - 3]:<{NAME_W - 2}}" + "".join(
                    f"{t:<{cw}}" for t in texts
                )
                L.append(line)
                if builtin_thresholds_line(h):
                    L.append(st.paint(builtin_thresholds_line(h), "dim"))
            else:
                unit = ", ".join(
                    x
                    for x in (
                        row["unit"],
                        f"{row['better']} better" if row["better"] in ("lower", "higher") else "",
                    )
                    if x
                )
                tail = f" ({unit})" if unit else ""
                shown = row.get("label") or row["name"]
                base = (
                    shown
                    if len(shown + tail) <= NAME_W - 3
                    else shown[: NAME_W - 4 - len(tail)] + "~"
                )
                name = base + tail
                used[name] = used.get(name, 0) + 1
                if used[name] > 1:  # two rows must never print the same name
                    name = name[: NAME_W - 6] + f" #{used[name]}"
                parts = []
                for c in row["cells"]:
                    word = "ran" if c["status"] == "ran" else "n/a"
                    parts.append(
                        st.paint(word, "dim") + " " * (cw - 3)
                        if c["value"] is None
                        else f"{_bar(c['value'], vmax, bw, st):<{bw}} {_fmt(c['value']):<{VAL_W}}"
                    )
                L.append(f"  {name:<{NAME_W - 2}}" + "".join(parts))
            reasons = [
                (col, c["reason"])
                for col, c in zip(cols, row["cells"], strict=False)
                if c["value"] is None and c["reason"]
            ]
            reasons = [(col, why) for col, why in reasons]
            if reasons and len({r for _, r in reasons}) == 1 and len(reasons) == len(cols):
                L += [
                    st.paint(x, "dim")
                    for x in _wrap(
                        ""
                        + ("see report.json: " if row["cells"][0]["status"] == "ran" else "n/a: ")
                        + reasons[0][1],
                        "      ",
                    )
                ]
            else:
                for col, why in reasons:
                    L += [st.paint(x, "dim") for x in _wrap(f"n/a ({col}): {why}", "      ")]
    return "\n".join(ln.rstrip() for ln in L)


def summary_text(
    records, st: Style, groups=None, verbose: bool = False, rules=None, curves=()
) -> str:
    """`rules` is a validated rules document (evalkit.rules); its table is appended after the clip
    tables."""
    tables = build(records, groups=groups)
    from . import rules as R

    R.attach_curves(tables, curves)
    out = "\n\n".join(render(t, st, verbose) for t in tables)
    if rules is not None:
        from . import rules as R

        skipped = [
            {"clip_id": t["clip_id"], "scenario": (t["header"] or {}).get("scenario")}
            for t in tables
            if (t["header"] or {}).get("scenario") != rules["interaction_type"]
        ]
        out += "\n\n" + R.render(rules, R.evaluate_all(rules, tables), skipped)
    return out


def summary_json(records, groups=None, rules=None, curves=()) -> str:
    tables = build(records, groups=groups)
    from . import rules as R

    R.attach_curves(tables, curves)
    if rules is None:
        return json.dumps(tables, indent=2, allow_nan=False)
    from . import rules as R

    return json.dumps(
        {"tables": tables, "rules": rules, "results": R.evaluate_all(rules, tables)},
        indent=2,
        allow_nan=False,
    )


# ---- check-scenarios pretty view
# --------------------------------------------------------------------------------------------------


def timeline(T, windows, hold_trim_frac, st: Style, cells: int = 60) -> str:
    from .scenarios.windows import phase_labels  # pure function, read-only use

    lab = phase_labels(T, windows, hold_trim_frac)
    ch = {0: " ", 1: st.zero, 2: st.mid, 3: st.full, 4: st.mid}
    return "".join(ch[int(lab[min(T - 1, int((i + 0.5) * T / cells))])] for i in range(cells))


def format_pretty(r: dict, st: Style) -> str:
    from .scenarios.windows import phase_ranges

    fps, T = r["fps"], r["n_frames"]
    L = [
        f"{st.paint('clip ' + r['clip'], 'bold')}  scenario "
        f"{r['scenario']}  {st.paint('(' + r['origin'] + ')', 'dim')}"
    ]
    wins = [(w["start"], w["end_excl"]) for w in r["windows"]]
    if wins:
        ph = phase_ranges(T, wins, r["params"]["hold_trim_frac"])
        for (s, e), p in zip(wins, ph, strict=False):
            a, b = p["hold"]
            L.append(
                f"  window {s / fps:.2f} to {e / fps:.2f} s ({e - s} frames)   "
                f"hold {a / fps:.2f} to {b / fps:.2f} s"
                + ("   cut off by clip end" if e >= T else "")
            )
        L.append("  |" + timeline(T, wins, r["params"]["hold_trim_frac"], st) + "|")
    else:
        L.append("  window none")
    checks = []
    trig = r["trigger"]
    checks.append(("warn" if trig.startswith("DEGENERATE") else "ok", f"trigger: {trig}"))
    s = r.get("success") or {"type": "none"}
    if "sanity_human" in r:
        sh = r["sanity_human"]
        checks.append(
            (
                "ok" if sh["pass"] else "warn",
                f"reach sanity on the human: {sh['n_robot_contact_frames']} "
                "frames with a forbidden pair",
            )
        )
    elif s["type"] == "none":
        checks.append(("todo", "no success rule configured"))
    else:
        checks.append(
            (
                "ok" if s["success"] else "warn",
                f"success {'fires' if s['success'] else 'does not fire'} on the "
                f"human (longest run {s.get('longest_run_frames')} frames)",
            )
        )
    checks.append(
        (
            "warn" if not r["tuned"] else "ok",
            f"untuned: no threshold is calibrated ({r['params'].get('basis_summary', 'basis not recorded')})"  # noqa: E501 (retained literal/expectation)
            if not r["tuned"]
            else "every threshold is calibrated",
        )
    )
    checks.append(("todo", "robot side not checked here (human reference only)"))
    L.append("  checks")
    colour = {"ok": "green", "warn": "yellow", "todo": "dim"}
    for k, text in checks:
        L.append(f"    {st.paint(f'{k:<4}', colour[k])}  {text}")
    return "\n".join(L)
