#!/usr/bin/env python3
"""Make slide-style metric charts from a data file. No numbers are typed in this script.

Input: long-format CSV, one row per (clip, variant, stage, metric):
  clip,variant,stage,metric,value,unit,better,degenerate,source
  1137,gmr,kinematic,hand_gap_cm,10.61,cm,lower,0,runs_fixed/1137/g1/gmr
Columns needed: clip, variant, stage, metric, value.
Optional: unit, better (lower|higher), degenerate (0/1), source.

A blank value is a metric that was not available for that run (export-long writes it so): it is
never drawn, zero-filled or used for an axis range; its slot says "not available", a metric without
any finite value for any run is a marked panel, and the figure counts what was not drawn (every
layout; a clip without any finite value still gets its figure, every panel marked).
stage: 'kinematic' or anything starting with 'pd' (e.g. pd_pinned_root).
variant: the retargeting method (gmr, omni, ...). Colour = variant, hatch = PD stage.

Usage:
  python plot_metrics.py results.csv --out charts/            # one figure per clip
  python plot_metrics.py results.csv --clip 1137 --metrics hand_gap_cm,pen_max_cm
  python plot_metrics.py results.csv --variants gmr,omni              # keep only these variants
  python plot_metrics.py --demo --out demo_charts/            # synthetic DEMO data only
  python plot_metrics.py long.csv --layout panels --variants gmr,omni \
      --reports-dir results --pd-root <runs_fixed folder> --out charts/
      # one panel per metric, fixed variant slots, scenario header, physics group from
      pd_on/physics_stats.json
"""

import argparse
import csv
import json
import math
import statistics
import sys
from collections import OrderedDict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

PALETTE = ["#E07B54", "#5B8DB8", "#4c9f6b", "#8a6bb0", "#b5a13a", "#6f6f6f"]


METHOD_DISPLAY = {
    "gmr": "GMR",
    "omni": "OmniRetarget",
}  # same names as the web pages; CSV keys stay gmr / omni


def disp(m):
    return METHOD_DISPLAY.get(m, m)


def is_pd(stage):
    return str(stage).lower().startswith("pd")


def drawable(value) -> bool:
    """A finite number. A blank value in the data file (a metric that was not available for that
    run, as export-long writes it) is read as NaN; NaN and infinities are never drawn as bars or
    used for an axis range: their slot says "not available" instead, and the figure counts them."""
    return isinstance(value, int | float) and math.isfinite(value)


def _not_available_slot(ax, i, text="not available"):
    ax.text(
        i,
        0.5,
        text,
        transform=ax.get_xaxis_transform(),
        rotation=90,
        ha="center",
        va="center",
        fontsize=8,
        color="#777",
    )


def _not_available_panel(ax, text="not available on this clip"):
    """A panel whose metric has no finite value for any run: shaded, with the reason."""
    ax.set_facecolor("#efefef")
    ax.set_yticks([])
    ax.text(
        0.5,
        0.5,
        text,
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=8,
        bbox=dict(facecolor="white", edgecolor="#999", alpha=0.9),
    )


def unavailable_note(missing):
    """One footer line for the values that were not drawn, or '' when every value was drawn."""
    if not missing:
        return ""
    metrics = list(OrderedDict.fromkeys(m for m, _ in missing))
    return (
        f"Not available (blank or not finite in the data file, not drawn): {len(missing)} "
        f"value(s) of {len(metrics)} metric(s): {', '.join(metrics)}"
    )


def load(path):
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            try:
                r["value"] = float(r["value"])
            except (KeyError, ValueError):
                r["value"] = float("nan")
            r["degenerate"] = str(r.get("degenerate", "0")).strip().lower() in ("1", "true", "yes")
            rows.append(r)
    missing = {"clip", "variant", "stage", "metric", "value"} - set(rows[0].keys() if rows else [])
    if missing:
        sys.exit(f"CSV is missing columns: {sorted(missing)}")
    return rows


def warn_pd_equals_kinematic(rows):
    """A PD bar identical to its kinematic bar usually means PD was never scored."""
    idx = {(r["clip"], r["variant"], r["metric"], is_pd(r["stage"])): r["value"] for r in rows}
    for (clip, var, met, pd), v in idx.items():
        if pd and (clip, var, met, False) in idx and idx[(clip, var, met, False)] == v:
            print(
                f"WARNING: clip {clip} {var} {met}: PD value equals kinematic value ({v}). "
                f"Check the PD number was computed from physics output, not the reference."
            )


SAVE_DPI = 300
SAVE_FORMATS = ("png", "svg")


def save_figure(fig, out):
    """Save `fig` at SAVE_DPI in every SAVE_FORMATS next to `out` (its suffix is replaced).
    bbox_inches='tight' keeps every text object in
    the file whatever the dpi; figure size and font sizes are unchanged. Returns the list of
    written paths."""
    out = Path(out)
    paths = []
    for fmt in SAVE_FORMATS:
        f = out.with_suffix("." + fmt)
        fig.savefig(f, dpi=SAVE_DPI, bbox_inches="tight", pad_inches=0.12, format=fmt)
        paths.append(f)
    return paths


def draw_clip(rows, clip, metrics, out_dir, title_note=""):
    sub = [r for r in rows if r["clip"] == clip and (not metrics or r["metric"] in metrics)]
    if not sub:
        print(f"no rows for clip {clip}")
        return None
    metric_list = list(OrderedDict.fromkeys(r["metric"] for r in sub))
    # bars: (variant, is_pd) in stable order
    bars = list(OrderedDict.fromkeys((r["variant"], is_pd(r["stage"])) for r in sub))
    variants = list(OrderedDict.fromkeys(b[0] for b in bars))
    colour = {v: PALETTE[i % len(PALETTE)] for i, v in enumerate(variants)}

    n = len(metric_list)
    cols = min(n, 3)
    nrows = -(-n // cols)
    fig, axes = plt.subplots(nrows, cols, figsize=(4.6 * cols, 3.9 * nrows), squeeze=False)
    for ax in axes.flat[n:]:
        ax.axis("off")

    missing = []  # (metric, bar label) of every value that is not available
    for ax, met in zip(axes.flat, metric_list, strict=False):
        mrows = [r for r in sub if r["metric"] == met]
        unit = next((r.get("unit") for r in mrows if r.get("unit")), "")
        better = next((r.get("better") for r in mrows if r.get("better")), "")
        arrow = {"lower": "lower is better", "higher": "higher is better"}.get(better, "")
        lookup = {(r["variant"], is_pd(r["stage"])): r for r in mrows}
        vals = []
        for i, b in enumerate(bars):
            r = lookup.get(b)
            if r is None:
                continue
            h = "//" if b[1] else ""
            if r["degenerate"]:
                ax.bar(i, 0.0, color="none")
                ax.text(
                    i,
                    0,
                    "degenerate",
                    rotation=90,
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    color="#555",
                )
                continue
            if not drawable(r["value"]):
                _not_available_slot(ax, i)
                missing.append((met, ("PD " if b[1] else "kin ") + b[0]))
                continue
            ax.bar(i, r["value"], color=colour[b[0]], hatch=h, edgecolor="white", linewidth=0.8)
            ax.annotate(
                f"{r['value']:.2f}",
                (i, r["value"]),
                ha="center",
                va="bottom",
                fontsize=8,
                xytext=(0, 2),
                textcoords="offset points",
            )
            vals.append(r["value"])
        ax.set_xticks(range(len(bars)))
        ax.set_xticklabels([("PD\n" if b[1] else "kin\n") + b[0] for b in bars], fontsize=7)
        ax.set_title(
            f"{met}" + (f" ({unit})" if unit else "") + (f"\n{arrow}" if arrow else ""), fontsize=10
        )
        if any(m == met for m, _ in missing):
            # a slot without a bar keeps its place (the axis would otherwise end at its label)
            ax.set_xlim(-0.6, len(bars) - 0.4)
        if vals:
            ax.set_ylim(min(0, min(vals)) * 1.15, max(max(vals), 0) * 1.2 + 1e-9)
        elif any(not r["degenerate"] and not drawable(r["value"]) for r in mrows):
            _not_available_panel(ax)  # no finite value for any run: no axis range to draw
        ax.spines[["top", "right"]].set_visible(False)

    handles = [Patch(facecolor=colour[v], label=v) for v in variants]
    if any(b[1] for b in bars):
        handles += [
            Patch(facecolor="#bbb", label="kinematic"),
            Patch(facecolor="#bbb", hatch="//", edgecolor="white", label="PD"),
        ]
    fig.legend(handles=handles, loc="upper right", fontsize=8, frameon=False)
    sources = sorted({r.get("source", "") for r in sub if r.get("source")})
    foot = "Values read from the data file; none typed. " + (
        f"Sources: {', '.join(sources)}" if sources else ""
    )
    fig.suptitle(
        f"Clip {clip}: metrics by retargeting method {title_note}", fontsize=12, x=0.02, ha="left"
    )
    fig.text(0.02, 0.005, foot[:200], fontsize=7, color="#555")
    note = unavailable_note(missing)
    if note:
        # one text line above the sources line (7 pt is about 0.1 in; the figure is 3.9 in a row)
        fig.text(0.02, 0.005 + 0.11 / (3.9 * nrows), note[:220], fontsize=7, color="#555")
        drawn = sum(1 for r in sub if not r["degenerate"] and drawable(r["value"]))
        print(
            f"clip {clip}: {note}"
            + ("; no metric has a finite value, every panel is marked" if not drawn else "")
        )
    bottom = 0.03 + (0.13 / (3.9 * nrows) if note else 0.0)
    fig.tight_layout(rect=(0, bottom, 0.9 if len(handles) > 4 else 1, 0.95))
    out = Path(out_dir) / f"metrics_clip_{clip}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    save_figure(fig, out)
    plt.close(fig)
    return out


# ------------------------------------------------------------------------------------------------
# --layout panels: one panel per metric, fixed method slots, scenario header, physics group. Every
# plotted number is read
# from the long CSV, report.json or physics_stats.json; the structure below (order, colours,
# thresholds) holds no results.
METHOD_COLOUR = {"gmr": PALETTE[0], "omni": PALETTE[1]}
# a PD run above this peak force, or UNSTABLE_DEPTH_CM, is drawn hatched and marked "unstable,
# excluded"
UNSTABLE_FORCE_N = 100000.0
UNSTABLE_DEPTH_CM = 10.0
PHYSICS_PANELS = [  # (key, label, unit, better)
    ("max_depth_cm", "max_depth_cm", "cm", "lower"),
    ("contact_frame_fraction", "contact-frame fraction", "fraction", "lower"),
    (
        "mean_force_n_contact_excl_frame0",
        "mean force over contact frames, frame 0 excluded",
        "N",
        "lower",
    ),
    ("track_rms_rad_mean", "track_rms_rad_mean", "rad", "lower"),
]


def _report(reports_dir, clip) -> list:
    """The clip's report.json records, their versions checked."""
    from evalkit.schemas import check_records

    path = Path(reports_dir) / clip / "report.json"
    return check_records(json.loads(path.read_text()), str(path))


def scenario_header(reports_dir, clip, method):
    """Header lines from the clip's report.json (primary 'anatomical' profile, first plotted
    method)."""
    recs = _report(reports_dir, clip)
    rec = next(
        (r for r in recs if r["variant"] == method and r.get("keypoint_profile") == "anatomical"),
        None,
    )
    if rec is None:
        return [f"scenario: no report.json record for {clip}/{method}"]
    sc, meta = rec["result"]["scenario"], rec["result"]["meta"]
    fps, T = meta["fps"], meta["n_frames"]
    wins = sc["windows"]
    if wins:
        wtxt = "; ".join(
            f"frames {a}-{b - 1} = {a / fps:.2f}-{(b - 1) / fps:.2f} s" for a, b in wins
        )
        if wins == [[0, T]]:
            wtxt += " (the whole clip)"
        elif wins[-1][1] == T:
            wtxt += " (last window runs to the end of the clip)"
    else:
        wtxt = "none (no contact pairs)" if not sc["contact_pairs"] else "none found"
    trig = (
        f"tau {sc['tau_m']} m, k {sc['k_frames']} frames, margin "
        f"{sc['margin_m']} m, hysteresis {sc['hysteresis']}"
        if sc["contact_pairs"]
        else "none (no contact pairs)"
    )
    succ = sc["success"]
    stxt = "none" if succ["type"] == "none" else ", ".join(f"{k} {v}" for k, v in succ.items())
    return [
        "scenario: "
        f"{sc['scenario']}{'' if sc['tuned'] else ' (UNTUNED stub)'}   "
        f"fps {fps}, {T} frames ({method} record)",
        f"human window: {wtxt}",
        f"trigger: {trig}     success rule: {stxt}",
    ]


def read_physics(pd_root, clip, method, folder="pd_on"):
    """(values, path) from <pd_root>/<clip>/g1/<method>/<folder>/physics_stats.json (folder default
    pd_on); values is None if the file is absent.
    values holds the plotted keys plus 'gain_set', 'max_force_n' and 'unstable' (why, or '')."""
    f = Path(pd_root) / clip / "g1" / method / folder / "physics_stats.json"
    if not f.exists():
        return None, str(f)
    d = json.loads(f.read_text())
    pf = d["per_frame"]
    force, nc = pf["force_n"], pf["n_contacts"]
    rest = [x for x, n in zip(force[1:], nc[1:], strict=False) if n > 0]
    why = []
    if d["max_contact_force_n"] > UNSTABLE_FORCE_N:
        why.append(f"max force {d['max_contact_force_n']:.0f} N > {UNSTABLE_FORCE_N:.0f}")
    if d["max_depth_cm"] > UNSTABLE_DEPTH_CM:
        why.append(f"max depth {d['max_depth_cm']:.1f} cm > {UNSTABLE_DEPTH_CM:.0f}")
    return {
        "max_depth_cm": d["max_depth_cm"],
        "contact_frame_fraction": d["frames_with_robot_contact"] / d["frames"],
        "mean_force_n_contact_excl_frame0": statistics.fmean(rest) if rest else float("nan"),
        "track_rms_rad_mean": d["track_rms_rad_mean"],
        "gain_set": d.get("gain_set"),
        "max_force_n": d["max_contact_force_n"],
        "unstable": "; ".join(why),
    }, str(f)


def pd_footer(clip, methods, phys, flags):
    """One line per PD run: gain set (from physics_stats.json), smoothing and stride (from the
    flags file), root pinned."""
    lines = []
    for m in methods:
        d = phys[m]
        if d is None:
            lines.append(f"{clip} {m} PD: not run")
            continue
        fl = (flags or {}).get(f"{clip}/{m}")
        sm = (
            f"smoothing {fl['smooth']} frames, stride {fl['stride']} ({fl.get('source', '')})"
            if fl
            else "smoothing/stride: not recorded"
        )
        gain = d["gain_set"] if d["gain_set"] else "base gains, untuned"
        lines.append(
            f"{clip} {m} PD: gain set {gain}; {sm}; root pinned"
            + (f"; UNSTABLE, EXCLUDED ({d['unstable']})" if d["unstable"] else "")
        )
    return lines


def _empty_slot(ax, i):
    ax.text(
        i,
        0.5,
        "not run",
        transform=ax.get_xaxis_transform(),
        rotation=90,
        ha="center",
        va="center",
        fontsize=8,
        color="#777",
    )


def _style_axes(ax, title, labels):
    ax.set_title(title, fontsize=9)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=7)
    ax.set_xlim(-0.6, len(labels) - 0.4)
    ax.spines[["top", "right"]].set_visible(False)


def draw_panels(rows, clip, metrics, out_dir, reports_dir, pd_root, methods, pd_flags=None):
    sub = [r for r in rows if r["clip"] == clip and (not metrics or r["metric"] in metrics)]
    metric_list = list(OrderedDict.fromkeys(r["metric"] for r in sub))
    if not metric_list:
        print(f"no rows for clip {clip}")
        return None
    header = scenario_header(reports_dir, clip, methods[0])
    out_rows = []  # every plotted / not-run number goes to the CSV beside the PNG
    kin_labels = [f"{disp(m)}\nkin" for m in methods]
    n, cols = len(metric_list), 3
    nrows = -(-n // cols)
    fig = plt.figure(figsize=(4.6 * cols, 0.95 + 3.1 * nrows + 3.9 + 0.9))
    head, top, bottom, foot = fig.subfigures(
        4, 1, height_ratios=[0.95, 3.1 * nrows, 3.9, 0.9], hspace=0.0
    )
    head.text(0.01, 0.92, f"Clip {clip}", fontsize=13, ha="left", va="top")
    for i, line in enumerate(header):
        head.text(0.01, 0.62 - 0.22 * i, line, fontsize=8, ha="left", va="top", family="monospace")
    axes = top.subplots(
        nrows,
        cols,
        squeeze=False,
        gridspec_kw={
            "hspace": 0.6,
            "wspace": 0.3,
            "left": 0.05,
            "right": 0.98,
            "top": 0.93,
            "bottom": 0.06,
        },
    )
    for ax in axes.flat[n:]:
        ax.axis("off")
    for ax, met in zip(axes.flat, metric_list, strict=False):
        mrows = [r for r in sub if r["metric"] == met]
        unit = next((r.get("unit") for r in mrows if r.get("unit")), "")
        better = next((r.get("better") for r in mrows if r.get("better")), "")
        note = {"lower": "lower is better", "higher": "higher is better"}.get(
            better, "no direction"
        )
        lookup = {r["variant"]: r for r in mrows if not is_pd(r["stage"])}
        _style_axes(ax, f"{met} ({unit})\n{note}" if unit else f"{met}\n{note}", kin_labels)
        present = [lookup[m] for m in methods if m in lookup]
        if present and all(r["degenerate"] for r in present):
            ax.set_facecolor("#e4e4e4")
            ax.patch.set_hatch("//")
            ax.patch.set_edgecolor("#b8b8b8")
            ax.set_yticks([])
            ax.text(
                0.5,
                0.5,
                "degenerate on this clip",
                transform=ax.transAxes,
                ha="center",
                va="center",
                fontsize=9,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.85),
            )
            for m in methods:
                r = lookup.get(m)
                out_rows.append(
                    _csv_row(
                        "kinematic_panels",
                        clip,
                        met,
                        m,
                        r,
                        unit,
                        better,
                        "degenerate" if r else "not run",
                    )
                )
            continue
        vals = []
        for i, m in enumerate(methods):
            r = lookup.get(m)
            if r is None:
                _empty_slot(ax, i)
                out_rows.append(
                    _csv_row("kinematic_panels", clip, met, m, None, unit, better, "not run")
                )
            elif r["degenerate"]:
                ax.text(
                    i,
                    0.5,
                    "degenerate",
                    transform=ax.get_xaxis_transform(),
                    rotation=90,
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="#555",
                )
                out_rows.append(
                    _csv_row("kinematic_panels", clip, met, m, r, unit, better, "degenerate")
                )
            elif not drawable(r["value"]):
                _not_available_slot(ax, i)
                out_rows.append(
                    _csv_row("kinematic_panels", clip, met, m, r, unit, better, "not available")
                )
            else:
                ax.bar(i, r["value"], color=METHOD_COLOUR[m], edgecolor="white", linewidth=0.8)
                ax.annotate(
                    f"{r['value']:.3g}",
                    (i, r["value"]),
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    xytext=(0, 2),
                    textcoords="offset points",
                )
                vals.append(r["value"])
                out_rows.append(
                    _csv_row("kinematic_panels", clip, met, m, r, unit, better, "plotted")
                )
        if vals:
            ax.set_ylim(min(0, min(vals)) * 1.15, max(max(vals), 0) * 1.2 + 1e-9)
        elif any(not r["degenerate"] and not drawable(r["value"]) for r in present):
            _not_available_panel(ax)
    # physics group (PD runs only, root pinned)
    bottom.text(0.01, 0.97, "Physics mode (root pinned)", fontsize=11, ha="left", va="top")
    phys, srcs = {}, {}
    for m in methods:
        phys[m], srcs[m] = read_physics(pd_root, clip, m)
    pd_labels = [f"{disp(m)}\nPD" for m in methods]
    paxes = bottom.subplots(
        1,
        len(PHYSICS_PANELS),
        gridspec_kw={"top": 0.68, "bottom": 0.18, "wspace": 0.35, "left": 0.05, "right": 0.98},
    )
    for ax, (key, label, unit, better) in zip(paxes, PHYSICS_PANELS, strict=False):
        _style_axes(ax, f"{label} ({unit})\n{better} is better", pd_labels)
        ax.title.set_fontsize(8)
        vals = []
        for i, m in enumerate(methods):
            d = phys[m]
            rec = {
                "panel_group": "physics_pinned_root",
                "clip": clip,
                "metric": key,
                "variant": m,
                "stage": "pd_pinned_root",
                "unit": unit,
                "better": better,
                "degenerate": "",
                "source": srcs[m],
            }
            if d is None:
                _empty_slot(ax, i)
                out_rows.append({**rec, "value": "", "status": "not run"})
                continue
            v = d[key]
            if v != v:  # NaN: no contact frames to average over
                ax.text(
                    i,
                    0.5,
                    "no contact frames",
                    transform=ax.get_xaxis_transform(),
                    rotation=90,
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="#777",
                )
                out_rows.append({**rec, "value": "", "status": "no contact frames"})
                continue
            if not drawable(v):  # an infinite value: never a bar or an axis range
                _not_available_slot(ax, i, "not finite")
                out_rows.append({**rec, "value": "", "status": "not finite"})
                continue
            if d["unstable"]:
                ax.bar(
                    i, v, facecolor="none", edgecolor=METHOD_COLOUR[m], hatch="xxx", linewidth=1.0
                )
                ax.text(
                    i,
                    0.97,
                    "unstable,\nexcluded",
                    transform=ax.get_xaxis_transform(),
                    ha="center",
                    va="top",
                    fontsize=7,
                    color="#333",
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.85),
                )
                out_rows.append(
                    {
                        **rec,
                        "value": repr(float(v)),
                        "status": f"unstable, excluded ({d['unstable']})",
                    }
                )
                continue
            ax.bar(i, v, color=METHOD_COLOUR[m], hatch="//", edgecolor="white", linewidth=0.8)
            ax.annotate(
                f"{v:.3g}",
                (i, v),
                ha="center",
                va="bottom",
                fontsize=8,
                xytext=(0, 2),
                textcoords="offset points",
            )
            vals.append(v)
            out_rows.append({**rec, "value": repr(float(v)), "status": "plotted"})
        if vals:  # excluded (unstable) bars do not set the axis range
            ax.set_ylim(0, max(vals) * 1.2 if max(vals) > 0 else 1)
    foot_lines = pd_footer(clip, methods, phys, pd_flags) + [
        f"Unstable = max force > {UNSTABLE_FORCE_N:.0f} N or max depth > "
        f"{UNSTABLE_DEPTH_CM:.0f} cm (hatched, left out of the axis range). "
        "Contact-frame fraction = frames with robot-robot contact / "
        "frames. Frame 0 excluded from the force mean (possible pin-snap artifact).",
        "Root pinned: fall rate and global tracking error are 0 by "
        "construction and are not plotted.",
    ]
    for i, line in enumerate(foot_lines):
        foot.text(
            0.01,
            0.97 - 0.16 * i,
            line,
            fontsize=6.5,
            ha="left",
            va="top",
            color="#444",
            family="monospace",
        )
    handles = [Patch(facecolor=METHOD_COLOUR[m], label=disp(m)) for m in methods]
    handles += [
        Patch(facecolor="#bbb", hatch="//", edgecolor="white", label="PD (root pinned)"),
        Patch(facecolor="none", hatch="xxx", edgecolor="#555", label="unstable, excluded"),
    ]
    fig.legend(handles=handles, loc="upper right", fontsize=8, frameon=False)
    out = Path(out_dir) / f"panels_clip_{clip}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    save_figure(fig, out)
    plt.close(fig)
    cols_ = [
        "panel_group",
        "clip",
        "metric",
        "variant",
        "stage",
        "value",
        "unit",
        "better",
        "degenerate",
        "status",
        "source",
    ]
    with open(out.with_suffix(".csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols_)
        w.writeheader()
        w.writerows(out_rows)
    return out


def _csv_row(group, clip, met, method, r, unit, better, status):
    return {
        "panel_group": group,
        "clip": clip,
        "metric": met,
        "variant": method,
        "stage": "kinematic",
        "value": "" if r is None or not drawable(r["value"]) else repr(float(r["value"])),
        "unit": unit,
        "better": better,
        "degenerate": "" if r is None else int(r["degenerate"]),
        "status": status,
        "source": (r or {}).get("source", ""),
    }


# ------------------------------------------------------------------------------------------------
# --layout grouped: a title, a "Kinematic" row of small single-metric axes (gmr / omni) and a
# "Physics mode (PD, root pinned)" row of
# hatched bars from <pd-root>/<clip>/g1/<method>/<pd-dir>/. Every number is read from the long CSV,
# report.json, physics_stats.json or
# pd_trajectory.npz (the footer); nothing is typed in. The values drawn go to
# grouped_clip_<clip>.csv beside the PNG.
GROUP_COLOUR = {"gmr": "#E07B54", "omni": "#5B8DB8"}
# (label, csv metric prefix; the first CSV metric starting with it is used, scenario-specific keys
# such as hand_gap_wrist_*)
GROUP_METRICS = [
    ("hand_gap_wrist", "hand_gap_wrist"),
    ("inter_robot_penetration_max_depth", "inter_robot_penetration_max_depth"),
    ("sole_penetration_max_depth", "sole_penetration_max_depth"),
    ("skating_duration_pdf", "skating_duration_pdf"),
    ("awd_cross", "awd_cross"),
    ("wrist_in_torso_share", "wrist_in_torso_share"),
    ("contact_f1_0.35", "contact_f1_0.35"),
]


def read_npz_provenance(folder):
    """One footer line from <folder>/pd_trajectory.npz: gain_set, smoothing, stride, mjcf_path,
    root_pinned (and the xml name for labels)."""
    f = Path(folder) / "pd_trajectory.npz"
    if not f.exists():
        return None
    with np.load(f, allow_pickle=False) as z:
        fl = json.loads(str(z["flags"]))
        return {
            "gain_set": str(z["gain_set"]),
            "smooth": fl.get("smooth"),
            "stride": fl.get("stride"),
            "mjcf_path": str(z["mjcf_path"]),
            "root_pinned": bool(z["root_pinned"]),
            "xml": Path(str(z["mjcf_path"])).name,
        }


def draw_grouped(rows, clip, out_dir, reports_dir, pd_root, methods, pd_dirs, kinematic_only=False):
    sub = [r for r in rows if r["clip"] == clip and not is_pd(r["stage"])]
    header = scenario_header(reports_dir, clip, methods[0])
    recs = _report(reports_dir, clip)
    rec = next(
        (
            r
            for r in recs
            if r["variant"] == methods[0] and r.get("keypoint_profile") == "anatomical"
        ),
        None,
    )
    scen = rec["result"]["scenario"]["scenario"] if rec else "?"
    window = header[1].split(": ", 1)[1] if len(header) > 1 else "?"
    out_rows = []
    chosen = []  # (label, csv metric) for the metrics that exist for this clip's scenario
    for label, prefix in GROUP_METRICS:
        m = next((r["metric"] for r in sub if r["metric"].startswith(prefix)), None)
        if m:
            chosen.append((label, m))
    # PD runs: one slot per (method, pd dir) that exists for at least one method; pd_dirs[0] is
    # always shown
    slots = []
    for d in [] if kinematic_only else pd_dirs:
        if d == pd_dirs[0] or any((Path(pd_root) / clip / "g1" / m / d).exists() for m in methods):
            slots += [(m, d) for m in methods]
    prov = {s: read_npz_provenance(Path(pd_root) / clip / "g1" / s[0] / s[1]) for s in slots}
    width = max(11.0, 2.3 * len(chosen))
    if kinematic_only:
        fig = plt.figure(figsize=(width, 4.9))
        head, top = fig.subfigures(2, 1, height_ratios=[0.9, 3.5], hspace=0.0)
    else:
        fig = plt.figure(figsize=(width, 9.4))
        head, top, bottom, foot = fig.subfigures(
            4, 1, height_ratios=[0.9, 3.5, 3.6, 1.2], hspace=0.0
        )
    head.text(
        0.5,
        0.80,
        f"Two-Person Interaction Metrics - Clip {clip} ({scen.capitalize()})",
        fontsize=15,
        fontweight="bold",
        ha="center",
        va="top",
    )
    head.text(
        0.5,
        0.30,
        f"Scenario: {scen}  |  human contact window: {window}",
        fontsize=9,
        ha="center",
        va="top",
        color="#444",
    )
    top.text(0.01, 0.97, "Kinematic", fontsize=11, fontweight="bold", ha="left", va="top")
    taxes = top.subplots(
        1,
        max(len(chosen), 1),
        squeeze=False,
        gridspec_kw={"top": 0.80, "bottom": 0.30, "wspace": 0.55, "left": 0.05, "right": 0.99},
    )[0]
    for ax, (label, met) in zip(taxes, chosen, strict=False):
        mrows = {r["variant"]: r for r in sub if r["metric"] == met}
        unit = next((r.get("unit") for r in mrows.values() if r.get("unit")), "")
        better = next((r.get("better") for r in mrows.values() if r.get("better")), "")
        note = {"lower": "lower is better", "higher": "higher is better"}.get(
            better, "no direction"
        )
        ax.set_xticks(range(len(methods)))
        ax.set_xticklabels([disp(m) for m in methods], fontsize=8)
        ax.set_xlim(-0.6, len(methods) - 0.4)
        ax.set_xlabel(f"{label}" + (f" ({unit})" if unit else "") + f"\n{note}", fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        present = [mrows[m] for m in methods if m in mrows]
        if present and all(r["degenerate"] for r in present):
            ax.set_facecolor("#e4e4e4")
            ax.set_yticks([])
            ax.text(
                0.5,
                0.5,
                "degenerate on\nthis clip",
                transform=ax.transAxes,
                ha="center",
                va="center",
                fontsize=8,
                bbox=dict(facecolor="white", edgecolor="#999", alpha=0.9),
            )
            for m in methods:
                out_rows.append(
                    _grouped_row(
                        "kinematic",
                        clip,
                        label,
                        met,
                        m,
                        "",
                        mrows.get(m),
                        unit,
                        better,
                        "degenerate" if m in mrows else "not run",
                        "",
                    )
                )
            continue
        vals = []
        for i, m in enumerate(methods):
            r = mrows.get(m)
            if r is None:
                _empty_slot(ax, i)
                out_rows.append(
                    _grouped_row(
                        "kinematic", clip, label, met, m, "", None, unit, better, "not run", ""
                    )
                )
            elif r["degenerate"]:
                ax.text(
                    i,
                    0.5,
                    "degenerate",
                    transform=ax.get_xaxis_transform(),
                    rotation=90,
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="#555",
                )
                out_rows.append(
                    _grouped_row(
                        "kinematic", clip, label, met, m, "", r, unit, better, "degenerate", ""
                    )
                )
            elif not drawable(r["value"]):
                _not_available_slot(ax, i)
                out_rows.append(
                    _grouped_row(
                        "kinematic", clip, label, met, m, "", r, unit, better, "not available", ""
                    )
                )
            else:
                ax.bar(i, r["value"], color=GROUP_COLOUR[m], width=0.7)
                ax.annotate(
                    f"{r['value']:.3g}",
                    (i, r["value"]),
                    ha="center",
                    va="bottom",
                    fontsize=9,
                    fontweight="bold",
                    xytext=(0, 2),
                    textcoords="offset points",
                )
                vals.append(r["value"])
                out_rows.append(
                    _grouped_row(
                        "kinematic", clip, label, met, m, "", r, unit, better, "plotted", ""
                    )
                )
        if vals:
            ax.set_ylim(min(0, min(vals)) * 1.15, max(max(vals), 0) * 1.25 + 1e-9)
        elif any(not r["degenerate"] and not drawable(r["value"]) for r in present):
            _not_available_panel(ax, "not available\non this clip")
    if kinematic_only:
        top.text(
            0.01,
            0.02,
            "Kinematic only: no PD run is plotted for this clip.",
            fontsize=7,
            color="#555",
            ha="left",
            va="bottom",
        )
    else:
        # physics row
        bottom.text(
            0.01,
            0.97,
            "Physics mode (PD, root pinned)",
            fontsize=11,
            fontweight="bold",
            ha="left",
            va="top",
        )
        phys = {s: read_physics(pd_root, clip, s[0], s[1]) for s in slots}
        pax = bottom.subplots(
            1,
            len(PHYSICS_PANELS),
            squeeze=False,
            gridspec_kw={"top": 0.80, "bottom": 0.30, "wspace": 0.45, "left": 0.05, "right": 0.99},
        )[0]
        labels = [
            f"{disp(m)}\n{prov[(m, d)]['xml'] if prov.get((m, d)) else d}" for (m, d) in slots
        ]
        for ax, (key, label, unit, better) in zip(pax, PHYSICS_PANELS, strict=False):
            ax.set_xticks(range(len(slots)))
            ax.set_xticklabels(labels, fontsize=6.5)
            ax.set_xlim(-0.6, len(slots) - 0.4)
            ax.set_xlabel(f"{label} ({unit})\n{better} is better", fontsize=8)
            ax.spines[["top", "right"]].set_visible(False)
            vals = []
            for i, s in enumerate(slots):
                d, src = phys[s]

                def rec_(
                    status, v="", s=s, src=src, key=key, label=label, unit=unit, better=better
                ):
                    return _grouped_row(
                        "physics",
                        clip,
                        label,
                        key,
                        s[0],
                        s[1],
                        {"value": float("nan") if v == "" else v, "degenerate": 0, "source": src},
                        unit,
                        better,
                        status,
                        (prov.get(s) or {}).get("mjcf_path", ""),
                    )

                if d is None:
                    _empty_slot(ax, i)
                    out_rows.append(rec_("not run"))
                    continue
                v = d[key]
                if v != v:
                    ax.text(
                        i,
                        0.5,
                        "no contact\nframes",
                        transform=ax.get_xaxis_transform(),
                        rotation=90,
                        ha="center",
                        va="center",
                        fontsize=7,
                        color="#777",
                    )
                    out_rows.append(rec_("no contact frames"))
                    continue
                if not drawable(v):  # an infinite value: never a bar or an axis range
                    _not_available_slot(ax, i, "not finite")
                    out_rows.append(rec_("not finite"))
                    continue
                if d["unstable"]:
                    ax.bar(
                        i,
                        v,
                        facecolor="none",
                        edgecolor=GROUP_COLOUR[s[0]],
                        hatch="xxx",
                        linewidth=1.0,
                        width=0.7,
                    )
                    ax.text(
                        i,
                        0.97,
                        "unstable,\nexcluded",
                        transform=ax.get_xaxis_transform(),
                        ha="center",
                        va="top",
                        fontsize=7,
                        bbox=dict(facecolor="white", edgecolor="none", alpha=0.85),
                    )
                    out_rows.append(rec_(f"unstable, excluded ({d['unstable']})", v))
                    continue
                ax.bar(
                    i,
                    v,
                    color=GROUP_COLOUR[s[0]],
                    hatch="//",
                    edgecolor="white",
                    linewidth=0.8,
                    width=0.7,
                )
                ax.annotate(
                    f"{v:.3g}",
                    (i, v),
                    ha="center",
                    va="bottom",
                    fontsize=9,
                    fontweight="bold",
                    xytext=(0, 2),
                    textcoords="offset points",
                )
                vals.append(v)
                out_rows.append(rec_("plotted", v))
            if vals:
                ax.set_ylim(0, max(vals) * 1.25 if max(vals) > 0 else 1)
        # footer: one line per PD run, from its pd_trajectory.npz
        lines = []
        for s in slots:
            pv = prov[s]
            if phys[s][0] is None:
                lines.append(f"{clip} {s[0]} {s[1]}: not run")
            elif pv is None:
                lines.append(
                    f"{clip} {s[0]} {s[1]}: pd_trajectory.npz missing, gain set / "
                    "smoothing / stride / xml not recorded"
                )
            else:
                lines.append(
                    f"{clip} {s[0]} {s[1]}: gain set {pv['gain_set']}; smoothing "
                    f"{pv['smooth']} frames; stride {pv['stride']}; "
                    f"mjcf {pv['mjcf_path']}; root pinned {pv['root_pinned']}"
                )
        lines.append(
            f"Unstable = max force > {UNSTABLE_FORCE_N:.0f} N or max depth > "
            f"{UNSTABLE_DEPTH_CM:.0f} cm (left out of the axis range). "
            "Contact-frame fraction = "
            "frames with robot-robot contact / frames. Frame 0 excluded from the force mean."
        )
        for i, line in enumerate(lines):
            foot.text(
                0.01,
                0.95 - 0.13 * i,
                line,
                fontsize=6.3,
                ha="left",
                va="top",
                color="#444",
                family="monospace",
            )
    fig.legend(
        handles=[Patch(facecolor=GROUP_COLOUR[m], label=disp(m)) for m in methods]
        + (
            []
            if kinematic_only
            else [Patch(facecolor="#bbb", hatch="//", edgecolor="white", label="PD (root pinned)")]
        ),
        loc="upper right",
        fontsize=8,
        frameon=False,
    )
    out = Path(out_dir) / f"grouped_clip_{clip}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    save_figure(fig, out)
    plt.close(fig)
    cols_ = [
        "group",
        "clip",
        "metric_label",
        "metric",
        "variant",
        "pd_dir",
        "value",
        "unit",
        "better",
        "degenerate",
        "status",
        "mjcf_path",
        "source",
    ]
    with open(out.with_suffix(".csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols_)
        w.writeheader()
        w.writerows(out_rows)
    return out


def _grouped_row(group, clip, label, metric, method, pd_dir, r, unit, better, status, mjcf):
    v = None if r is None else r["value"]
    return {
        "group": group,
        "clip": clip,
        "metric_label": label,
        "metric": metric,
        "variant": method,
        "pd_dir": pd_dir,
        "value": "" if v is None or not drawable(v) else repr(float(v)),
        "unit": unit,
        "better": better,
        "degenerate": "" if r is None else int(r["degenerate"]),
        "status": status,
        "mjcf_path": mjcf,
        "source": (r or {}).get("source", ""),
    }


def demo_rows():
    """SYNTHETIC numbers for testing the layout only. Not results."""
    import random

    random.seed(0)
    rows = []
    for clip in ("DEMO-A", "DEMO-B"):
        for var, base in (("method1", 10), ("method2", 4)):
            for stage in ("kinematic", "pd_pinned_root"):
                for met, unit, better, scale in (
                    ("hand_gap_cm", "cm", "lower", 1.0),
                    ("pen_max_cm", "cm", "lower", 0.8),
                    ("contact_f1", "", "higher", 0.08),
                ):
                    v = (base * scale if scale > 0.5 else 1 - base * scale) * random.uniform(
                        0.9, 1.1
                    )
                    rows.append(
                        dict(
                            clip=clip,
                            variant=var,
                            stage=stage,
                            metric=met,
                            value=v,
                            unit=unit,
                            better=better,
                            degenerate=(met == "contact_f1" and clip == "DEMO-B"),
                            source="SYNTHETIC DEMO",
                        )
                    )
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("csv", nargs="?")
    ap.add_argument("--out", default="charts")
    ap.add_argument("--clip")
    ap.add_argument("--metrics", default="")
    ap.add_argument(
        "--variants", default="all", help="comma list of variants to keep (default: all)"
    )
    ap.add_argument("--demo", action="store_true")
    ap.add_argument(
        "--layout",
        choices=("bars", "panels", "grouped"),
        default="bars",
        help="bars = the original grouped layout (default); panels = one "
        "panel per metric + physics group; grouped = titled Kinematic / "
        "Physics rows",
    )
    ap.add_argument(
        "--reports-dir",
        default="results",
        help="panels: results/<clip>/report.json supplies the scenario header",
    )
    ap.add_argument(
        "--pd-root",
        default=None,
        help="panels: runs root holding <clip>/g1/<method>/pd_on/physics_stats.json",
    )
    ap.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="resolution of the raster outputs (default 300); every layout",
    )
    ap.add_argument(
        "--formats",
        default="png,svg",
        help="comma list of output formats, any of png,svg,pdf (default png,svg); every layout",
    )
    ap.add_argument(
        "--kinematic-only",
        action="store_true",
        help="grouped: draw only the Kinematic row (clips with no PD run)",
    )
    ap.add_argument(
        "--pd-dirs",
        default="pd_scored,pd_scored_holo",
        help="grouped: PD run folders under <clip>/g1/<method>/ (the first is always shown; "
        "later ones only if they exist)",
    )
    ap.add_argument(
        "--pd-flags",
        default=None,
        help='panels: JSON {"<clip>/<method>": {"smooth": N, "stride": K, '
        '"source": "..."}} for the footer '
        "(physics_stats.json does not store them)",
    )
    a = ap.parse_args(argv)
    global SAVE_DPI, SAVE_FORMATS
    SAVE_DPI, SAVE_FORMATS = (
        a.dpi,
        tuple(f.strip().lower() for f in a.formats.split(",") if f.strip()),
    )
    if not SAVE_FORMATS:
        sys.exit("--formats is empty")
    rows = demo_rows() if a.demo else (load(a.csv) if a.csv else sys.exit("give a CSV or --demo"))
    if a.variants != "all":
        keep = [v for v in a.variants.split(",") if v]
        absent = sorted(set(keep) - {r["variant"] for r in rows})
        if absent:
            print(f"WARNING: variants not in the data: {absent}")
        rows = [r for r in rows if r["variant"] in keep]
        if not rows:
            sys.exit("no rows left after --variants")
    warn_pd_equals_kinematic(rows)
    metrics = [m for m in a.metrics.split(",") if m]
    clips = [a.clip] if a.clip else list(OrderedDict.fromkeys(r["clip"] for r in rows))
    if a.layout == "grouped":
        if not a.pd_root and not a.kinematic_only:
            sys.exit("--layout grouped needs --pd-root (or --kinematic-only)")
        methods = [
            v
            for v in (a.variants.split(",") if a.variants != "all" else ["gmr", "omni"])
            if v in GROUP_COLOUR
        ]
        for c in clips:
            out = draw_grouped(
                rows,
                c,
                a.out,
                a.reports_dir,
                a.pd_root,
                methods,
                [d for d in a.pd_dirs.split(",") if d],
                a.kinematic_only,
            )
            print("wrote", out, "and", out.with_suffix(".csv"))
        return
    if a.layout == "panels":
        if not a.pd_root:
            sys.exit("--layout panels needs --pd-root")
        methods = [
            v
            for v in (a.variants.split(",") if a.variants != "all" else ["gmr", "omni"])
            if v in METHOD_COLOUR
        ]
        flags = json.loads(Path(a.pd_flags).read_text()) if a.pd_flags else None
        for c in clips:
            out = draw_panels(rows, c, metrics, a.out, a.reports_dir, a.pd_root, methods, flags)
            if out:
                print("wrote", out, "and", out.with_suffix(".csv"))
        return
    for c in clips:
        out = draw_clip(rows, c, metrics, a.out, "(DEMO DATA)" if a.demo else "")
        if out:
            print("wrote", out)


if __name__ == "__main__":
    from evalkit.tools.__main__ import run

    raise SystemExit(run(main, "plot_metrics"))
