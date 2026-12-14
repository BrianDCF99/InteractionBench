"""Comparison report: run every variant, print labelled tables, write JSON / CSV, and (via
plots.py) the figures.

Every number in the tables, the CSV and the plots is computed from the converted clips; nothing is
typed in. The
keypoint profile, the scope (whole clip / in window), the variant and the fixed height ratio label
every row.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .cli_util import to_jsonable
from .metric_tags import _record, origin_for_key, result_origins, result_tags, tag_for_key, tags_str
from .observations import observation_lines
from .runner import estimate_clip_height_ratio, run_clip, variant_label
from .schemas import report_stamp
from .thresholds import describe_for_metric

PRIMARY_PROFILE = "anatomical"
NAN = float("nan")


@dataclass
class VariantRun:
    clip_id: str
    variant: str  # method, plus "[pd_pinned_root]" for PD runs with the root pinned
    profile: str
    result: dict


PARTNER_NOTE = "partner variant, unverified"


def variant_note(method: str) -> str:
    """'*_partner' runs are labelled unverified: what the partner script changes is not known to
    this repo."""
    return PARTNER_NOTE if "_partner" in method else ""


def variant_display(label: str) -> str:
    return label + " \u2020" if "_partner" in label else label


def source_label(res: dict) -> str:
    """Short source: the last three parts of the run directory (clip/robot/method) or the npz file
    name."""
    src = res["meta"].get("source_file") or ""
    parts = Path(src).parts
    return "/".join(parts[-3:]) if len(parts) > 3 else (src or "n/a")


def run_report(
    clips,
    scn,
    cfg,
    profiles=None,
    ratio_from: str = None,
    height_ratio: float = None,
    source_files=None,
    **run_kw,
) -> list:
    """Run every clip under every keypoint profile with ONE fixed height ratio per clip id.

    The ratio is estimated once per clip id on the reference variant (`ratio_from`, a method name;
    default: the first
    clip of that id) with the default profile, unless `height_ratio` is given, and passed to every
    run of that clip id.
    """
    profiles = list(profiles or cfg.profile_names())
    by_id = {}
    for c in clips:
        by_id.setdefault(c.clip_id, []).append(c)
    runs = []
    srcmap = {id(c): f for c, f in zip(clips, source_files or [None] * len(clips), strict=False)}
    for cid, group in by_id.items():
        ref = next((c for c in group if c.method == ratio_from), group[0])
        ratio = (
            float(height_ratio)
            if height_ratio is not None
            else estimate_clip_height_ratio(ref, cfg)
        )
        src = (
            f"fixed by the caller: {ratio:.3f}"
            if height_ratio is not None
            else f"fixed: value of the reference variant '{ref.method}' "
            f"({ratio:.3f}) for every variant of clip {cid}"
        )
        for c in group:
            for prof in profiles:
                res = run_clip(
                    c,
                    scn[str(cid)] if isinstance(scn, dict) else scn,
                    cfg.with_profile(prof),
                    height_ratio=ratio,
                    height_ratio_source=src,
                    source_file=srcmap.get(id(c)),
                    **run_kw,
                )
                runs.append(VariantRun(cid, variant_label(c), prof, res))
    return runs


# ---------------------------------------------------------------- value access
def get(res: dict, *path, default=NAN):
    node = res
    for k in path:
        if not isinstance(node, dict) or k not in node:
            return default
        node = node[k]
    return node


def fmt(x, nd: int = 3) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    if isinstance(x, bool):
        return "yes" if x else "no"
    return f"{x:.{nd}f}" if isinstance(x, float) else str(x)


def f1_baselines(f) -> dict:
    """F1 of a robot that always touches (AT) and one that never touches (AA), from the cell's own
    counts.
    AT: TP = n_contact, FP = n - n_contact, FN = 0 -> 2 n_c / (n + n_c). AA: TP = 0 -> F1 0. NaN
    when there is no contact frame."""
    n, nc = f["n_frames"], f["n_contact_frames"]
    if not nc or math.isnan(f["f1"]):
        return {"always_touching": NAN, "always_apart": NAN, "best": NAN, "f1_minus_best": NAN}
    at = 2.0 * nc / (n + nc)
    best = max(at, 0.0)
    return {
        "always_touching": at,
        "always_apart": 0.0,
        "best": best,
        "f1_minus_best": f["f1"] - best,
    }


def f1_cell_text(f) -> str:
    """'value (n=contact/frames) [AT a / AA b / d +x]': the word 'degenerate' replaces the value
    when n_contact_frames is 0 or
    all frames. AT / AA = F1 of an always-touching / always-apart robot on the same frames; d = F1
    minus the better of the two."""
    if not f:
        return "n/a"
    shown = "degenerate" if f.get("degenerate") else fmt(f["f1"])
    b = f1_baselines(f)
    base = (
        ""
        if math.isnan(b["best"])
        else f" [AT {b['always_touching']:.2f} / AA {b['always_apart']:.2f} / "
        f"d {b['f1_minus_best']:+.2f}]"
    )
    return f"{shown} (n={f['n_contact_frames']}/{f['n_frames']}){base}"


def _f1_cell(res, scope, tau="tau_0.35") -> str:
    f = get(res, scope, "f1", tau, default=None)
    if not f:
        return "no window" if scope == "in_window" else "n/a"
    return f1_cell_text(f)


def _point(runs) -> str:
    """The hand-gap measurement point the runs of one table share ('wrist origin', 'palm point',
    ...), from meta.hand_gap_point; 'mixed' when they
    differ and 'point not recorded' for a report made before it was recorded."""
    pts = {
        (get(r.result, "meta", "hand_gap_point", "short", default=None) or "point not recorded")
        for r in runs
    }
    return pts.pop() if len(pts) == 1 else "mixed"


def _closeness_text(v) -> str:
    """'at default threshold 0.3 m; closest 30.19 cm, 0 of 74 window frames under, margin -0.19
    cm' (from the success block's added fields)."""
    if not v or "threshold_label" not in v:
        return ""
    if v.get("closest_gap_m") is None:
        return f"{v['threshold_label']}; no finite gap in the window"
    return (
        f"{v['threshold_label']}; closest {v['closest_gap_m'] * 100:.2f} cm, {v['n_frames_under_threshold']} of {v['n_window_frames']} "  # noqa: E501 (retained literal/expectation)
        f"window frames under, margin {v['margin_m'] * 100:+.2f} cm"
    )


def _success_cell(res) -> str:
    s = get(res, "in_window", "success", default=None)
    if not s:
        return "n/a"
    if "distance_std" in s:
        extra = _closeness_text(s["distance_std"])
        return (
            f"dist-std {fmt(s['distance_std']['success'])}, pos-std {fmt(s['position_std']['success'])}"  # noqa: E501 (retained literal/expectation)
            + (f" ({extra})" if extra else "")
        )
    if "distance_duration" in s:
        return f"distance-duration {fmt(s['distance_duration']['success'])}"
    if "distance_share" in s:
        v = s["distance_share"]
        return (
            f"distance-share {fmt(v['success'])} "
            f"({v['n_frames_under_threshold']}/{v['n_window_frames']} window frames; "
            f"needs {v['required_window_frames']})"
        )
    extra = _closeness_text(s["box_surface"])
    return (
        f"surface {fmt(s['box_surface']['success'])}, centre {fmt(s['torso_center']['success'])}"
        + (f" ({extra})" if extra else "")
    )


def _table(title: str, header: list, rows: list) -> str:
    w = [max(len(str(r[i])) for r in [header, *rows]) for i in range(len(header))]

    def line(r):
        return " | ".join(str(c).ljust(w[i]) for i, c in enumerate(r)).rstrip()

    rule = "-+-".join("-" * x for x in w)
    return "\n".join([title, line(header), rule, *[line(r) for r in rows]])


def _pdf_f1_cell(res, tau="tau_0.2", key="f1_wrist_pdf") -> str:
    return f1_cell_text(get(res, "whole_clip", key, tau, default=None))


def _hg(res, blk, *path) -> float:
    return get(res, "hand_gap_definitions", blk, *path)


def hand_gap_text(runs, primary: str = PRIMARY_PROFILE) -> str:
    """Hand gap under each labelled definition (hug: min over four pairs; handshake: right-right),
    wrist link vs hand body."""
    out = []
    for cid in dict.fromkeys(r.clip_id for r in runs):
        P = [
            r
            for r in _primary_runs(runs, cid, primary)
            if get(r.result, "hand_gap_definitions", default=None)
        ]
        if not P:
            continue
        h0 = P[0].result["hand_gap_definitions"]
        rows = []
        for r in P:
            for blk in ("wrist_link", "hand_body", "pdf_wrist_secondary"):
                b = r.result["hand_gap_definitions"][blk]
                if b.get("status") == "not run":
                    rows.append(
                        [
                            variant_display(r.variant),
                            b["label"],
                            "not run: " + b["reason"],
                            "",
                            "",
                            "",
                            "",
                            "",
                        ]
                    )
                    continue
                w, c, z = b["in_window"], b["at_human_closest"], b["robot_closest_whole_clip"]
                rows.append(
                    [
                        variant_display(r.variant),
                        b["label"],
                        _cm(w["robot_mean_m"]),
                        _cm(w["human_mean_m"]),
                        _cm(w["abs_err_vs_scaled_human_mean_m"]),
                        _cm(c["robot_gap_m"]),
                        f"{_cm(c['human_gap_m'])} @ {c['t_s']:.2f} s",
                        f"{_cm(z['gap_m'])} @ {z['t_s']:.2f} s",
                    ]
                )
        out.append(
            "=" * 110 + f"\nHAND GAP DEFINITIONS  clip {cid}  scenario {h0['scenario']}  "
            f"(cm; human reference = {h0['human_reference']})\n" + "=" * 110
        )
        out.append(
            h0["note"] + ".\nHeadline = the first two rows per variant (wrist-link origin "
            "and hand-body origin, both labelled); the PDF wrist definition "
            "is SECONDARY. Robot gaps are raw link origins (no palm offset)."
        )
        out.append(
            _table(
                "HG. hand gap by definition",
                [
                    "variant",
                    "definition",
                    "robot mean (win)",
                    "human mean (win)",
                    "|robot - scaled human| (win)",
                    "robot gap at human-closest",
                    "human gap at its closest",
                    "robot closest in clip",
                ],
                rows,
            )
        )
    return "\n\n".join(out)


def _hh(res, *path) -> float:
    return get(res, "hug_diagnostics", "hand_to_hand", "whole_clip_and_closest", *path)


def summary_table(runs, primary: str = PRIMARY_PROFILE) -> str:
    """ONE table per clip: gaps, penetration, wrist-in-torso and contact F1 at 0.2 / 0.35 / 0.5
    (whole clip and in window, each with
    n_contact_frames/n_frames), one row per variant, with the source of every variant. Cells are
    separated by ' | '."""
    out, notes = [], False
    for cid in dict.fromkeys(r.clip_id for r in runs):
        P = [r for r in runs if r.clip_id == cid and r.profile == primary]
        rows = []
        for r in P:
            pen = _worse(
                [
                    get(
                        r.result,
                        "whole_clip",
                        "foot_floor_penetration",
                        rob,
                        "headline_true_sole",
                        "max_depth_cm",
                    )
                    for rob in ("robot1", "robot2")
                ]
            )
            notes = notes or bool(variant_note(r.result["meta"]["method"]))
            rows.append(
                [
                    variant_display(r.variant),
                    source_label(r.result),
                    fmt(get(r.result, "in_window", "hand_gap", "in_window", "robot_mean_m")),
                    fmt(_hh(r.result, "in_window", "robot_mean_m")),
                    fmt(_hh(r.result, "at_human_closest", "robot_gap_m")),
                    fmt(_hg(r.result, "wrist_link", "in_window", "robot_mean_m")),
                    fmt(_hg(r.result, "hand_body", "in_window", "robot_mean_m")),
                    fmt(_hg(r.result, "wrist_link", "at_human_closest", "robot_gap_m")),
                    fmt(_hg(r.result, "hand_body", "at_human_closest", "robot_gap_m")),
                    fmt(pen),
                    fmt(get(r.result, "in_window", "wrist_in_torso", "robot", "share_any_wrist")),
                    *[
                        _f1_cell(r.result, "whole_clip", t)
                        for t in ("tau_0.2", "tau_0.35", "tau_0.5")
                    ],
                    *[
                        _f1_cell(r.result, "in_window", t)
                        for t in ("tau_0.2", "tau_0.35", "tau_0.5")
                    ],
                    _pdf_f1_cell(r.result),
                    _pdf_f1_cell(r.result, key="f1_wrist_pdf_any_pair"),
                ]
            )
        m0 = P[0].result["meta"]
        out.append(
            _table(
                f"SUMMARY  clip {cid}  scenario {m0['scenario']}  keypoint "
                f"profile: {primary}  height ratio {m0['height_ratio_robot_over_human']:.3f} "
                f"({m0['height_ratio_source']})\n"
                "F1 cells are value (n_contact_frames/n_frames); 'degenerate' replaces the value when n_contact_frames is 0 or all frames (an "  # noqa: E501 (retained literal/expectation)
                "always-touching robot would also score 1.0); whole = whole clip, win = inside the human contact window; penetration = max depth "  # noqa: E501 (retained literal/expectation)
                "of the true sole, worse robot; HAND GAP columns: hug = min over the four wrist pairs, handshake = right-right; wrist-link and hand-body "  # noqa: E501 (retained literal/expectation)
                f"origins are two labelled definitions, NEITHER is a palm point (details: HAND GAP DEFINITIONS; the PDF wrist definition is secondary). "  # noqa: E501 (retained literal/expectation)
                f"Hand gap measured at the robot's {_point(P)} (human: SMPL wrist joint)",
                [
                    "variant",
                    "source",
                    f"wrist-to-box gap m (win) [{_point(P)}]",
                    f"hand-to-hand gap m (win) [{_point(P)}, min4, hug only]",
                    f"hand-to-hand gap m (human-closest) [{_point(P)}, min4, hug only]",
                    "HAND GAP m (win) WRIST-link origin",
                    "HAND GAP m (win) HAND-BODY (rubber_hand) origin",
                    "HAND GAP m (human-closest) WRIST link",
                    "HAND GAP m (human-closest) HAND body",
                    "pen. max cm",
                    "wrist-in-torso (win)",
                    "F1@0.2 whole",
                    "F1@0.35 whole",
                    "F1@0.5 whole",
                    "F1@0.2 win",
                    "F1@0.35 win",
                    "F1@0.5 win",
                    "PDF wrist F1@0.2 whole (LL+RR)",
                    "PDF wrist F1@0.2 whole (any pair)",
                ],
                rows,
            )
        )
    if notes:
        out.append(
            f"\u2020 {PARTNER_NOTE}: what *_partner changes is not verified "
            "(REPORTED: in omni_partner, p2 is retargeted with holosoma_partner_retarget.py)"
        )
    return "\n".join(out)


def _worse(vals):
    v = [x for x in vals if isinstance(x, (int, float)) and not math.isnan(x)]
    return max(v) if v else NAN


def reproduction_text(runs, expect: tuple = None, primary: str = PRIMARY_PROFILE) -> str:
    """Does this repo reproduce a REPORTED F1? expect = (method, tau, value), e.g. ('gmr', 0.2,
    0.586) from the PDF."""
    if not expect:
        return ""
    method, tau, want = expect
    key = f"tau_{tau:g}"
    out = [
        f"REPRODUCTION CHECK: REPORTED in the PDF, {method} contact F1 at "
        f"tau {tau:g} m = {want:.3f}. The clip, scenario and frame rate behind "
        "that number are not stated, so every clip in this report is shown."
    ]
    for cid in dict.fromkeys(r.clip_id for r in runs):
        rs = [r for r in runs if r.clip_id == cid and r.variant == method]
        if not rs:
            out.append(f"  clip {cid}: no variant named {method!r} in this report")
            continue
        for r in sorted(rs, key=lambda x: (x.profile != primary, x.profile)):
            f = get(r.result, "whole_clip", "f1_wrist_pdf", key, default=None)
            if not f:
                continue
            if math.isnan(f["f1"]):
                verdict = (
                    "NOT EVALUABLE here: the human has no contact frames at tau "
                    f"{tau:g} (n_contact_frames = {f['n_contact_frames']})"
                )
            else:
                verdict = (
                    "REPRODUCES (to 3 decimals)"
                    if round(f["f1"], 3) == round(want, 3)
                    else f"does NOT reproduce (differs by {abs(f['f1'] - want):.3f})"
                )
            bp = get(r.result, "whole_clip", "f1_wrist_pdf", "by_pair", default={})
            pairs = ", ".join(f"{k} {f1_cell_text(v[key])}" for k, v in bp.items())
            sc = get(r.result, "whole_clip", "f1", key, default=None)
            out.append(
                f"  clip {cid} "
                f"[{r.profile}{'' if r.profile == primary else ', secondary'}]: "
                "PDF definition (wrist-to-wrist, LL+RR, "
                f"whole clip) = {f1_cell_text(f)} -> {verdict}; by pair: {pairs}"
                + (
                    f"; scenario pair ({get(r.result, 'scenario', 'scenario')}) "
                    f"= {f1_cell_text(sc)}"
                    if sc
                    else ""
                )
                + "; see the PDF WRIST-TO-WRIST section for LR / RL / any-pair"
            )
    out.append(
        "  If it does not reproduce, candidate reasons (GUESS, not "
        "tested): a different clip or scenario; the PDF number may use "
        "one hand pair or "
        "native 59.94 fps frames (this report uses the stride-resampled "
        "clip); a different wrist link (see the profile rows); or a different "
        "human source than hs_data. Check these against the script that produced the PDF value."
    )
    return "\n".join(out)


def _primary_runs(runs, cid, primary):
    return [r for r in runs if r.clip_id == cid and r.profile == primary]


def _cm(x) -> str:
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x * 100:.2f}"


def hug_diagnostics_text(runs, existing: dict = None, primary: str = PRIMARY_PROFILE) -> str:
    """HUMAN distances behind the hug trigger, trigger sweep, labelled alternative triggers, and
    hand-to-hand gaps.
    existing: {method: parsed metrics.json} for the side-by-side hand-gap comparison."""
    existing = existing or {}
    out = []
    for cid in dict.fromkeys(r.clip_id for r in runs):
        P = [
            r
            for r in _primary_runs(runs, cid, primary)
            if get(r.result, "hug_diagnostics", default=None)
        ]
        if not P:
            continue
        hd, fps = P[0].result["hug_diagnostics"], P[0].result["meta"]["fps"]
        out.append(
            "=" * 110 + f"\nHUG DIAGNOSTICS  clip {cid}  (human distances, unscaled "
            f"metres, fps {fps:g}; the same for every variant)\n" + "=" * 110
        )
        rows = []
        for k, v in hd["human_distance"].items():
            b = v["n_frames_below"]
            rows.append(
                [
                    k,
                    fmt(v["min_m"]),
                    fmt(v["median_m"]),
                    fmt(v["max_m"]),
                    f"{v['closest_frame']} ({v['closest_t_s']:.2f} s)",
                    *[
                        (f"{b[t]}/{v['n_frames']}" if t in b else "n/a (tau not computed)")
                        for t in ("tau_0.2", "tau_0.35", "tau_0.5")
                    ],
                ]
            )
        out.append(
            _table(
                "H1. human distance per series (the trigger and the F1 label use the first row)",
                [
                    "series",
                    "min m",
                    "median m",
                    "max m",
                    "closest frame (time)",
                    "frames < 0.2 m",
                    "frames < 0.35 m",
                    "frames < 0.5 m",
                ],
                rows,
            )
        )
        for k, v in hd["human_distance"].items():
            tl = v["timeline"]
            out.append(
                f"  {k} over time (frame:m): "
                + "  ".join(f"{f}:{d:.2f}" for f, d in zip(tl["frames"], tl["d_m"], strict=False))
            )
        cw = hd["current_trigger_window"]
        span = (
            f"window frames {cw['start_frame']}-{cw['end_frame']} "
            f"({cw['start_s']:.2f}-{cw['end_s']:.2f} s), "
            f"{cw['n_window_frames']}/{cw['n_frames']} frames"
            if cw["n_windows"]
            else f"NO window (0/{cw['n_frames']} frames)"
        )
        out.append(
            f"CURRENT TRIGGER (scenario): wrist-to-box tau {cw['tau_m']:g} m, "
            f"k {cw['k_frames']} -> {span}"
            + (
                "  ** DEGENERATE: the window is the whole clip **"
                if cw["covers_whole_clip"]
                else ""
            )
        )
        ws = P[0].result.get("window_sensitivity")
        if ws:
            out.append(
                f"SCENARIO SWEEP (taus {ws['taus_m']}, ks {ws['ks_frames']}): {ws['summary']}"
            )
        for series, grid in hd["sweep"].items():
            ks = sorted({g["k_frames"] for g in grid})
            rows = []
            for tau in sorted({g["tau_m"] for g in grid}):
                cells = {g["k_frames"]: g for g in grid if g["tau_m"] == tau}
                rows.append(
                    [
                        f"{tau:g}",
                        *[
                            f"{cells[k]['n_window_frames']}/{hd['current_trigger_window']['n_frames']}"
                            f" in {cells[k]['n_windows']} win"
                            + (" WHOLE" if cells[k]["covers_whole_clip"] else "")
                            for k in ks
                        ],
                    ]
                )
            out.append(
                _table(
                    f"H2. trigger sweep on the human {series}: window frames / clip "
                    "frames (and window count) per tau (rows) and k (columns)",
                    ["tau m", *[f"k={k}" for k in ks]],
                    rows,
                )
            )
        trig_notes = {
            t["name"]: f"tau {t['tau_m']:.3f} m, k {t['k_frames']}: {t['tau_source']}"
            for t in hd["triggers"]
        }
        rows = []
        for r in P:
            for t in r.result["hug_diagnostics"]["triggers"]:
                fi = t.get("f1_in_window") or {}
                rows.append(
                    [
                        variant_display(r.variant),
                        t["name"],
                        f"{t['tau_m']:.3f}",
                        (
                            f"{t['start_frame']}-{t['end_frame']} "
                            f"({t['start_s']:.2f}-{t['end_s']:.2f} s)"
                            if t["n_windows"]
                            else "none"
                        ),
                        f"{t['n_window_frames']}/{t['n_frames']}"
                        + (" WHOLE" if t["covers_whole_clip"] else ""),
                        *[
                            f1_cell_text(fi.get(f"tau_{x:g}")) if fi else "no window"
                            for x in r.result["meta"]["f1_taus_m"]
                        ],
                        f1_cell_text(t["f1_whole_clip_at_trigger_tau"]),
                        fmt(t["hand_to_hand"]["robot_mean_m"]),
                        (
                            f"{t['window_closest_t_s']:.2f}"
                            if t.get("window_closest_t_s") is not None
                            else "n/a"
                        ),
                        f"{t['series_closest_t_s']:.2f}",
                    ]
                )
        out.append(
            _table(
                "H3. ALTERNATIVE TRIGGERS (the current one stays as a labelled "
                "row; hand-to-hand rows are CANDIDATES, no headline changes)   "
                "F1 columns: in-window at the label tau, on the trigger's own "
                "series. 'F1 whole @ trigger tau' is a DIAGNOSTIC, never a headline "
                "(a tiny trigger tau, e.g. 0.01 m, leaves almost no contact "
                "frames). Every F1 cell shows AT / AA (always-touching / "
                "always-apart F1) "
                "and d = F1 minus the better baseline",
                [
                    "variant",
                    "trigger",
                    "tau m",
                    "window frames (start-end)",
                    "n window",
                    "F1@0.2 win",
                    "F1@0.35 win",
                    "F1@0.5 win",
                    "F1 whole @ trigger tau [diagnostic]",
                    "hand-to-hand gap m (win)",
                    "closest in window s",
                    "closest in clip s",
                ],
                rows,
            )
        )
        hs = hd["sweep"].get("hand_to_hand_min4")
        if hs:
            hrows = [
                [
                    f"{g['tau_m']:g}",
                    g["k_frames"],
                    g["n_windows"],
                    f"{g['n_window_frames']}/{hd['current_trigger_window']['n_frames']}",
                    (f"{g['start_frame']}-{g['end_frame']}" if g["n_windows"] else "none"),
                    (f"{g['start_s']:.2f}-{g['end_s']:.2f}" if g["n_windows"] else "none"),
                    (
                        f"{g['window_closest_t_s']:.2f}"
                        if g["window_closest_t_s"] is not None
                        else "n/a"
                    ),
                    f"{g['series_closest_t_s']:.2f} ({g['series_closest_m']:.3f} m)",
                ]
                for g in hs
            ]
            out.append(
                _table(
                    "H5. HAND-TO-HAND TRIGGER SWEEP on the HUMAN "
                    "min-over-four-wrist-pairs distance (tau 0.03-0.20 m, k 3/5/10): "
                    "window start / end / closest time",
                    [
                        "tau m",
                        "k",
                        "n windows",
                        "window frames",
                        "frames (start-end)",
                        "start-end s",
                        "closest in window s",
                        "closest in clip s (distance)",
                    ],
                    hrows,
                )
            )
        out += [f"  {k}: {v}" for k, v in trig_notes.items()]
        out.append(
            "  note: in-window F1 is degenerate by construction whenever the "
            "label tau >= the window tau (every window frame is then a "
            "human contact frame); the whole-clip F1 at the trigger tau is the informative one."
        )
        rows = []
        for r in P:
            h = r.result["hug_diagnostics"]["hand_to_hand"]["whole_clip_and_closest"]
            w, c = h["in_window"], h["at_human_closest"]
            ex = (existing.get(r.result["meta"]["method"]) or {}).get("hand_gap") or {}
            rows.append(
                [
                    variant_display(r.variant),
                    fmt(get(r.result, "in_window", "hand_gap", "in_window", "robot_mean_m")),
                    _cm(w["robot_mean_m"]),
                    _cm(w["abs_err_vs_scaled_human_mean_m"]),
                    _cm(w["abs_err_vs_unscaled_human_mean_m"]),
                    f"{c['t_s']:.2f}",
                    _cm(c["human_gap_m"]),
                    _cm(c["human_gap_scaled_m"]),
                    _cm(c["robot_gap_m"]),
                    f"{_cm(h['robot_closest_whole_clip']['gap_m'])} @ "
                    f"{h['robot_closest_whole_clip']['t_s']:.2f} s",
                    *[
                        fmt(ex.get(k), 2) if ex else "n/a"
                        for k in (
                            "mean_abs_err_cm",
                            "contact_t_s",
                            "contact_human_gap_cm",
                            "contact_human_gap_scaled_cm",
                            "contact_robot_gap_cm",
                        )
                    ],
                ]
            )
        out.append(
            _table(
                f"H4. HAND-TO-HAND GAP (min over LL, RR, LR, RL wrist pairs; measured at the {_point(P)}), cm unless stated. "  # noqa: E501 (retained literal/expectation)
                "First column is the existing wrist-to-BOX gap in m (win), labelled as such. Last five columns are the existing metrics.json "  # noqa: E501 (retained literal/expectation)
                "hand_gap (REPORTED, definition not verified; its n_samples is small)",
                [
                    "variant",
                    f"wrist-to-box gap m (win) [{_point(P)}]",
                    f"hand-to-hand robot mean (win) [{_point(P)}]",
                    "|robot - scaled human| (win)",
                    "|robot - human| (win)",
                    "human-closest t s",
                    "human gap",
                    "human gap x ratio",
                    "robot gap (at human-closest)",
                    "robot closest in clip (cm @ s)",
                    "json mean_abs_err_cm",
                    "json contact_t_s",
                    "json human gap cm",
                    "json human gap scaled cm",
                    "json robot gap cm",
                ],
                rows,
            )
        )
    return "\n\n".join(out)


def pdf_wrist_text(
    runs,
    existing_unused=None,
    primary: str = PRIMARY_PROFILE,
    tau: float = 0.2,
    expect: tuple = None,
) -> str:
    """Wrist-to-wrist F1 for each hand-pair choice, with the human closest distance per pair."""
    key = f"tau_{tau:g}"
    out = []
    for cid in dict.fromkeys(r.clip_id for r in runs):
        P = _primary_runs(runs, cid, primary)
        if not P or not get(P[0].result, "whole_clip", "f1_wrist_pdf", default=None):
            continue
        if key not in next(iter(P[0].result["whole_clip"]["f1_wrist_pdf"]["by_pair"].values()), {}):
            out.append(
                f"PDF WRIST-TO-WRIST F1  clip {cid}: tau {tau:g} m was not computed (the F1 taus in use are {P[0].result['meta']['f1_taus_m']}); this section is skipped"  # noqa: E501 (retained literal/expectation)
            )
            continue
        out.append(
            "=" * 110 + f"\nPDF WRIST-TO-WRIST F1  clip {cid}  tau {tau:g} m  (whole "
            f"clip, profile {primary})\n" + "=" * 110
        )
        out.append(
            "PDF text (REPORTED, docs/metrics.pdf 4.3): d = ||p_h1,wrist - "
            "p_h2,wrist||, 'micro-averaged over all frames and both hand pairs'. "
            "The text does not say which wrist of each agent, so LL+RR, "
            "LR+RL and the others all fit it (GUESS which one the 0.586 used)."
        )
        st = P[0].result["whole_clip"]["f1_wrist_pdf"]["pair_stats"]
        out.append(
            _table(
                "P1. human wrist-to-wrist distance per pair (same for every variant)",
                [
                    "pair",
                    "human closest m",
                    "closest at",
                    "human median m",
                    f"human frames < {tau:g} m",
                ],
                [
                    [
                        n.replace("_", "-"),
                        fmt(v["human"]["min_m"]),
                        f"frame {v['human']['closest_frame']} ({v['human']['closest_t_s']:.2f} s)",
                        fmt(v["human"]["median_m"]),
                        (
                            f"{v['human']['n_frames_below'][key]}/{v['human']['n_frames']}"
                            if key in v["human"]["n_frames_below"]
                            else "n/a (tau not computed)"
                        ),
                    ]
                    for n, v in st.items()
                ],
            )
        )
        names = [
            ("LL", "left_left"),
            ("RR", "right_right"),
            ("LR", "left_right"),
            ("RL", "right_left"),
        ]
        choices = list(P[0].result["whole_clip"]["f1_wrist_pdf"]["pair_choices"])
        rows = []
        for r in P:
            f = r.result["whole_clip"]["f1_wrist_pdf"]
            row = [
                variant_display(r.variant),
                *[f1_cell_text(f["by_pair"][n][key]) for _, n in names],
                *[f1_cell_text(f["pair_choices"][c][key]) for c in choices],
                f1_cell_text(
                    get(r.result, "whole_clip", "f1_wrist_pdf_any_pair", key, default=None)
                ),
            ]
            rows.append(row)
        out.append(
            _table(
                f"P2. PDF wrist F1@{tau:g} per pair choice (value (n_contact_frames/n_frames))",
                [
                    "variant",
                    *[a for a, _ in names],
                    *[c.split(" (")[0] for c in choices],
                    "PDF wrist F1 (any pair) = min over the four",
                ],
                rows,
            )
        )
        if expect:
            method, etau, want = expect
            if abs(etau - tau) < 1e-9:
                lines = []
                for r in (x for x in P if x.variant == method):
                    f = r.result["whole_clip"]["f1_wrist_pdf"]
                    cells = {
                        **{a: f["by_pair"][n][key] for a, n in names},
                        **{c.split(" (")[0]: f["pair_choices"][c][key] for c in choices},
                        "any pair (min of four)": get(
                            r.result, "whole_clip", "f1_wrist_pdf_any_pair", key, default=None
                        ),
                    }
                    for label, c in cells.items():
                        if c["degenerate"] and c["n_contact_frames"] == 0:
                            v = "NOT EVALUABLE (no human contact frames at this tau)"
                        elif c["degenerate"]:
                            same = round(c["f1"], 3) == round(want, 3)
                            agree = "matches" if same else "differs from"
                            v = (
                                f"degenerate; value {fmt(c['f1'])} "
                                f"({agree} "
                                f"{want:.3f}, but uninformative)"
                            )
                        else:
                            v = (
                                "REPRODUCES to 3 decimals"
                                if round(c["f1"], 3) == round(want, 3)
                                else f"does NOT reproduce (differs by {abs(c['f1'] - want):.3f})"
                            )
                        lines.append(
                            f"  {method} {label:<24} F1 {fmt(c['f1'])} "
                            f"(n={c['n_contact_frames']}/{c['n_frames']}) -> {v}"
                        )
                out.append(
                    f"P3. REPRODUCTION of the REPORTED {method} F1@{etau:g} = "
                    f"{want:.3f} under each pair choice:\n"
                    + ("\n".join(lines) or f"  no variant {method!r}")
                )
    return "\n\n".join(out)


def penetration_text(runs, existing: dict = None, primary: str = PRIMARY_PROFILE) -> str:
    """Inter-robot penetration: worst link pairs, radii (estimates unless labelled), exclusion
    status, metrics.json beside ours."""
    existing = existing or {}
    out = []
    for cid in dict.fromkeys(r.clip_id for r in runs):
        P = [
            r
            for r in _primary_runs(runs, cid, primary)
            if get(r.result, "whole_clip", "inter_robot_penetration_detail", default=None)
        ]
        if not P:
            continue
        out.append(
            "=" * 110 + f"\nINTER-ROBOT PENETRATION DIAGNOSTICS  clip {cid}  (sphere per "
            "link origin; radii are ESTIMATES unless labelled VERIFIED)\n" + "=" * 110
        )
        rows = []
        for r in P:
            ir = r.result["whole_clip"]["inter_robot_penetration"]
            dt = r.result["whole_clip"]["inter_robot_penetration_detail"]
            ex = existing.get(r.result["meta"]["method"]) or {}
            e1 = (ex.get("robot_penetration") or {}).get("max_depth_cm")
            e2 = (ex.get("robot_robot_penetration") or {}).get("deepest_cm")
            for tag, w in (
                ("worst overall", dt["worst_pair_all"]),
                ("worst excluded", dt["worst_excluded_pair"]),
                ("worst non-excluded", dt["worst_non_excluded_pair"]),
            ):
                if not w:
                    rows.append(
                        [variant_display(r.variant), tag, "none", "", "", "", "", "", "", ""]
                    )
                    continue
                rows.append(
                    [
                        variant_display(r.variant),
                        tag,
                        f"{w['robot1_link']} x {w['robot2_link']}",
                        f"{w['radius1_m']:.3f} {w['radius1_label']} + "
                        f"{w['radius2_m']:.3f} {w['radius2_label']}",
                        f"{w['max_depth_cm']:.2f}",
                        f"{w['centre_distance_cm_at_max']:.2f}",
                        f"{w['frame']} ({w['t_s']:.2f} s)",
                        "yes" if w["excluded"] else "no",
                        str(w["n_frames_overlapping"]),
                        (
                            f"ours {fmt(ir['inter_robot_penetration_max_depth_cm'], 2)} / all "
                            f"pairs {fmt(ir['inter_robot_penetration_max_depth_cm_unexcluded'], 2)}"
                            + (
                                f"; json {e2:.2f}/{e1:.2f}"
                                if tag == "worst overall" and e2 is not None and e1 is not None
                                else ""
                            )
                        )
                        if tag == "worst overall"
                        else "",
                    ]
                )
        out.append(
            _table(
                "Q1. worst link pairs (depth = r1 + r2 - centre distance), cm",
                [
                    "variant",
                    "which",
                    "robot1 link x robot2 link",
                    "radii m (label)",
                    "depth cm",
                    "centre dist cm",
                    "frame (time)",
                    "excluded?",
                    "frames overlapping",
                    "headline: ours tolerance / all pairs; json deepest_cm / max_depth_cm",
                ],
                rows,
            )
        )
        dt0 = P[0].result["whole_clip"]["inter_robot_penetration_detail"]
        ir0 = P[0].result["whole_clip"]["inter_robot_penetration"]
        out.append(
            f"Excluded set ({dt0['n_excluded_pairs']} link pairs, tolerance "
            f"{ir0['contact_tolerance_cm']:g} cm): wrist link x torso links "
            "in both directions. "
            "Any other overlapping pair counts from depth > 0. The headline "
            "equals the all-pairs value exactly when the worst pair is not excluded."
        )
        for r in P:
            es = r.result["whole_clip"].get("inter_robot_penetration_exclusion_sets")
            if es:
                w1, w2 = (
                    es["set1"]["worst_non_excluded_pair"],
                    es["set2"]["worst_non_excluded_pair"],
                )

                def nm(w):
                    return (
                        f"{w['robot1_link']} x {w['robot2_link']} {w['max_depth_cm']:.2f} cm"
                        if w
                        else "none"
                    )

                def always(key, es=es):
                    return (es["always_counted"].get(key) or {}).get("max_depth_cm")

                out.append(
                    f"  {variant_display(r.variant)}: EXCLUSION SETS  set 1 "
                    "(wrist_yaw x torso) headline "
                    f"{fmt(es['set1']['inter_robot_penetration_max_depth_cm'], 2)} cm, "
                    f"worst counted pair {nm(w1)};  set 2 (+ rubber_hand x torso) "
                    "headline "
                    f"{fmt(es['set2']['inter_robot_penetration_max_depth_cm'], 2)} cm, "
                    f"worst counted pair {nm(w2)};  hand x head "
                    f"{fmt(always('hand_x_head'), 2)} "
                    "cm and hand x hand "
                    f"{fmt(always('hand_x_hand'), 2)} "
                    "cm are counted in both"
                )
        for r in P:
            dt = r.result["whole_clip"]["inter_robot_penetration_detail"]
            out.append(
                f"  {variant_display(r.variant)}: worst pair is "
                f"{'EXCLUDED' if dt['worst_pair_is_excluded'] else 'NOT excluded'}; "
                "top pairs: "
                + "; ".join(
                    f"{t['robot1_link']} x {t['robot2_link']} {t['max_depth_cm']:.2f} cm"
                    + (" [excl]" if t["excluded"] else "")
                    for t in dt["top_pairs"]
                )
            )
        if any(existing.get(r.result["meta"]["method"]) for r in P):
            out.append(
                "  metrics.json: REPORTED, mesh-based with its own definition "
                "(dist_cap_cm, native 59.94 fps frames); "
                "no equivalence with the sphere approximation is claimed."
            )
    return "\n\n".join(out)


def warnings_text(runs, primary: str = PRIMARY_PROFILE) -> str:
    out = ["WARNINGS (primary profile)"]
    for r in runs:
        if r.profile == primary and r.result.get("warnings"):
            out += [
                f"  clip {r.clip_id} {variant_display(r.variant)}: {w}"
                for w in r.result["warnings"]
            ]
    return "\n".join(out) if len(out) > 1 else ""


def comparison_tables(runs, primary: str = PRIMARY_PROFILE) -> str:
    """Labelled text tables. Each title names the profile and the scope; F1 cells carry
    n_contact_frames / n_frames."""
    out = []
    ids = list(dict.fromkeys(r.clip_id for r in runs))
    for cid in ids:
        P = [r for r in runs if r.clip_id == cid and r.profile == primary]
        S = [r for r in runs if r.clip_id == cid and r.profile != primary]
        m0 = P[0].result["meta"]
        head = (
            f"clip {cid}  scenario {m0['scenario']}  height "
            f"ratio {m0['height_ratio_robot_over_human']:.3f} "
            f"({m0['height_ratio_source']})"
        )
        out.append("=" * 110 + f"\n{head}\n" + "=" * 110)
        out.append(
            _table(
                f"A. IN-WINDOW (human contact window)   profile: {primary}   scope: in_window",
                [
                    "variant",
                    f"wrist-to-box gap mean m [{_point(P)}]",
                    f"wrist-to-box gap hold m [{_point(P)}]",
                    "|gap-human| m",
                    "wrist-in-torso robot",
                    "(human)",
                    "success",
                    "F1@0.35 in-window",
                ],
                [
                    [
                        variant_display(r.variant),
                        fmt(get(r.result, "in_window", "hand_gap", "in_window", "robot_mean_m")),
                        fmt(get(r.result, "in_window", "hand_gap", "hold", "robot_mean_m")),
                        fmt(
                            get(
                                r.result,
                                "in_window",
                                "hand_gap",
                                "in_window",
                                "abs_error_vs_human_mean_m",
                            )
                        ),
                        fmt(
                            get(r.result, "in_window", "wrist_in_torso", "robot", "share_any_wrist")
                        ),
                        fmt(
                            get(
                                r.result,
                                "in_window",
                                "wrist_in_torso",
                                "human_baseline",
                                "share_any_wrist",
                            )
                        ),
                        _success_cell(r.result),
                        _f1_cell(r.result, "in_window"),
                    ]
                    for r in P
                ],
            )
        )
        out.append(
            _table(
                "B. WHOLE CLIP: contact and spatial relationship   profile: "
                f"{primary}   scope: whole_clip   (F1 cell: value (n_contact_frames/n_frames))",
                [
                    "variant",
                    "F1@0.2",
                    "F1@0.35",
                    "F1@0.5",
                    "contact pres.",
                    "AWD cross m",
                    "AWD full m",
                    "PDF wrist F1@0.2 (LL+RR)",
                    "PDF wrist F1@0.2 (any pair)",
                ],
                [
                    [
                        variant_display(r.variant),
                        _f1_cell(r.result, "whole_clip", "tau_0.2"),
                        _f1_cell(r.result, "whole_clip", "tau_0.35"),
                        _f1_cell(r.result, "whole_clip", "tau_0.5"),
                        fmt(
                            get(
                                r.result,
                                "whole_clip",
                                "contact_preservation",
                                "contact_preservation_frac",
                            )
                        ),
                        fmt(get(r.result, "whole_clip", "awd", "awd_cross_m")),
                        fmt(get(r.result, "whole_clip", "awd", "awd_full_m")),
                        _pdf_f1_cell(r.result),
                        _pdf_f1_cell(r.result, key="f1_wrist_pdf_any_pair"),
                    ]
                    for r in P
                ],
            )
        )
        rows = []
        for r in P:
            for rob in ("robot1", "robot2"):
                pen = get(r.result, "whole_clip", "foot_floor_penetration", rob, default={})
                h = pen.get("headline_true_sole", {})
                d = pen.get("secondary_duration_tol0_true_sole", {})
                p = pen.get("secondary_pdf_literal_link_origin", {})
                sk = get(r.result, "whole_clip", "foot_skating", rob, default={})
                sp = sk.get("primary_pdf_definition", {})
                rows.append(
                    [
                        variant_display(r.variant),
                        rob,
                        fmt(h.get("max_depth_cm")),
                        fmt(h.get("median_depth_cm")),
                        fmt(h.get("mean_depth_cm")),
                        fmt(h.get("frac_deeper_than_1cm")),
                        fmt(d.get("duration_frac")) + (" (noise)" if d.get("noise_level") else ""),
                        fmt(p.get("max_depth_cm")),
                        fmt(sp.get("skating_duration_frac")),
                        fmt(sp.get("skating_max_vel_cm_s"), 1),
                        fmt(
                            (sk.get("secondary_diagnostics") or {})
                            .get("speed_distribution_near_ground", {})
                            .get("p95_cm_s"),
                            1,
                        ),
                    ]
                )
        out.append(
            _table(
                "C. FOOT-FLOOR AND SKATING   foot height: true per-frame sole z  "
                " scope: whole_clip   (columns 3-6 headline; 7-8 secondary)",
                [
                    "variant",
                    "robot",
                    "depth max cm",
                    "median cm",
                    "mean cm",
                    "frames >1 cm",
                    "dur tol0 [sec]",
                    "link-origin max cm [sec]",
                    "skating dur (PDF)",
                    "max cm/s",
                    "p95 cm/s [sec]",
                ],
                rows,
            )
        )
        out.append(
            _table(
                "D. INTER-ROBOT PENETRATION (sphere approximation)   scope: "
                "whole_clip   set 1 = wrist_yaw x torso excluded (headline, as before); "
                "set 2 = set 1 + rubber_hand x torso excluded; hand x head and "
                "hand x hand are counted in both",
                [
                    "variant",
                    "set 1 max depth cm (tol)",
                    "set 1 frames",
                    "set 2 max depth cm (tol)",
                    "set 2 frames",
                    "hand x head max cm",
                    "hand x hand max cm",
                    "max depth cm (all pairs)",
                    "frames (all pairs)",
                    "tolerance cm",
                ],
                [
                    [
                        variant_display(r.variant),
                        fmt(
                            get(
                                r.result,
                                "whole_clip",
                                "inter_robot_penetration",
                                "inter_robot_penetration_max_depth_cm",
                            )
                        ),
                        fmt(
                            get(
                                r.result,
                                "whole_clip",
                                "inter_robot_penetration",
                                "n_inter_robot_penetration_frames",
                            )
                        ),
                        fmt(
                            get(
                                r.result,
                                "whole_clip",
                                "inter_robot_penetration_exclusion_sets",
                                "set2",
                                "inter_robot_penetration_max_depth_cm",
                            )
                        ),
                        fmt(
                            get(
                                r.result,
                                "whole_clip",
                                "inter_robot_penetration_exclusion_sets",
                                "set2",
                                "n_inter_robot_penetration_frames",
                            )
                        ),
                        fmt(
                            get(
                                r.result,
                                "whole_clip",
                                "inter_robot_penetration_exclusion_sets",
                                "always_counted",
                                "hand_x_head",
                                "max_depth_cm",
                            )
                        ),
                        fmt(
                            get(
                                r.result,
                                "whole_clip",
                                "inter_robot_penetration_exclusion_sets",
                                "always_counted",
                                "hand_x_hand",
                                "max_depth_cm",
                            )
                        ),
                        fmt(
                            get(
                                r.result,
                                "whole_clip",
                                "inter_robot_penetration",
                                "inter_robot_penetration_max_depth_cm_unexcluded",
                            )
                        ),
                        fmt(
                            get(
                                r.result,
                                "whole_clip",
                                "inter_robot_penetration",
                                "n_inter_robot_penetration_frames_unexcluded",
                            )
                        ),
                        fmt(
                            get(
                                r.result,
                                "whole_clip",
                                "inter_robot_penetration",
                                "contact_tolerance_cm",
                            ),
                            1,
                        ),
                    ]
                    for r in P
                ],
            )
        )
        if S:
            out.append(
                _table(
                    "E. PROFILE SENSITIVITY (secondary rows): the same metrics under "
                    "each keypoint profile",
                    [
                        "variant",
                        "profile",
                        "AWD cross m",
                        f"hand gap mean m (in-window) [{_point(P)}]",
                        "F1@0.35 whole (n)",
                        "PDF wrist F1@0.2 (n)",
                        "wrist-in-torso",
                        "success",
                    ],
                    [
                        [
                            variant_display(r.variant),
                            r.profile + (" (primary)" if r.profile == primary else ""),
                            fmt(get(r.result, "whole_clip", "awd", "awd_cross_m")),
                            fmt(
                                get(r.result, "in_window", "hand_gap", "in_window", "robot_mean_m")
                            ),
                            _f1_cell(r.result, "whole_clip"),
                            _pdf_f1_cell(r.result),
                            fmt(
                                get(
                                    r.result,
                                    "in_window",
                                    "wrist_in_torso",
                                    "robot",
                                    "share_any_wrist",
                                )
                            ),
                            _success_cell(r.result),
                        ]
                        for r in sorted(
                            [*P, *S], key=lambda x: (x.variant, x.profile != primary, x.profile)
                        )
                    ],
                )
            )
    return "\n\n".join(out)


def observations_text(runs, other_limits=None, primary: str = PRIMARY_PROFILE) -> str:
    lines = []
    for r in runs:
        if r.profile == primary:
            lines += observation_lines(r.result, other_limits)
    return "\n".join(
        [
            "OBSERVATIONS (computed from the data; nothing is fixed or "
            f"removed; keypoint profile: {primary})",
            *lines,
        ]
    )


# ---------------------------------------------------------------- CSV
_UNIT_SUFFIXES = (
    ("_cm_s", "cm/s"),
    ("_m_s3", "m/s^3"),
    ("_m_s", "m/s"),
    ("_cm", "cm"),
    ("_rad", "rad"),
    ("_m", "m"),
    ("_frac", "fraction"),
    ("_frames", "frames"),
)
_FRACTION_LEAVES = {"f1", "precision", "recall", "accuracy"}


def unit_of(path: str) -> str:
    leaf = path.rsplit(".", 1)[-1]
    for suf, u in _UNIT_SUFFIXES:
        if leaf.endswith(suf):
            return u
    if leaf in _FRACTION_LEAVES or leaf.startswith("share") or "share_" in leaf:
        return "fraction"
    if leaf.startswith("n_") or leaf.startswith("n"):
        return "count" if leaf.startswith("n_") else ""
    return ""


def flat_scalars(node, prefix=""):
    if isinstance(node, dict):
        for k, v in node.items():
            if not str(k).startswith("_"):
                yield from flat_scalars(v, f"{prefix}.{k}" if prefix else str(k))
    elif isinstance(node, (list, tuple, np.ndarray)):
        return
    elif isinstance(node, (int, float, str, bool, np.generic)) or node is None:
        yield prefix, (node.item() if isinstance(node, np.generic) else node)


CSV_COLUMNS = [
    "clip_id",
    "variant",
    "variant_note",
    "source_file",
    "method",
    "source",
    "root_pinned",
    "robot",
    "scenario",
    "keypoint_profile",
    "profile_role",
    "height_ratio",
    "scope",
    "metric",
    "value",
    "unit",
    "tags",
    "origin",
    "verified",
    "threshold",
    "threshold_basis",
    "threshold_origin",
]


def csv_rows(runs, primary: str = PRIMARY_PROFILE) -> list:
    rows = []
    for r in runs:
        m = r.result["meta"]
        base = {
            "clip_id": r.clip_id,
            "variant": r.variant,
            "variant_note": variant_note(m["method"]),
            "source_file": m.get("source_file") or "",
            "method": m["method"],
            "source": m["source"],
            "root_pinned": m["root_pinned"],
            "robot": m["robot"],
            "scenario": m["scenario"],
            "keypoint_profile": r.profile,
            "profile_role": "primary" if r.profile == primary else "secondary",
            "height_ratio": m["height_ratio_robot_over_human"],
        }
        for scope in (
            "whole_clip",
            "in_window",
            "window_sensitivity",
            "hug_diagnostics",
            "hand_gap_definitions",
            "observations",
        ):
            for path, val in flat_scalars(r.result.get(scope) or {}):
                rec = _record(scope, path)
                th, tb, to = (
                    describe_for_metric(rec["key"], m.get("thresholds")) if rec else ("", "", "")
                )  # the thresholds this value depends on, their basis and origin
                rows.append(
                    {
                        **base,
                        "scope": scope,
                        "metric": path,
                        "value": val,
                        "unit": unit_of(path),
                        "threshold": th,
                        "threshold_basis": tb,
                        "threshold_origin": to,
                        "tags": tags_str(tag_for_key(scope, path)),
                        "origin": (origin_for_key(scope, path) or {}).get("origin", ""),
                        "verified": ""
                        if origin_for_key(scope, path) is None
                        else str(origin_for_key(scope, path)["verified"]).lower(),
                    }
                )
    return rows


def write_csv(path, runs, primary: str = PRIMARY_PROFILE) -> Path:
    import csv

    path = Path(path)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        w.writeheader()
        for row in csv_rows(runs, primary):
            v = row["value"]
            row["value"] = "" if (isinstance(v, float) and math.isnan(v)) or v is None else v
            w.writerow(row)
    return path


def json_records(runs) -> list:
    """The run results exactly as they are written to report.json (NaN -> null, no arrays). Plots
    that must not use
    anything but the JSON read this."""
    return json.loads(
        json.dumps(
            to_jsonable(
                [
                    {
                        **report_stamp(),
                        "clip_id": r.clip_id,
                        "variant": r.variant,
                        "keypoint_profile": r.profile,
                        "result": r.result,
                        "tags": result_tags(r.result),
                        "origin": {k: v["origin"] for k, v in result_origins(r.result).items()},
                        "verified": {k: v["verified"] for k, v in result_origins(r.result).items()},
                    }
                    for r in runs
                ]
            ),
            allow_nan=False,
        )
    )


def write_hug_human_csv(path, runs, primary: str = PRIMARY_PROFILE):
    """Per-frame HUMAN distances behind the hug trigger (one file per clip), for plotting and for
    checking the sweep."""
    import csv

    written = []
    for cid in dict.fromkeys(r.clip_id for r in runs):
        P = [
            r
            for r in runs
            if r.clip_id == cid
            and r.profile == primary
            and "hug_human" in (r.result.get("_arrays") or {})
        ]
        if not P:
            continue
        a, fps = P[0].result["_arrays"]["hug_human"], P[0].result["meta"]["fps"]
        f = Path(path) / f"hug_human_distance_{cid}.csv"
        with open(f, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["frame", "t_s", *a])
            for t in range(len(next(iter(a.values())))):
                w.writerow([t, f"{t / fps:.6f}", *[f"{a[k][t]:.6f}" for k in a]])
        written.append(f)
    return written


def write_json(path, runs) -> Path:
    path = Path(path)
    path.write_text(json.dumps(json_records(runs), indent=2))
    return path
