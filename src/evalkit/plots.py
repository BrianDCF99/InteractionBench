"""Report figures (matplotlib, Agg). Every figure names its units, what 'better' means, the
keypoint profile and the scope.

Colour follows the data-viz method: the categorical slots are the validated palette in a fixed
order (a variant keeps its
colour in every figure), text wears ink tokens (never the series colour), grids are recessive, a
legend is always present
for two or more series, and the confusion classes carry hatching as a second encoding (FN and FP
are not colour-only).
Figures are static images: the HTML hover/table layers do not apply.
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from .keypoints import AWD_ROLES  # noqa: E402
from .report import json_records, source_label, variant_display  # noqa: E402
from .schemas import check_records  # noqa: E402

THEMES = {
    "light": {
        "surface": "#fcfcfb",
        "ink": "#0b0b0b",
        "ink2": "#52514e",
        "grid": "#e4e3de",
        "neutral": "#d9d8d3",
        "series": [
            "#2a78d6",
            "#eb6834",
            "#1baf7a",
            "#eda100",
            "#e87ba4",
            "#008300",
            "#6250d6",
            "#e34948",
        ],
        "seq": ["#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#184f95", "#0d366b"],
    },
    "dark": {
        "surface": "#1a1a19",
        "ink": "#f0efec",
        "ink2": "#c3c2b7",
        "grid": "#383835",
        "neutral": "#4a4a46",
        "series": [
            "#3987e5",
            "#d95926",
            "#199e70",
            "#c98500",
            "#d55181",
            "#008300",
            "#9085e9",
            "#e66767",
        ],
        "seq": ["#0d366b", "#184f95", "#256abf", "#3987e5", "#86b6ef", "#cde2fb"],
    },
}
TN, TP, FP, FN = 0, 1, 2, 3
CLASS_NAMES = {
    TP: "TP: contact, robot touches",
    FN: "FN: contact, robot apart",
    FP: "FP: no contact, robot touches",
    TN: "TN: no contact, robot apart",
}
ROLE_SHORT = {
    "head": "head",
    "left_shoulder": "L shoulder",
    "right_shoulder": "R shoulder",
    "left_elbow": "L elbow",
    "right_elbow": "R elbow",
    "left_wrist": "L wrist",
    "right_wrist": "R wrist",
}


def _t(theme: str) -> dict:
    return THEMES[theme]


def method_colors(variants, theme: str = "light") -> dict:
    """variant -> colour, fixed by order of first appearance (color follows the entity, not its
    rank)."""
    uniq = list(dict.fromkeys(variants))
    pal = _t(theme)["series"]
    if len(uniq) > len(pal):
        raise ValueError(
            f"{len(uniq)} variants exceed the {len(pal)}-slot categorical "
            "palette: fold into 'Other' or facet"
        )
    return {v: pal[i] for i, v in enumerate(uniq)}


def confusion_codes(d_human, d_robot, tau: float) -> np.ndarray:
    """Per frame: TN=0, TP=1, FP=2, FN=3 for y = d_human < tau and yhat = d_robot < tau."""
    y, yh = np.asarray(d_human) < tau, np.asarray(d_robot) < tau
    return np.where(y & yh, TP, np.where(~y & yh, FP, np.where(y & ~yh, FN, TN))).astype(int)


def _style(fig, ax_list, theme):
    c = _t(theme)
    fig.patch.set_facecolor(c["surface"])
    for ax in np.atleast_1d(ax_list).ravel():
        ax.set_facecolor(c["surface"])
        ax.tick_params(colors=c["ink2"], labelsize=8)
        for sp in ax.spines.values():
            sp.set_color(c["grid"])
        ax.xaxis.label.set_color(c["ink2"])
        ax.yaxis.label.set_color(c["ink2"])
        ax.title.set_color(c["ink"])
        ax.grid(True, color=c["grid"], linewidth=0.6)
        ax.set_axisbelow(True)


def _runs(x, n=2):
    """Maximal runs of True as (start, length)."""
    m = np.concatenate([[False], np.asarray(x, bool), [False]])
    e = np.flatnonzero(m[1:] != m[:-1])
    return [(int(a), int(b - a)) for a, b in zip(e[::2], e[1::2], strict=False)]


_REFS_FOOTER = (
    ""  # set by make_all_plots: origin / custom / unverified marks of the selected metrics
)


def _footer(fig, runs, theme):
    import textwrap

    m = runs[0].result["meta"]
    extra = (
        "  \u2020 partner variant, unverified."
        if any("_partner" in r.variant for r in runs)
        else ""
    )
    txt = textwrap.fill(
        f"height ratio {m['height_ratio_robot_over_human']:.3f} ({m['height_ratio_source']}); "
        f"foot height: {m['foot_height_primary']}.{extra}",
        width=int(fig.get_figwidth() * 15),
    )
    if _REFS_FOOTER:
        txt += "\n" + textwrap.fill(_REFS_FOOTER, width=int(fig.get_figwidth() * 15))
    fig.text(0.01, 0.004, txt, fontsize=7, color=_t(theme)["ink2"], va="bottom")


def _save(fig, path):
    path = Path(path)
    fig.savefig(path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    return path


def _with_arrays(runs):
    return [r for r in runs if "_arrays" in r.result]


def plot_timeline(runs, path, tau: float = 0.35, theme: str = "light"):
    """TP/FP/FN/TN per frame, one row per variant, the human contact window shaded. Whole-clip
    scope."""
    runs = _with_arrays(runs)
    if not runs:
        return None
    c, prof = _t(theme), runs[0].profile
    cls_col = {TP: c["series"][0], FN: c["series"][1], FP: c["series"][2], TN: c["neutral"]}
    hatch = {TP: None, FN: "///", FP: "xxx", TN: None}
    fig, ax = plt.subplots(figsize=(10, 1.1 + 0.62 * len(runs)))
    _style(fig, ax, theme)
    ax.grid(False)
    for i, r in enumerate(runs):
        a = r.result["_arrays"]
        codes = confusion_codes(a["d_human"], a["d_robot"], tau)
        for k in (TN, TP, FN, FP):
            ax.broken_barh(
                _runs(codes == k),
                (i - 0.36, 0.72),
                facecolors=cls_col[k],
                edgecolor=c["surface"] if hatch[k] is None else c["ink"],
                linewidth=0,
                hatch=hatch[k],
            )
        n_pos, T = int((np.asarray(a["d_human"]) < tau).sum()), len(codes)
        ax.text(
            1.005,
            i,
            f"n_contact_frames = {n_pos} / {T}",
            transform=ax.get_yaxis_transform(),
            va="center",
            fontsize=8,
            color=c["ink2"],
        )
    a0 = runs[0].result["_arrays"]
    for s, e in a0["windows"]:
        ax.axvspan(s, e, color=c["ink"], alpha=0.10, linewidth=0)
    ax.set_yticks(range(len(runs)))
    ax.set_yticklabels([variant_display(r.variant) for r in runs], color=c["ink"], fontsize=9)
    ax.set_ylim(len(runs) - 0.5, -0.5)
    ax.set_xlim(0, len(a0["d_human"]))
    ax.set_xlabel(f"frame (resampled; {a0['fps']:g} fps). Shaded: human contact window")
    ax.set_title(
        f"Contact timeline at tau = {tau:g} m  |  keypoint profile: {prof}  |  scope: whole clip",
        loc="left",
        fontsize=10,
        color=c["ink"],
    )
    handles = [
        Patch(
            facecolor=cls_col[k],
            edgecolor=c["ink"] if hatch[k] else cls_col[k],
            hatch=hatch[k],
            linewidth=0,
            label=CLASS_NAMES[k],
        )
        for k in (TP, FN, FP, TN)
    ] + [Patch(facecolor=c["ink"], alpha=0.10, label="human contact window")]
    leg = ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.22),
        ncol=3,
        fontsize=8,
        frameon=False,
    )
    for t in leg.get_texts():
        t.set_color(c["ink2"])
    fig.subplots_adjust(left=0.17, right=0.80, top=0.86, bottom=0.34)
    _footer(fig, runs, theme)
    return _save(fig, path)


def plot_distance(runs, path, taus=(0.2, 0.35, 0.5), theme: str = "light"):
    """Contact distance vs frame: human and every variant, the tau thresholds, the human window
    shaded. Whole clip."""
    runs = _with_arrays(runs)
    if not runs:
        return None
    c, prof = _t(theme), runs[0].profile
    col = method_colors([r.variant for r in runs], theme)
    a0 = runs[0].result["_arrays"]
    fig, ax = plt.subplots(figsize=(10, 4.6))
    _style(fig, ax, theme)
    for s, e in a0["windows"]:
        ax.axvspan(s, e, color=c["ink"], alpha=0.08, linewidth=0)
    for tau in taus:
        ax.axhline(tau, color=c["ink2"], linewidth=0.8, linestyle=":")
        ax.text(
            len(a0["d_human"]) * 1.002,
            tau,
            f"tau {tau:g} m",
            fontsize=7,
            color=c["ink2"],
            va="center",
        )
    for r in runs:
        ax.plot(
            r.result["_arrays"]["d_robot"],
            color=col[r.variant],
            linewidth=2,
            label=variant_display(r.variant),
        )
    ax.plot(
        a0["d_human"], color=c["ink"], linewidth=1.6, linestyle=(0, (4, 3)), label="human", zorder=5
    )
    ax.set_xlim(0, len(a0["d_human"]) - 1)
    top = max(float(np.nanmax(r.result["_arrays"]["d_robot"])) for r in runs + [runs[0]])
    ax.set_ylim(0, max(top, float(np.nanmax(a0["d_human"]))) * 1.08)
    ax.set_xlabel(f"frame (resampled; {a0['fps']:g} fps). Shaded: human contact window")
    ax.set_ylabel("contact distance (m)\nmin over scenario pairs\nlower = closer", fontsize=8)
    ax.set_title(
        f"Contact distance vs time  |  keypoint profile: {prof}  |  scope: whole clip",
        loc="left",
        fontsize=10,
        color=c["ink"],
    )
    leg = ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.16),
        fontsize=8,
        frameon=False,
        ncol=min(len(runs) + 1, 5),
    )
    for t in leg.get_texts():
        t.set_color(c["ink2"])
    fig.subplots_adjust(left=0.09, right=0.93, top=0.90, bottom=0.27)
    _footer(fig, runs, theme)
    return _save(fig, path)


def plot_awd_heatmaps(runs, path, theme: str = "light"):
    """|D_robot - D_human| over the cross-agent keypoint pairs (human scaled by the fixed height
    ratio), one panel per variant."""
    runs = [r for r in runs if "awd_cross_matrix_m" in (r.result["whole_clip"].get("awd") or {})]
    if not runs:
        return None
    c, prof = _t(theme), runs[0].profile
    cmap = LinearSegmentedColormap.from_list(
        "blue_seq", c["seq"] if theme == "light" else c["seq"][::-1][::-1]
    )
    vmax = max(float(np.max(r.result["whole_clip"]["awd"]["awd_cross_matrix_m"])) for r in runs)
    n = len(runs)
    fig, axes = plt.subplots(1, n, figsize=(3.3 * n + 1.4, 4.8), squeeze=False)
    _style(fig, axes, theme)
    labels = [ROLE_SHORT[r] for r in AWD_ROLES]
    im = None
    for ax, r in zip(axes[0], runs, strict=False):
        w = r.result["whole_clip"]["awd"]
        im = ax.imshow(w["awd_cross_matrix_m"], cmap=cmap, vmin=0, vmax=vmax)
        ax.grid(False)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=60, ha="right", fontsize=7)
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels, fontsize=7)
        ax.set_xlabel("agent 2 keypoint")
        ax.set_title(
            f"{variant_display(r.variant)}\nAWD cross {w['awd_cross_m']:.3f} m",
            fontsize=9,
            color=c["ink"],
        )
    axes[0][0].set_ylabel("agent 1 keypoint")
    fig.subplots_adjust(bottom=0.27, top=0.80)
    cb = fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.035, pad=0.02)
    cb.set_label("|D_robot - D_human| (m), lower is better", color=c["ink2"], fontsize=8)
    cb.ax.tick_params(colors=c["ink2"], labelsize=7)
    fig.suptitle(
        "Cross-agent AWD heatmap, time-averaged  |  keypoint profile: "
        f"{prof}  |  scope: whole clip\n"
        f"human distances scaled by the fixed height ratio",
        x=0.01,
        ha="left",
        fontsize=9,
        color=c["ink"],
    )
    _footer(fig, runs, theme)
    return _save(fig, path)


def _worst(res, rob_getter):
    vals = [rob_getter(res, r) for r in ("robot1", "robot2")]
    vals = [v for v in vals if isinstance(v, (int, float)) and not math.isnan(v)]
    return max(vals) if vals else float("nan")


def bar_metrics() -> list:
    """The rows of the grouped bar figure: key, axis label (with unit and direction), getter,
    optional n getter."""

    def g(*p):
        return lambda res: _get(res, *p)

    return [
        dict(
            key="f1_whole",
            reg="contact_prf1",
            label="F1 at tau 0.35 m, whole clip (fraction, higher is better)",
            get=g("whole_clip", "f1", "tau_0.35", "f1"),
            n=lambda res: _n_label(res, "whole_clip"),
        ),
        dict(
            key="f1_window",
            reg="contact_prf1_in_window",
            label="F1 at tau 0.35 m, in window (fraction, higher is better)",
            get=g("in_window", "f1", "tau_0.35", "f1"),
            n=lambda res: _n_label(res, "in_window"),
        ),
        dict(
            key="gap",
            reg="wrist_to_torso_box_distance",
            label="hand gap, in window, mean (m, lower = closer)",
            get=g("in_window", "hand_gap", "in_window", "robot_mean_m"),
        ),
        dict(
            key="wit",
            reg="wrist_in_torso_share",
            label="wrist-in-torso share, in window (fraction; dashed line = human)",
            get=g("in_window", "wrist_in_torso", "robot", "share_any_wrist"),
            ref=g("in_window", "wrist_in_torso", "human_baseline", "share_any_wrist"),
        ),
        dict(
            key="h2h_wrist",
            reg=("hand_gap_wrist_min4_hug", "hand_gap_wrist_rr_handshake"),
            label="hand gap, WRIST-link origin, in window, mean (cm; hug: min of 4 "
            "pairs, handshake: right-right; not a palm point)",
            get=lambda res: _cm_get(res, "wrist_link"),
        ),
        dict(
            key="h2h_body",
            reg=("hand_gap_handbody_min4_hug", "hand_gap_handbody_rr_handshake"),
            label="hand gap, HAND-BODY (rubber_hand) origin, in window, mean (cm; "
            "hug: min of 4 pairs, handshake: right-right; not a palm point)",
            get=lambda res: _cm_get(res, "hand_body"),
        ),
        dict(
            key="awd",
            reg="awd",
            label="AWD cross, whole clip (m, lower is better)",
            get=g("whole_clip", "awd", "awd_cross_m"),
        ),
        dict(
            key="pen",
            reg="foot_penetration_max_depth",
            label="foot-floor penetration, max depth, whole clip (cm, true sole, "
            "worse robot, lower is better)",
            get=lambda res: _worst(
                res,
                lambda x, r: _get(
                    x,
                    "whole_clip",
                    "foot_floor_penetration",
                    r,
                    "headline_true_sole",
                    "max_depth_cm",
                ),
            ),
        ),
        dict(
            key="pen1",
            reg="foot_penetration_duration",
            label="frames deeper than 1 cm, whole clip (fraction, true sole, worse "
            "robot, lower is better)",
            get=lambda res: _worst(
                res,
                lambda x, r: _get(
                    x,
                    "whole_clip",
                    "foot_floor_penetration",
                    r,
                    "headline_true_sole",
                    "frac_deeper_than_1cm",
                ),
            ),
        ),
        dict(
            key="ir",
            reg="sphere_inter_robot_penetration",
            label="inter-robot penetration, max depth, whole clip (cm, sphere "
            "approximation, lower is better)",
            get=g("whole_clip", "inter_robot_penetration", "inter_robot_penetration_max_depth_cm"),
        ),
    ]


def _cm_get(res, blk):
    v = _get(res, "hand_gap_definitions", blk, "in_window", "robot_mean_m")
    return v * 100.0 if isinstance(v, (int, float)) else v


def _get(res, *path):
    node = res
    for k in path:
        if not isinstance(node, dict) or k not in node:
            return float("nan")
        node = node[k]
    return node


def _n_label(res, scope):
    f = _get(res, scope, "f1", "tau_0.35")
    return f"n={f['n_contact_frames']}/{f['n_frames']}" if isinstance(f, dict) else ""


def bar_tick_label(r) -> str:
    """Text under each bar: the variant name and where it came from."""
    return f"{variant_display(r.variant)}\n{source_label(r.result)}"


def plot_grouped_bars(runs_by_clip: dict, path, theme: str = "light", metrics=None):
    """Rows = metrics (each with its own unit), columns = clips (one panel per clip), bars =
    variants; the variant name and its
    source are printed under each bar. Primary profile only. Draws ONLY from `.result` dicts, which
    make_all_plots takes from
    the report JSON records (no arrays, no typed numbers)."""
    clips = list(runs_by_clip)
    from .registry import expand_keys

    _sel = (
        None
        if metrics is None
        else expand_keys(
            metrics,
            sorted({r.result["meta"]["scenario"] for rs in runs_by_clip.values() for r in rs}),
        )
    )

    def _in(m):
        return _sel is None or any(
            k in _sel for k in ((m["reg"],) if isinstance(m["reg"], str) else m["reg"])
        )

    metrics = [m for m in bar_metrics() if _in(m)]
    if not metrics:
        return None
    allruns = [r for rs in runs_by_clip.values() for r in rs]
    c, prof = _t(theme), allruns[0].profile
    col = method_colors([r.variant for r in allruns], theme)
    fig, axes = plt.subplots(
        len(metrics),
        len(clips),
        figsize=(max(5.6 * len(clips), 7.0), 1.6 * len(metrics) + 1.6),
        squeeze=False,
    )
    _style(fig, axes, theme)
    for j, cid in enumerate(clips):
        rs = runs_by_clip[cid]
        for i, mt in enumerate(metrics):
            ax = axes[i][j]
            vals = [mt["get"](r.result) for r in rs]
            xs = np.arange(len(rs))
            for x, v, r in zip(xs, vals, rs, strict=False):
                if isinstance(v, (int, float)) and not math.isnan(v):
                    ax.bar(
                        x, v, width=0.55, color=col[r.variant], edgecolor=c["surface"], linewidth=2
                    )
                    lab = f"{v:.3g}" + (
                        f"\n{mt['n'](r.result)}" if "n" in mt and mt["n"](r.result) else ""
                    )
                    ax.annotate(
                        lab,
                        (x, v),
                        ha="center",
                        va="bottom",
                        fontsize=7,
                        color=c["ink2"],
                        xytext=(0, 2),
                        textcoords="offset points",
                    )
                elif any(isinstance(w, (int, float)) and not math.isnan(w) for w in vals):
                    ax.annotate(
                        "n/a", (x, 0), ha="center", va="bottom", fontsize=7, color=c["ink2"]
                    )
            if "ref" in mt:
                ref = mt["ref"](rs[0].result)
                if isinstance(ref, (int, float)) and not math.isnan(ref):
                    ax.axhline(ref, color=c["ink"], linestyle="--", linewidth=1.2)
            ax.set_xticks(xs)
            ax.set_xticklabels(
                [bar_tick_label(r) for r in rs] if i == len(metrics) - 1 else [],
                rotation=25,
                ha="right",
                fontsize=6.5,
            )
            finite = [v for v in vals if isinstance(v, (int, float)) and not math.isnan(v)]
            ref_v = mt["ref"](rs[0].result) if "ref" in mt else float("nan")
            top = max(
                finite
                + ([ref_v] if isinstance(ref_v, (int, float)) and not math.isnan(ref_v) else []),
                default=0.0,
            )
            ax.set_ylim(0, top * 1.7 if top > 0 else 1.0)
            if not finite:
                ax.text(
                    0.5,
                    0.5,
                    "n/a: no value for any variant (e.g. no human contact window)",
                    transform=ax.transAxes,
                    ha="center",
                    va="center",
                    fontsize=8,
                    color=c["ink2"],
                )
            ax.grid(False)
            ax.yaxis.grid(True, color=c["grid"], linewidth=0.6)
            ax.set_title(
                (f"clip {cid}:  " if len(clips) > 1 or i == 0 else "") + mt["label"],
                fontsize=8,
                loc="left",
                pad=3,
                color=c["ink"],
            )
    handles = [Patch(facecolor=col[v], label=variant_display(v)) for v in col]
    leg = fig.legend(
        handles=handles,
        loc="lower center",
        ncol=min(len(handles), 5),
        fontsize=8,
        frameon=False,
        bbox_to_anchor=(0.5, 0.038),
    )
    for t in leg.get_texts():
        t.set_color(c["ink2"])
    fig.suptitle(
        f"Metrics per clip  |  keypoint profile: {prof}\nscope is named in each panel title",
        x=0.01,
        ha="left",
        fontsize=10,
        color=c["ink"],
    )
    fig.subplots_adjust(left=0.07, right=0.985, top=0.91, bottom=0.145, hspace=1.0, wspace=0.18)
    _footer(fig, allruns, theme)
    return _save(fig, path)


class _Rec:
    """A run read back from report.json: the same fields a VariantRun has."""

    def __init__(self, d):
        self.clip_id, self.variant, self.profile, self.result = (
            d["clip_id"],
            d["variant"],
            d["keypoint_profile"],
            d["result"],
        )


def records_from_json(path) -> list:
    import json

    return [_Rec(d) for d in check_records(json.loads(Path(path).read_text()), str(path))]


def make_all_plots(
    runs,
    out_dir,
    theme: str = "light",
    tau: float = 0.35,
    primary: str = "anatomical",
    json_path=None,
    metrics=None,
) -> list:
    """Write the four figures for the primary profile. The grouped bars are drawn from the run JSON
    only: `json_path` (the
    report.json) if given, else the same records built in memory. Returns the paths written."""
    global _REFS_FOOTER
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if metrics is not None:
        from .selection import footer_one_line

        _REFS_FOOTER = footer_one_line(
            metrics, sorted({r.result["meta"]["scenario"] for r in runs})
        )
    try:
        return _make_all_plots(runs, out, theme, tau, primary, json_path, metrics)
    finally:
        _REFS_FOOTER = ""


def _make_all_plots(runs, out, theme, tau, primary, json_path, metrics) -> list:
    by_clip = {}
    for r in (r for r in runs if r.profile == primary):
        by_clip.setdefault(r.clip_id, []).append(r)
    written = []
    for cid, rs in by_clip.items():
        for name, fn in (
            ("contact_timeline", lambda r_, p: plot_timeline(r_, p, tau, theme)),
            ("distance_vs_time", lambda r_, p: plot_distance(r_, p, theme=theme)),
            ("awd_heatmap", lambda r_, p: plot_awd_heatmaps(r_, p, theme)),
        ):
            p = fn(rs, out / f"{name}_{cid}.png")
            if p:
                written.append(p)
    recs = records_from_json(json_path) if json_path else [_Rec(d) for d in json_records(runs)]
    bar_by_clip = {}
    for r in (r for r in recs if r.profile == primary):
        bar_by_clip.setdefault(r.clip_id, []).append(r)
    if bar_by_clip:
        p = (
            plot_grouped_bars(bar_by_clip, out / "grouped_bars.png", theme)
            if metrics is None
            else plot_grouped_bars(bar_by_clip, out / "grouped_bars.png", theme, metrics)
        )
        if p:
            written.append(p)
        else:
            print("not run: grouped_bars.png: none of the selected metrics is a bar panel")
    return written
