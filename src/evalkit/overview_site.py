"""Data for the overview / drill-down page: `overview_data.js` (window.OVERVIEW) written next to
the site manifest.

Everything is read from existing outputs; nothing is typed here and no metric is recomputed:
  - per-frame human and robot hand-gap series and gap/contact definitions: the site manifest
    (run_arrays, already computed from the converted clips)
  - scenario, window and pass/fail of the scenario check: check_clip on the HUMAN reference (same
    code as `check-scenarios`)
  - which files exist: Path.is_file() on runs_fixed/<clip>/g1/<method>/ (existence only; no pkl or
    npz is opened)
  - key metrics: the rows of charts/grouped_clip_<clip>.csv (written by plot_metrics.py), chart
    images copied as they are
  - composite video: <name>.mp4 + <name>.panels.json written by make_composites2.py
Per-frame series for PD runs are NOT exported: PD simulation states are not saved (only
physics_stats.json), so PD rows say so.
"""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

from .cli_util import to_jsonable
from .scenario_check import check_clip
from .scenarios.scenario import load_clip_defaults

METHODS = ("gmr", "omni")
DISPLAY = {"gmr": "GMR", "omni": "OmniRetarget"}
# The legacy colours of the two legacy methods; any other method gets the next palette colour.
COLORS = {"gmr": "#E07B54", "omni": "#5B8DB8"}
PALETTE = ("#4c9f6b", "#8a6bb0", "#b5a13a", "#C0508F", "#1D9E75", "#6f6f6f", "#B07C2A")
PD_LABEL = "PD (root pinned)"
KIN_FILES = ("p1.pkl", "p2.pkl", "meta.json", "video.mp4")
PD_FILES = ("pd_scored/physics_stats.json", "pd_scored/pd_trajectory.npz", "pd_scored/video.mp4")
PD_NOTE = (
    "PD runs pin the root of both robots to the reference at every "
    "substep: fall rate, mutual fall rate and global tracking "
    "error are NOT APPLICABLE (not 0). PD per-frame series are not "
    "exported (simulation states are not saved)."
)


def _files(base: Path, names) -> dict:
    return {n: (base / n).is_file() for n in names}


def _check(clip, npz_dir, clips_config, method="omni"):
    npz = Path(npz_dir) / f"{clip}_{method}.npz"
    if not npz.is_file():
        # The human reference is the same in every converted copy of a clip: any method's file
        # serves (InteractionBench evaluation sets name their methods after the retargeter).
        others = sorted(Path(npz_dir).glob(f"{clip}_*.npz"))
        if not others:
            return {"status": "missing", "reason": f"{npz} not found"}
        npz = others[0]
    r = check_clip(clip, npz, clips_config)
    s = r["success"]
    sh = r.get("sanity_human")
    return {
        "status": "flag" if r["flags"] else "ok",
        "flags": r["flags"],
        "trigger": r["trigger"],
        "tuned": r["tuned"],
        "windows": r.get("windows", []),
        "n_frames": r["n_frames"],
        "fps": r["fps"],
        "origin": r["origin"],
        "success": {
            k: s.get(k)
            for k in ("type", "success", "longest_run_frames", "dist_m", "min_frames")
            if k in s
        },
        "reach_sanity_pass": None if sh is None else sh["pass"],
        "tau_m": r["params"]["tau_m"],
        "scope": "human reference only (evalkit check-scenarios)",
    }


def _grouped(charts_dir, clip, out: Path):
    csv_path = Path(charts_dir) / f"grouped_clip_{clip}.csv"
    if not csv_path.is_file():
        return None
    rows = [
        {
            k: r[k]
            for k in (
                "group",
                "metric_label",
                "metric",
                "variant",
                "value",
                "unit",
                "better",
                "degenerate",
                "status",
            )
        }
        for r in csv.DictReader(csv_path.open())
    ]
    imgs = {}
    for ext in ("png", "svg"):
        src = Path(charts_dir) / f"grouped_clip_{clip}.{ext}"
        if src.is_file():
            dst = out / "charts" / src.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
            imgs[ext] = f"charts/{src.name}"
    return {"rows": rows, "images": imgs, "source": f"charts/grouped_clip_{clip}.csv"}


def _composites(composites_dir, out: Path) -> dict:
    found = {}
    if composites_dir and Path(composites_dir).is_dir():
        for side in sorted(Path(composites_dir).glob("*.panels.json")):
            info = json.loads(side.read_text())
            mp4 = side.with_name(info["file"])
            if mp4.is_file():
                dst = out / "videos" / "composites" / mp4.name
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(mp4, dst)
                found[str(info["clip"])] = {
                    "video": f"videos/composites/{mp4.name}",
                    "n_panels": info["n_panels"],
                    "columns": info["columns"],
                    "panels": [
                        {k: p[k] for k in ("method", "stage", "label")} for p in info["panels"]
                    ],
                }
    return found


def method_columns(manifest: dict, methods=None) -> list:
    """The method columns of the overview: `methods` when given (an evaluation set's own
    columns), else the two legacy methods followed by every other method the manifest scored, in
    the order it lists them."""
    if methods is not None:
        return list(methods)
    found = [r["method"] for c in manifest.get("clips", {}).values() for r in c.get("runs", [])]
    return [*METHODS, *(m for m in dict.fromkeys(found) if m not in METHODS)]


def method_colors(columns) -> dict:
    colors, k = {}, 0
    for m in columns:
        if m in COLORS:
            colors[m] = COLORS[m]
        else:
            colors[m], k = PALETTE[k % len(PALETTE)], k + 1
    return colors


def build_overview(
    manifest: dict,
    out,
    runs_root=None,
    npz_dir="data/common",
    clips_config=None,
    charts_dir=None,
    composites_dir=None,
    echo=print,
    *,
    methods=None,
    display=None,
    physics=None,
    physics_series=None,
    metrics=None,
    physics_label=PD_LABEL,
    pd_note=PD_NOTE,
    live=None,
) -> Path:
    """Write overview_data.js. Without the keyword arguments this is the legacy overview (the
    gmr/omni columns plus any other scored method, PD runs found under `runs_root`). An evaluation
    set passes its own `methods` (columns) and `display` names, its physics runs per clip and
    method (`physics`: [{id, label, controller, status, ...}]), their per-frame hand-gap series
    (`physics_series`: {clip: {id: {label, method, gap_cm}}}), key metric rows per clip
    (`metrics`, the rows of a grouped chart CSV), the label and note of its physics runs and the
    `live` note (what the Live tab links to)."""
    out = Path(out)
    comps = _composites(composites_dir, out)
    columns = method_columns(manifest, methods)
    names = {**DISPLAY, **{m: m for m in columns if m not in DISPLAY}, **(display or {})}
    clips = {}
    for clip, entry in load_clip_defaults(clips_config).items():
        m = manifest["clips"].get(clip)
        c = {
            "scenario": entry["scenario"],
            "in_manifest": m is not None,
            "check": _check(clip, npz_dir, clips_config),
        }
        methods_here = {}
        for meth in columns:
            base = Path(runs_root) / clip / "g1" / meth if runs_root else None
            run = next(
                (r for r in (m or {"runs": []})["runs"] if r["id"] == f"{meth}/kinematic"), None
            )
            kin = {"scored": run is not None, "files": _files(base, KIN_FILES) if base else None}
            pd = {"files": _files(base, PD_FILES) if base else None, "root_pinned": True}
            pd["present"] = bool(base and pd["files"]["pd_scored/physics_stats.json"])
            methods_here[meth] = {"display": names[meth], "kinematic": kin, "pd": pd}
            if physics is not None:
                methods_here[meth]["physics"] = list((physics.get(clip) or {}).get(meth) or [])
        c["methods"] = methods_here
        if m:
            c["series"] = {
                "fps": m["fps"],
                "frames": m["frames"],
                "human": m["human"],
                "gap_definition": m.get("gap_definition"),
                "contact_definition": m.get("contact_definition"),
                # each run at its own rate (runs of one clip may be evaluated at different rates)
                "runs": {
                    r["method"]: {
                        "gap_cm": r["frames"]["gap_cm"],
                        "n_frames": r["n_frames"],
                        "fps": r.get("fps"),
                    }
                    for r in m["runs"]
                    if r["stage"] == "kinematic"
                },
            }
            if physics_series is not None:
                c["series"]["physics"] = dict(physics_series.get(clip) or {})
        if charts_dir:
            c["grouped"] = _grouped(charts_dir, clip, out)
        else:
            rows = (metrics or {}).get(clip)
            c["grouped"] = (
                {"rows": rows, "images": {}, "source": "the evaluation set's reports"}
                if rows
                else None
            )
        c["composite"] = comps.get(clip)
        for what, ok in (
            ("series", m is not None),
            ("grouped", c["grouped"]),
            ("composite", c["composite"]),
        ):
            if not ok:
                echo(f"overview: clip {clip}: no {what}")
        clips[clip] = c
    data = {
        "clips": clips,
        "pd_note": pd_note,
        "display": names,
        "methods": columns,
        "colors": method_colors(columns),
        "physics_label": physics_label,
        "live": live,
        "sources": "manifest.json (per-frame), check-scenarios on the human, file "
        "existence in runs_fixed, charts/grouped_clip_*.csv",
    }
    path = out / "overview_data.js"
    path.write_text("window.OVERVIEW = " + json.dumps(to_jsonable(data), allow_nan=False) + ";\n")
    return path
