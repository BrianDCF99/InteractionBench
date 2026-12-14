"""Export the per-frame wrist-to-wrist gap (cm) of one handshake clip, for the metrics page.
Read-only.

Series: (a) the human, raw; (b) the human times the report's scale ratio ("scaled human"); (c) each
candidate robot. They come from
the same functions the report used (keypoints, scenario contact pair and torso settings,
`pair_distance_series`, `min_distance`); runner.py
and evalkit/metrics are not touched. Self-check: the mean of each exported robot series over the
report's window frames must equal the
hand gap stored in report.json to within 0.05 cm, else nothing is written and both numbers are
printed.
Output goes only into a NEW folder under site/ (gitignored). Inputs (report.json, clip npz) are
only read.
Usage: python tools/export_gap_curves.py results/377/report.json [--npz-dir data/common] [--out
site/gap_curves_377]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from evalkit import summary as S
from evalkit.io import load_npz
from evalkit.keypoints import human_keypoints, robot_keypoints
from evalkit.resources import PRESETS_DIR, site_root
from evalkit.robot_config import find_robot_config, load_robot_config
from evalkit.scenarios.scenario import (
    load_scenario,
    min_distance,
    pair_distance_series,
    scenario_for_clip,
)
from evalkit.schemas import stamp

# The writable site folder is resolved when used: resources.site_root() (EVALKIT_SITE_ROOT or
# ./site).
TOL_CM = 0.05
DECIMALS = 4  # cm
HUG_DECIMALS = 6  # cm: the hug series must reproduce the stored mean within 1e-6 relative
HUG_REL_TOL = 1e-6
# the four wrist pairs, agent 1 side x agent 2 side (the order of
# evalkit.hugdiag.hand_gap_definitions); a handshake uses the right-right pair (index 3)
PAIRS4 = [["left", "right"][a] + "-" + ["left", "right"][b] for a in (0, 1) for b in (0, 1)]
HUG_PRESET = PRESETS_DIR / "hug.json"
# The self-check entry of a run whose clip has no human contact window.
NO_WINDOW_CHECK = {
    "mean_over_window_cm": None,
    "stored_in_report_cm": None,
    "note": "no human contact window: the report stores no in-window gap to check against",
}


class ExportError(ValueError):
    pass


def _under(child: Path, parent: Path) -> bool:
    return parent.resolve() in child.resolve().parents


def check_out(out: Path, report: Path, site: Path | None = None) -> Path:
    out = Path(out)
    site = Path(site) if site is not None else site_root()
    if out.exists():
        raise ExportError(f"refusing to overwrite {out}")
    if not _under(out, site):
        raise ExportError(f"output must be a new folder under {site}")
    if (
        report.resolve().parent == out.resolve()
        or _under(out, report.resolve().parent)
        and report.resolve().parent != site.resolve()
    ):
        raise ExportError("refusing to write next to report.json")
    return out


def gap_cm(clip, scn, cfg, ratio):
    """(human, robot) per-frame gap in cm, exactly as runner.run_clip builds d_h and d_r for the
    scenario's contact pair."""
    h1, h2 = human_keypoints(clip.pos_h1), human_keypoints(clip.pos_h2)
    r1 = robot_keypoints(clip.pos_r1, clip.link_names, cfg.keypoints, cfg.hand_offset_m)
    r2 = robot_keypoints(clip.pos_r2, clip.link_names, cfg.keypoints, cfg.hand_offset_m)
    box = (scn.torso_depth_m, scn.torso_margin_m)
    pairs = scn.contact_pairs
    d_h = min_distance(pair_distance_series(pairs, h1, h2, *box))
    d_r = min_distance(pair_distance_series(pairs, r1, r2, *box, depth_scale=ratio))
    return np.round(np.asarray(d_h) * 100.0, DECIMALS), np.round(np.asarray(d_r) * 100.0, DECIMALS)


def hug_gap_cm(clip, cfg):
    """(human, robot, human pair index, robot pair index) of the HUG hand gap, exactly as
    hugdiag.hand_gap_definitions builds it: per frame the
    closest of the four wrist pairs (agent 1 side x agent 2 side), robot = wrist_yaw_link origins,
    human = wrist joints. Distances in cm, unscaled."""
    from evalkit.hugdiag import _links

    names = list(clip.link_names)
    h1, h2 = human_keypoints(clip.pos_h1), human_keypoints(clip.pos_h2)
    side = ("left", "right")
    fb = {f"{x}_wrist": cfg.keypoints[f"{x}_wrist"] for x in side}
    la = {x: names.index(_links(names, x, "wrist_link", fb)) for x in side}
    dh = np.stack(
        [np.linalg.norm(h1[f"{a}_wrist"] - h2[f"{b}_wrist"], axis=-1) for a in side for b in side]
    )
    dr = np.stack(
        [
            np.linalg.norm(clip.pos_r1[:, la[a]] - clip.pos_r2[:, la[b]], axis=-1)
            for a in side
            for b in side
        ]
    )
    return dh.min(0) * 100.0, dr.min(0) * 100.0, dh.argmin(0), dr.argmin(0)


def _export_hug(report, runs, clip_id, scn, out, npz_dir, robot_config, load, echo):
    """Hug version of the export: same schema as the handshake file (every key a reader of the
    handshake file knows), the closest-wrist-pair gap as the series."""
    cand, human, checks, bad = {}, None, {}, []
    for r in runs:
        res, meta, sc = r["result"], r["result"]["meta"], r["result"]["scenario"]
        cfg = load_robot_config(robot_config) if robot_config else find_robot_config(meta["robot"])
        clip = load(Path(npz_dir) / f"{clip_id}_{r['variant']}.npz")
        if clip.n_frames != meta["n_frames"]:
            raise ExportError(
                f"{r['variant']}: clip has {clip.n_frames} frames, the report "
                f"says {meta['n_frames']}"
            )
        ratio = float(meta["height_ratio_robot_over_human"])
        d_h, d_r, ph, pr = hug_gap_cm(clip, cfg)
        if human is None or len(d_h) > len(human["raw"]):
            human = {
                "raw": np.round(d_h, HUG_DECIMALS),
                "pair": ph,
                "ratio": ratio,
                "source": meta["height_ratio_source"],
            }
        wins = [[int(a), int(b)] for a, b in sc["windows"]]
        mask = np.zeros(len(d_r), dtype=bool)
        for a, b in wins:
            mask[a:b] = True
        vals = np.round(d_r, HUG_DECIMALS)
        if not wins:
            # No human contact window: the report stores no in-window gap, so there is nothing to
            # check against; the per-frame series is still exported.
            checks[r["variant"]] = NO_WINDOW_CHECK
        else:
            stored = (
                float(res["hand_gap_definitions"]["wrist_link"]["in_window"]["robot_mean_m"])
                * 100.0
            )
            mean = float(vals[mask].mean()) if mask.any() else float("nan")
            checks[r["variant"]] = {"mean_over_window_cm": mean, "stored_in_report_cm": stored}
            if not abs(mean - stored) <= HUG_REL_TOL * abs(stored):
                bad.append(r["variant"])
        cand[r["variant"]] = {
            "values": vals.tolist(),
            "windows": wins,
            "n_frames": int(clip.n_frames),
            "ratio": ratio,
            "ratio_source": meta["height_ratio_source"],
            "pair_idx": [int(x) for x in pr],
        }
    for v, c in checks.items():
        if c is NO_WINDOW_CHECK:
            echo(f"self-check {v}: {c['note']}")
            continue
        echo(
            f"self-check {v}: mean over window frames "
            f"{c['mean_over_window_cm']:.6f} cm, stored in report "
            f"{c['stored_in_report_cm']:.6f} cm" + ("   MISMATCH" if v in bad else "   ok")
        )
    if bad:
        raise ExportError(
            f"self-check failed for {', '.join(bad)} (relative limit "
            f"{HUG_REL_TOL}): nothing was written"
        )
    preset = next(
        x
        for x in json.loads(HUG_PRESET.read_text())["rules"]
        if x["metric"] == "hand_gap_wrist_min4_hug"
    )
    data = {
        **stamp("gap_curves"),
        "clip_id": clip_id,
        "unit": "cm",
        "fps": float(runs[0]["result"]["meta"]["fps"]),
        "pair": ["wrist", "wrist (closest of the four pairs)"],
        "metric": "hand_gap_wrist_min4_hug",
        "pairs": PAIRS4,
        "human_pair_idx": [int(x) for x in human["pair"]],
        "human_raw": human["raw"].tolist(),
        "human_scaled": {
            "ratio": human["ratio"],
            "source": human["source"],
            "values": np.round(human["raw"] * human["ratio"], HUG_DECIMALS).tolist(),
        },
        "candidates": cand,
        "threshold_cm": float(preset["value"]["value"]),
        "threshold_source": "shipped hug default (web/presets/hug.json, source "
        f"{preset['value']['source']}): the hug success rule is to the "
        "torso, so the wrist gap has no success distance",
        "rule": {},
        "alignment": "robot and human frames are aligned by an assumption (frame 0)",
        "self_check": checks,
    }
    out.mkdir(parents=True)
    with open(out / "gap_curves.json", "x", encoding="utf-8") as fh:
        json.dump(data, fh, allow_nan=False)
    return out / "gap_curves.json"


def export(
    report,
    npz_dir="data/common",
    out=None,
    clips_config=None,
    robot_config=None,
    load=load_npz,
    site: Path | None = None,
    echo=print,
    scenario=None,
):
    """Write gap_curves.json for the one clip of `report`. `scenario` (a Scenario, a built-in name
    or a YAML path) is the scenario the report was made with; when omitted it is looked up in the
    clips config by clip id, as before. Either way the report's stored scenario block must match."""
    site = Path(site) if site is not None else site_root()
    report = Path(report)
    records = S.read_records([report])
    prof = (
        S.PRIMARY_PROFILE
        if any(r.get("keypoint_profile") == S.PRIMARY_PROFILE for r in records)
        else records[0].get("keypoint_profile")
    )
    runs = [r for r in records if r.get("keypoint_profile") == prof]
    clips = {str(r["clip_id"]) for r in runs}
    if len(clips) != 1:
        raise ExportError(f"expected one clip in the report, found {sorted(clips)}")
    clip_id = clips.pop()
    out = check_out(Path(out) if out else site / f"gap_curves_{clip_id}", report, site)
    if scenario is None:
        scn, origin = scenario_for_clip(clip_id, clips_config)
    elif isinstance(scenario, str | Path):
        scn = load_scenario(str(scenario))
    else:
        scn = scenario
    if scn.name == "hug":
        return _export_hug(report, runs, clip_id, scn, out, npz_dir, robot_config, load, echo)
    if scn.name != "handshake" or len(scn.contact_pairs) != 1:
        raise ExportError(
            f"only the handshake and hug gaps have a per-frame export; clip {clip_id} is {scn.name}"
        )
    cand, human, checks, bad = {}, None, {}, []
    for r in runs:
        res, meta, sc = r["result"], r["result"]["meta"], r["result"]["scenario"]
        if meta["scenario"] != scn.name or (sc["tau_m"], sc["k_frames"], sc["margin_m"]) != (
            scn.tau_m,
            scn.k_frames,
            scn.margin_m,
        ):
            raise ExportError(
                f"{r['variant']}: the report's scenario block differs from the "
                f"scenario now configured for clip {clip_id}"
            )
        cfg = load_robot_config(robot_config) if robot_config else find_robot_config(meta["robot"])
        if {k: list(v) for k, v in meta["hand_offset_m"].items()} != {
            k: [float(x) for x in v] for k, v in cfg.hand_offset_m.items()
        }:
            raise ExportError(
                f"{r['variant']}: hand offsets in the report differ from the robot config"
            )
        clip = load(Path(npz_dir) / f"{clip_id}_{r['variant']}.npz")
        if clip.n_frames != meta["n_frames"]:
            raise ExportError(
                f"{r['variant']}: clip has {clip.n_frames} frames, the report "
                f"says {meta['n_frames']}"
            )
        ratio = float(meta["height_ratio_robot_over_human"])
        d_h, d_r = gap_cm(clip, scn, cfg, ratio)
        if human is None or len(d_h) > len(human["raw"]):
            if human is not None and not np.allclose(
                human["raw"], d_h[: len(human["raw"])], atol=1e-3
            ):
                raise ExportError(
                    "the human series differs between candidates beyond a trimmed tail"
                )
            human = {"raw": d_h, "ratio": ratio, "source": meta["height_ratio_source"]}
        elif not np.allclose(human["raw"][: len(d_h)], d_h, atol=1e-3):
            raise ExportError("the human series differs between candidates beyond a trimmed tail")
        wins = [[int(a), int(b)] for a, b in sc["windows"]]
        mask = np.zeros(len(d_r), dtype=bool)
        for a, b in wins:
            mask[a:b] = True
        if not wins:
            # No human contact window (see the hug branch): nothing stored to check against.
            checks[r["variant"]] = NO_WINDOW_CHECK
        else:
            stored = float(res["in_window"]["hand_gap"]["in_window"]["robot_mean_m"]) * 100.0
            mean = float(d_r[mask].mean()) if mask.any() else float("nan")
            checks[r["variant"]] = {"mean_over_window_cm": mean, "stored_in_report_cm": stored}
            if not abs(mean - stored) <= TOL_CM:
                bad.append(r["variant"])
        cand[r["variant"]] = {
            "values": d_r.tolist(),
            "windows": wins,
            "n_frames": int(clip.n_frames),
            "ratio": ratio,
            "ratio_source": meta["height_ratio_source"],
        }
    for v, c in checks.items():
        if c is NO_WINDOW_CHECK:
            echo(f"self-check {v}: {c['note']}")
            continue
        echo(
            f"self-check {v}: mean over window frames "
            f"{c['mean_over_window_cm']:.4f} cm, stored in report "
            f"{c['stored_in_report_cm']:.4f} cm" + ("   MISMATCH" if v in bad else "   ok")
        )
    if bad:
        raise ExportError(
            f"self-check failed for {', '.join(bad)} (limit {TOL_CM} cm): nothing was written"
        )
    succ = runs[0]["result"]["scenario"]["success"]
    pair = scn.contact_pairs[0]
    data = {
        **stamp("gap_curves"),
        "clip_id": clip_id,
        "unit": "cm",
        "fps": float(runs[0]["result"]["meta"]["fps"]),
        "pair": [pair.a, pair.b],
        "human_raw": human["raw"].tolist(),
        "human_scaled": {
            "ratio": human["ratio"],
            "source": human["source"],
            "values": np.round(human["raw"] * human["ratio"], DECIMALS).tolist(),
        },
        "candidates": cand,
        "threshold_cm": float(succ["dist_m"]) * 100.0,
        "threshold_source": "success rule stored in the report (scenario.success.dist_m)",
        "rule": {
            k: succ[k]
            for k in (
                "type",
                "dist_m",
                "min_frames",
                "share_of_window",
                "max_std_m",
                "std_of",
                "pairs",
                "agents",
            )
            if k in succ
        },
        "metric": "hand_gap_wrist_rr_handshake",
        "pairs": PAIRS4,
        "human_pair_idx": [3] * len(human["raw"]),
        "alignment": "robot and human frames are aligned by an assumption (frame 0)",
        "self_check": checks,
    }
    for c in cand.values():
        c["pair_idx"] = [3] * len(c["values"])  # right wrist to right wrist
    out.mkdir(parents=True)
    with open(out / "gap_curves.json", "x", encoding="utf-8") as fh:
        json.dump(data, fh, allow_nan=False)
    return out / "gap_curves.json"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("report")
    ap.add_argument(
        "--npz-dir", default="data/common", help="folder with <clip>_<variant>.npz (only read)"
    )
    ap.add_argument("--out", help="new folder under site/ (default site/gap_curves_<clip>)")
    ap.add_argument("--clips-config"), ap.add_argument("--robot-config")
    a = ap.parse_args(argv)
    try:
        path = export(a.report, a.npz_dir, a.out, a.clips_config, a.robot_config)
    except (OSError, ValueError, KeyError) as e:
        print(f"export_gap_curves: {e}")
        return 2
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
