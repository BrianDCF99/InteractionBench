"""`evalkit check-scenarios`: run each clip's scenario trigger and success detector on the HUMAN
reference only.

Reads the human arrays of a converted clip (`pos_h1`, `pos_h2`) and uses the same functions the
report uses
(`analyze_human`, `evaluate_success`, `evaluate_reach`) with the scenario chosen from
configs/clips.yaml. Nothing is
shifted, smoothed or tuned; the result is observation only. Success is the ROBOT criterion applied
to the human series.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .io import load_npz
from .keypoints import human_keypoints
from .scenarios.scenario import (
    analyze_human,
    evaluate_reach,
    evaluate_success,
    load_scenario,
    scenario_for_clip,
)


def check_clip(clip_id, npz_path, clips_config=None, scenario=None) -> dict:
    """`scenario`: a built-in name or a YAML path that replaces the clips.yaml choice (no trigger
    overrides)."""
    if scenario:
        scn, origin = load_scenario(scenario), f"--scenario {scenario}"
    else:
        scn, origin = scenario_for_clip(clip_id, clips_config)
    clip = load_npz(npz_path)
    h1, h2 = human_keypoints(clip.pos_h1), human_keypoints(clip.pos_h2)
    T, fps = len(h1["pelvis"]), clip.fps
    out = {
        "clip": str(clip_id),
        "scenario": scn.name,
        "origin": origin,
        "npz": str(npz_path),
        "n_frames": T,
        "fps": fps,
        "params": scn.params(),
        "tuned": scn.tuned,
        "flags": [],
    }
    if not scn.contact_pairs:  # reach: the detector is the forbidden-pair sanity check
        r = evaluate_reach(scn, h1, h2)
        out.update(
            windows=[],
            trigger="no contact pairs (no trigger)",
            success={"type": "none"},
            sanity_human=r,
        )
        if not r["pass"]:
            out["flags"].append(
                f"reach sanity does NOT pass on the human: {r['n_robot_contact_frames']} frames "
                f"with a forbidden pair < {r['tau_m']} m"
            )
        return out
    ana = analyze_human(scn, h1, h2)
    d = ana.d_contact
    below = int((d < scn.tau_m).sum())
    out.update(
        windows=[
            {
                "start": s,
                "end_excl": e,
                "last": e - 1,
                "start_s": s / fps,
                "last_s": (e - 1) / fps,
                "frames": e - s,
            }
            for s, e in ana.windows
        ],
        d_min_m=float(np.nanmin(d)),
        d_max_m=float(np.nanmax(d)),
        frames_below_tau=below,
    )
    if not ana.windows:
        out["trigger"] = "DEGENERATE: never on"
    elif len(ana.windows) == 1 and ana.windows[0] == (0, T):
        out["trigger"] = "DEGENERATE: on for the whole clip"
    else:
        out["trigger"] = f"ok: {len(ana.windows)} window(s), {int(ana.mask.sum())}/{T} frames"
    if out["trigger"].startswith("DEGENERATE"):
        out["flags"].append(f"trigger {out['trigger']}")
    kind = scn.success["type"]
    if kind == "none":
        out["success"] = {"type": "none"}
    else:
        # hug measures wrist -> partner torso box surface; handshake the single wrist pair: both are
        # `ana.series`
        res = evaluate_success(scn, ana.series, ana.mask, h1, h2)
        out["success"] = res
        if not res["success"]:
            if kind == "distance_share":
                out["flags"].append(
                    "success does NOT fire on the human "
                    f"({res['n_frames_under_threshold']} of {res['n_window_frames']} window "
                    f"frames qualify; needs {res['required_window_frames']})"
                )
            else:
                out["flags"].append(
                    "success does NOT fire on the human (longest run "
                    f"{res.get('longest_run_frames')} frames, "
                    f"needs {scn.success.get('min_frames')})"
                )
    return out


def format_check(r: dict) -> str:
    L = [
        f"clip {r['clip']}  scenario {r['scenario']}  ({r['origin']})",
        f"  clip file {r['npz']}: {r['n_frames']} frames at {r['fps']:.2f} fps",
        f"  params: {r['params']}",
    ]
    if not r["tuned"]:
        L.append(
            f"  WARNING: untuned: no threshold of this scenario is calibrated ({r['params'].get('basis_summary', 'basis not recorded')})"  # noqa: E501 (retained literal/expectation)
        )
    if "sanity_human" in r:
        s = r["sanity_human"]
        L.append(f"  trigger: {r['trigger']}")
        L.append(
            f"  reach sanity on the human: {'pass' if s['pass'] else 'FAIL'} "
            f"({s['n_robot_contact_frames']} frames with a forbidden pair < "
            f"{s['tau_m']} m of {s['n_frames']})"
        )
    else:
        L.append(
            f"  contact distance on the human: min {r['d_min_m']:.3f} m, max {r['d_max_m']:.3f} m, "
            f"frames < tau {r['frames_below_tau']}/{r['n_frames']}"
        )
        for i, w in enumerate(r["windows"]):
            L.append(
                f"  window {i}: first frame {w['start']} ({w['start_s']:.2f} s), "
                f"last frame {w['last']} ({w['last_s']:.2f} s), "
                f"{w['frames']} frames, end exclusive {w['end_excl']}"
            )
        if not r["windows"]:
            L.append("  window: none")
        L.append(f"  trigger: {r['trigger']}")
        s = r["success"]
        if s["type"] == "none":
            L.append("  success: no detector configured (type none)")
        else:
            extra = {
                k: v
                for k, v in s.items()
                if k
                in (
                    "longest_run_frames",
                    "n_qualifying_runs",
                    "dist_m",
                    "min_frames",
                    "share_of_window",
                    "n_window_frames",
                    "n_frames_under_threshold",
                    "required_window_frames",
                    "max_std_m",
                    "std_of",
                    "std_criterion_can_fail",
                    "wrists",
                    "pairs",
                    "agents",
                )
            }
            L.append(
                f"  success on the human: {'FIRES' if s['success'] else 'does NOT fire'}  {extra}"
            )
    for f in r["flags"]:
        L.append(f"  FLAG: {f}")
    return "\n".join(L)


def check_scenarios(
    clips,
    npz_dir="data/common",
    method="omni",
    clips_config=None,
    echo=print,
    scenario=None,
    style=None,
) -> list:
    """`style` (a summary.Style) selects the short pretty view; None keeps the plain text. `method`
    only selects which converted npz supplies the human arrays (the human is identical per clip up
    to a
    trimmed tail frame; omni is never tail-trimmed)."""
    results = []
    if style is not None:
        from .summary import format_pretty
    for c in clips:
        r = check_clip(c, Path(npz_dir) / f"{c}_{method}.npz", clips_config, scenario)
        echo((format_check(r) if style is None else format_pretty(r, style)) + "\n")
        results.append(r)
    flagged = [r["clip"] for r in results if r["flags"]]
    echo(f"flagged clips: {', '.join(flagged) if flagged else 'none'}")
    return results
