"""`evalkit export-site`: manifest.json (+ videos, index.html) for a static results viewer.

Values come from report.json only (via the same headline rules as export-long; a metric that did
not run has no value).
The per-frame arrays are computed from the converted clip npz at export time (the npz are never
copied into the site).
"""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import numpy as np
import yaml

from .export_long import long_rows
from .geometry import torso_box  # noqa: F401  (kept for parity with the runner's box settings)
from .hugdiag import _links
from .io import load_npz
from .keypoints import human_keypoints, robot_keypoints
from .registry import load_presets, load_registry, resolve, source_text
from .resources import CONFIG_DIR
from .robot_config import find_robot_config, load_robot_config
from .scenarios.scenario import load_scenario, min_distance, pair_distance_series
from .schemas import check_records

VIDEO_EXT = (".mp4", ".webm", ".mov")
CTYPES = ("hand-hand", "hand-torso", "hand-head", "other", "none")
PRIMARY = "anatomical"
_SIDES = ("left", "right")


def run_id(rec: dict) -> str:
    """method/stage; stage = pd_pinned_root for PD runs with a pinned root, else kinematic."""
    res = rec["result"]
    stage = (
        "pd_pinned_root"
        if "pd_pinned_root" in rec["variant"] or res["meta"].get("root_pinned")
        else "kinematic"
    )
    return f"{res['meta']['method']}/{stage}"


def stored_trigger(res: dict) -> dict:
    """The trigger values a report record was computed with (its stored scenario block)."""
    sc = res["scenario"]
    return {
        k: sc[k] for k in ("tau_m", "k_frames", "margin_m", "hysteresis", "k_end_frames") if k in sc
    }


def scenario_from_result(res: dict):
    """The record's scenario rebuilt from its stored name (a built-in scenario) and trigger."""
    return load_scenario(res["scenario"]["scenario"], stored_trigger(res))


def scenario_from_file(path, res: dict):
    """The scenario a record was computed with, from the scenario file it was computed with (as
    an evaluation keeps it) and the record's stored trigger values: its own pairs, phases,
    success rule and torso box, whatever its name."""
    scn = load_scenario(Path(path), stored_trigger(res))
    if scn.name != res["scenario"]["scenario"]:
        raise ValueError(
            f"the scenario file names {scn.name!r}, the report record "
            f"{res['scenario']['scenario']!r}"
        )
    return scn


def _gap_series(scn, names, pr1, pr2, h1, h2, fallback, d_h, d_r):
    """(human cm, robot cm, definition text): hug = min over the four wrist pairs, handshake =
    right-right (wrist-link origins);
    other scenarios: the scenario's own contact distance (min over its contact pairs)."""
    if scn.name in ("hug", "handshake"):
        pairs = (
            [(a, b) for a in _SIDES for b in _SIDES] if scn.name == "hug" else [("right", "right")]
        )
        la = {s: _links(names, s, "wrist_link", fallback) for s in _SIDES}
        idx = {n: i for i, n in enumerate(names)}
        dh = np.min(
            [np.linalg.norm(h1[f"{a}_wrist"] - h2[f"{b}_wrist"], axis=-1) for a, b in pairs], axis=0
        )
        dr = np.min(
            [np.linalg.norm(pr1[:, idx[la[a]]] - pr2[:, idx[la[b]]], axis=-1) for a, b in pairs],
            axis=0,
        )
        what = (
            "min over the four wrist pairs LL, RR, LR, RL"
            if scn.name == "hug"
            else "right wrist <-> right wrist"
        )
        return (
            dh * 100.0,
            dr * 100.0,
            (
                f"{scn.name}: hand-to-hand gap, wrist-link origin "
                f"({la['left']}/{la['right']}), {what}; "
                "human = wrist joint; not a palm point"
            ),
        )
    pairs = "; ".join(
        f"{p.a}<->{p.b}" + (" (sym)" if p.symmetric else "")
        for p in (scn.contact_pairs or scn.forbidden_pairs)
    )
    return (
        d_h * 100.0,
        d_r * 100.0,
        f"{scn.name}: scenario contact distance, min over its pairs "
        f"({pairs}); not a hand-to-hand definition",
    )


def _category(a: str, b: str, hands, torso, head) -> str:
    if a in hands and b in hands:
        return "hand-hand"
    if (a in hands and b in torso) or (b in hands and a in torso):
        return "hand-torso"
    if (a in hands and b in head) or (b in hands and a in head):
        return "hand-head"
    return "other"


def run_arrays(clip, scn, cfg, ratio: float) -> dict:
    """Per-frame arrays of one run plus the human arrays on the same definitions, all of length
    clip.n_frames."""
    names, T = list(clip.link_names), clip.n_frames
    h1, h2 = human_keypoints(clip.pos_h1), human_keypoints(clip.pos_h2)
    r1 = robot_keypoints(clip.pos_r1, names, cfg.keypoints, cfg.hand_offset_m)
    r2 = robot_keypoints(clip.pos_r2, names, cfg.keypoints, cfg.hand_offset_m)
    pairs = scn.contact_pairs or scn.forbidden_pairs
    box = (scn.torso_depth_m, scn.torso_margin_m)
    d_h = min_distance(pair_distance_series(pairs, h1, h2, *box))
    d_r = min_distance(pair_distance_series(pairs, r1, r2, *box, depth_scale=ratio))
    fb = {"left_wrist": cfg.keypoints["left_wrist"], "right_wrist": cfg.keypoints["right_wrist"]}
    gh, gr, gdef = _gap_series(scn, names, clip.pos_r1, clip.pos_r2, h1, h2, fb, d_h, d_r)
    radii = np.asarray(cfg.radii_for(names), dtype=np.float64)
    d = np.linalg.norm(clip.pos_r1[:, :, None, :] - clip.pos_r2[:, None, :, :], axis=-1)
    depth = radii[None, :, None] + radii[None, None, :] - d
    flat = depth.reshape(T, -1)
    k = flat.argmax(axis=1)
    worst = flat[np.arange(T), k]
    hands = {n for n in names if "wrist" in n or "hand" in n}
    torso, head = set(cfg.torso_links), {cfg.keypoints["head"]}
    ctype = []
    for t in range(T):
        if worst[t] <= 0:
            ctype.append("none")
        else:
            i, j = divmod(int(k[t]), depth.shape[2])
            ctype.append(_category(names[i], names[j], hands, torso, head))

    def rd(a):
        return [round(float(x), 4) for x in a]

    out = {
        "frames": {
            "gap_cm": rd(gr),
            "contact": [int(x) for x in (d_r < scn.tau_m)],
            "ctype": ctype,
            "overlap_cm": rd(np.maximum(worst, 0.0) * 100.0),
        },
        "human": {"gap_cm": rd(gh), "contact": [int(x) for x in (d_h < scn.tau_m)]},
        "gap_definition": gdef,
        "contact_definition": (
            f"contact = scenario contact distance < tau {scn.tau_m:g} "
            f"m ({'; '.join(f'{p.a}<->{p.b}' for p in pairs)}; "
            "torso pairs = distance to the partner's torso box surface), "
            "robot with the fixed height ratio for the box depth"
        ),
    }
    assert all(len(v) == T for v in out["frames"].values()) and all(
        len(v) == T for v in out["human"].values()
    )
    return out


def load_video_map(path) -> dict:
    f = Path(path)
    return (yaml.safe_load(f.read_text()) or {}).get("videos") or {} if f.is_file() else {}


def _num(v):
    return None if v is None or (isinstance(v, float) and math.isnan(v)) else v


def export_site(
    report_dirs,
    out,
    videos_dir=None,
    videos_config=None,
    npz_dir="data/common",
    robot_config=None,
    metrics="full",
    index=None,
    echo=print,
    runs_root=None,
    charts_dir=None,
    composites_dir=None,
    *,
    inputs_of=None,
) -> Path:
    """Write the site (see the module docstring). The per-frame arrays of a record are computed
    with a robot config and a scenario: `robot_config` (else the clip's robot by name) and the
    scenario rebuilt from the record (`scenario_from_result`), or, with `inputs_of`, the
    (robot config file, Scenario) that `inputs_of(record)` returns for each record, so records
    computed with different robot profiles or with their own scenario files (an InteractionBench
    evaluation set) each keep their own. Every report's version is checked before anything is
    written."""
    out = Path(out)
    report_dirs = list(report_dirs)
    reports = {
        str(rd): check_records(
            json.loads((Path(rd) / "report.json").read_text()), f"{rd}/report.json"
        )
        for rd in report_dirs
    }
    out.mkdir(parents=True, exist_ok=True)
    reg = load_registry()
    keys = resolve(metrics)
    vmap = load_video_map(videos_config or CONFIG_DIR / "videos.yaml")
    manifest = {
        "presets": {p: resolve(p) for p in load_presets()},
        "registry": {},
        "clips": {},
        "note": "Values are copied from report.json; arrays are computed from "
        "the converted clips at export time. "
        "Sources are REPORTED from docs/metrics.pdf, not checked against the papers.",
    }
    no_video, not_run_all = [], {}
    for rd in report_dirs:
        records = [r for r in reports[str(rd)] if r["keypoint_profile"] == PRIMARY]
        if not records:
            raise SystemExit(f"{rd}/report.json has no {PRIMARY} records")
        cid = str(records[0]["clip_id"])
        rows, not_run = long_rows(records, keys)
        for kk, who in not_run.items():
            not_run_all.setdefault(kk, []).extend(who)
        for row in rows:
            r = reg[row["key"]]
            manifest["registry"].setdefault(
                row["metric"],
                {
                    "key": row["key"],
                    "label": r["definition"] or row["key"],
                    "unit": row["unit"],
                    "better": row["better"],
                    "origin": r["origin"],
                    "verified": bool(r["verified_against_paper"]),
                    "source": source_text(r),
                },
            )
        clip = {"scenario": records[0]["result"]["meta"]["scenario"], "runs": [], "values": []}
        longest = 0
        for rec in records:
            res, rid = rec["result"], run_id(rec)
            npz = Path(npz_dir) / f"{cid}_{res['meta']['method']}.npz"
            if not npz.is_file():
                raise SystemExit(
                    f"{npz} not found: per-frame arrays need the converted clip (run "
                    f"`evalkit report ... --npz-dir {npz_dir}` first)"
                )
            c = load_npz(npz)
            if inputs_of is not None:
                own_robot, scn = inputs_of(rec)
                cfg = load_robot_config(own_robot)
            else:
                cfg = (
                    load_robot_config(robot_config) if robot_config else find_robot_config(c.robot)
                )
                scn = scenario_from_result(res)
            cfg = cfg.with_profile(res["meta"]["keypoint_profile"])
            a = run_arrays(c, scn, cfg, res["meta"]["height_ratio_robot_over_human"])
            vfile = (vmap.get(cid) or {}).get(rid)
            video = None
            if vfile and videos_dir:
                src = Path(videos_dir) / vfile
                if src.suffix.lower() not in VIDEO_EXT:
                    raise SystemExit(f"{src}: only {VIDEO_EXT} files are copied into the site")
                if src.is_file():
                    dst = out / "videos" / cid / (rid.replace("/", "_") + src.suffix.lower())
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(src, dst)
                    video = dst.relative_to(out).as_posix()
                else:
                    echo(f"video listed for {cid} {rid} but not found: {src}")
            if video is None:
                no_video.append(f"{cid} {rid}")
            if c.n_frames > longest:
                longest, clip["fps"], clip["human"] = c.n_frames, c.fps, a["human"]
                clip["gap_definition"], clip["contact_definition"] = (
                    a["gap_definition"],
                    a["contact_definition"],
                )
            clip["runs"].append(
                {
                    "id": rid,
                    "method": res["meta"]["method"],
                    "stage": rid.split("/")[1],
                    "video": video,
                    "source": res["meta"]["source"],
                    "source_file": res["meta"].get("source_file"),
                    "fps": c.fps,
                    "n_frames": c.n_frames,
                    "frames": a["frames"],
                }
            )
            for row in rows:
                if row["clip"] == cid and row["variant"] == rec["variant"]:
                    clip["values"].append(
                        {
                            "run": rid,
                            "metric": row["metric"],
                            "value": _num(row["value"]),
                            "degenerate": int(row["degenerate"]),
                        }
                    )
        clip["frames"] = longest
        manifest["clips"][cid] = clip
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, allow_nan=False))
    for (k, why), who in not_run_all.items():
        echo(f"not run: {k}: {why} ({', '.join(sorted(set(who)))})")
    for r in no_video:
        echo(f"no video: {r}")
    if index:
        src = Path(index)
        if src.is_file():
            shutil.copyfile(src, out / "index.html")
        else:
            echo(f"index.html not found at {src}; not copied (pass --index PATH)")
    else:
        echo("no --index given: index.html not copied")
    from .builder_site import write_builder_files
    from .overview_site import build_overview

    build_overview(manifest, out, runs_root, npz_dir, None, charts_dir, composites_dir, echo)
    echo("overview page: overview.html, overview_data.js")
    echo(
        "scenario builder page: "
        f"{', '.join(write_builder_files(out, npz_dir, echo=echo))} (open builder.html)"
    )
    return out / "manifest.json"
