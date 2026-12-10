"""Convert one run directory (<runs_root>/<clip>/<robot>/<method>/) into a ClipData.

Layout read: p1.pkl, p2.pkl, meta.json. Robot link positions come from MuJoCo FK on the MJCF;
no floor snapping, no smoothing, floor height 0. Time alignment is an explicit integer stride,
recorded in `provenance`. Joint-limit and pinned-joint observations are recorded, not corrected.
"""

from __future__ import annotations

import json
from pathlib import Path

from ..schema import ClipData
from . import diagnostics, fk
from .common import AdapterError, build_qpos, load_motion_pkl, stride_for, stride_indices
from .human import DEFAULT_HUMAN_KEY, load_human_npz


def run_dir(runs_root, clip_id, method, robot_dir: str = "g1") -> Path:
    d = Path(runs_root) / str(clip_id) / robot_dir / method
    if "hs_out" in d.parts:
        raise AdapterError(f"{d}: hs_out is frozen and must not be read")
    for f in ("p1.pkl", "p2.pkl", "meta.json"):
        if not (d / f).is_file():
            raise AdapterError(f"{d}: missing {f}")
    return d


def _find_key(node, key):
    if isinstance(node, dict):
        if key in node:
            return node[key]
        for v in node.values():
            r = _find_key(v, key)
            if r is not None:
                return r
    elif isinstance(node, list):
        for v in node:
            r = _find_key(v, key)
            if r is not None:
                return r
    return None


def _steps(node, out):
    if isinstance(node, dict):
        if "cmd" in node and "label" in node:
            out.append(node)
        for v in node.values():
            _steps(v, out)
    elif isinstance(node, list):
        for v in node:
            _steps(v, out)
    return out


def read_run_meta(path) -> dict:
    """What meta.json says about the run. Layout-tolerant: steps are any dicts with 'label' and
    'cmd'."""
    m = json.loads(Path(path).read_text())
    steps = []
    for st in _steps(m, []):
        tokens = str(st["cmd"]).split()
        script = next((Path(t).name for t in tokens if t.endswith(".py")), None)
        steps.append({"label": st["label"], "script": script, "returncode": st.get("returncode")})
    return {
        "method": m.get("method"),
        "options": _find_key(m, "options"),
        "fps": m.get("fps"),
        "frames": m.get("frames"),
        "p1_model_loaded": _find_key(m, "p1_model_loaded"),
        "p1_qpos_width": _find_key(m, "p1_qpos_width"),
        "steps": steps,
    }


def _observations(model, motion) -> dict:
    ji = fk.joint_info(model)
    if len(ji["names"]) != motion["n_dof"]:
        raise AdapterError(
            f"dof_pos has {motion['n_dof']} columns but the MJCF has {len(ji['names'])} joints"
        )
    rep = diagnostics.joint_limit_report(
        motion["dof_pos"], ji["names"], ji["lower"], ji["upper"], ji["limited"]
    )
    return {
        "joint_limit_violations": {**rep, "joints": rep["joints"][:8]},
        "near_constant_joints": diagnostics.near_constant_joints(
            motion["dof_pos"], ji["names"], lower=ji["lower"], upper=ji["upper"]
        ),
        "n_dof_moving": motion["n_dof_moving"],
        "n_dof": motion["n_dof"],
        "observed_range_rad": {
            n: [float(motion["dof_pos"][:, j].min()), float(motion["dof_pos"][:, j].max())]
            for j, n in enumerate(ji["names"])
        },
        "limits_rad": {
            n: [float(ji["lower"][j]), float(ji["upper"][j])] for j, n in enumerate(ji["names"])
        },
    }


def convert_run(
    *,
    runs_root,
    clip_id,
    method,
    mjcf,
    human_p1,
    human_p2,
    human_fps: float = 30.0,
    human_key: str = DEFAULT_HUMAN_KEY,
    robot: str = "g1",
    robot_dir: str = "g1",
    exclude_bodies=fk.DEFAULT_EXCLUDE_BODIES,
    expected_fps: float = None,
    cfg=None,
    trim_human_tail: int = 0,
) -> ClipData:
    """One run -> ClipData (source = 'reference'). See the module docstring for what is and is not
    done.

    cfg (RobotConfig) supplies the canonical link list (`emit_links`), body aliases for other
    models, derived
    points (e.g. the head) and the foot links for the true sole height. Pass the MJCF the
    retargeter itself used
    (GMR: its MJCF; OmniRetarget: holosoma's g1_29dof.xml): joint limits in the observations come
    from this
    file, and the two G1 models differ (see README)."""
    d = run_dir(runs_root, clip_id, method, robot_dir)
    meta = read_run_meta(d / "meta.json")
    m1, m2 = load_motion_pkl(d / "p1.pkl"), load_motion_pkl(d / "p2.pkl")
    fps, T = m1["fps"], len(m1["dof_pos"])
    if abs(m2["fps"] - fps) > 1e-6 or len(m2["dof_pos"]) != T:
        raise AdapterError(
            f"p1 and p2 differ: fps {fps} vs {m2['fps']}, frames {T} vs {len(m2['dof_pos'])}"
        )
    if meta["fps"] is not None and abs(float(meta["fps"]) - fps) > 1e-3 * fps:
        raise AdapterError(f"meta.json fps {meta['fps']} != pkl fps {fps}")
    fr = meta["frames"] or {}
    if fr.get("p1") is not None and int(fr["p1"]) != T:
        raise AdapterError(f"meta.json says {fr['p1']} frames for p1 but the pkl has {T}")
    warnings = []
    if expected_fps is not None and abs(fps - expected_fps) > 0.1:
        warnings.append(
            f"pkl fps {fps} differs from the {expected_fps} expected for this method family"
        )

    h1, h2 = load_human_npz(human_p1, human_key), load_human_npz(human_p2, human_key)
    st = stride_for(fps, human_fps)
    idx = stride_indices(T, st["stride"])
    nh, nh2 = len(h1["pos"]), len(h2["pos"])
    diff = nh - len(idx)
    check = {
        "robot_frames_after_stride": int(len(idx)),
        "human_frames": int(nh),
        "difference_human_minus_robot": int(diff),
        "allowed_trim_human_tail": int(trim_human_tail),
    }
    if nh != nh2:
        raise AdapterError(f"human p1 and p2 differ in length ({nh} vs {nh2})")
    trimmed = 0
    if diff == 0:
        check["result"] = "frame counts match; nothing trimmed"
    elif trim_human_tail <= 0:
        raise AdapterError(
            f"after stride {st['stride']} the robot has {len(idx)} frames but "
            f"the human has {nh} (difference {diff}): "
            "not trimming or padding silently; pass --trim-human-tail N to "
            "allow dropping up to N trailing human frames"
        )
    elif 0 < diff <= trim_human_tail:
        trimmed = diff
        h1, h2 = ({**h, "pos": h["pos"][: len(idx)]} for h in (h1, h2))
        check["result"] = (
            f"OK: dropped the last {diff} human frame(s) (difference {diff} "
            f"<= allowed {trim_human_tail})"
        )
    else:
        raise AdapterError(
            f"--trim-human-tail {trim_human_tail}: frame check FAILED: robot "
            f"{len(idx)} frames after stride {st['stride']}, "
            f"human {nh}, difference {diff} (allowed: 1..{trim_human_tail} "
            "human frames more than the robot); refusing to trim"
        )
    model = fk.load_model(mjcf)
    aliases = dict(cfg.body_aliases) if cfg else {}
    derived = dict(cfg.derived_links) if cfg else {}
    base_names = (
        tuple(cfg.emit_links) if cfg and cfg.emit_links else fk.body_names(model, exclude_bodies)
    )
    q1 = build_qpos(m1["root_pos"], m1["root_rot"], m1["dof_pos"])[idx]
    q2 = build_qpos(m2["root_pos"], m2["root_rot"], m2["dof_pos"])[idx]
    pos1, names = fk.fk_links(model, q1, base_names, aliases, derived)
    pos2, _ = fk.fk_links(model, q2, base_names, aliases, derived)
    sole1 = sole2 = None
    if cfg and cfg.foot_links:
        sole1, sole2 = (fk.foot_sole_z(model, q, cfg.foot_links) for q in (q1, q2))
    prov = {
        "adapter": "evalkit.adapters.runs",
        "run_dir": str(d),
        "meta": meta,
        "robot_fps_native": fps,
        "robot_frames_native": T,
        **st,
        "resample": (
            f"stride {st['stride']}: output frame i = native frame i*{st['stride']}"
            if st["stride"] > 1
            else "none"
        ),
        "robot_frames_used": {"first": int(idx[0]), "last": int(idx[-1]), "n": int(len(idx))},
        "frame0_mapping": "output frame 0 = robot native frame 0 "
        "= human frame 0 (ASSUMED, unverified; "
        "see `evalkit verify-adapter` alignment lags)",
        "human_fps_declared": human_fps,
        "human_tail_trimmed_frames": trimmed,
        "frame_check": check,
        "human_tail_trim_note": (
            f"the last {trimmed} human frame(s) were dropped because the "
            "robot run has fewer frames after the stride "
            "(opt-in --trim-human-tail; GUESS: the retargeter dropped its last raw frame)"
            if trimmed
            else None
        ),
        "human_source": {
            "p1": h1["path"],
            "p2": h2["path"],
            "key": human_key,
            "dtype": h1["dtype"],
            "height_p1": h1["height"],
            "height_p2": h2["height"],
        },
        "mjcf": str(mjcf),
        "fk": "mujoco mj_kinematics, body origins (xpos)",
        "link_names_source": "config emit_links"
        if cfg and cfg.emit_links
        else f"all MJCF bodies except {list(exclude_bodies)}",
        "derived_links": {
            k: {"parent": v["parent"], "offset_m": list(v["offset_m"])} for k, v in derived.items()
        },
        "aliases_used": {
            n: fk.resolve_body(model, n, aliases)
            for n in names[: len(base_names)]
            if fk.resolve_body(model, n, aliases) != n
        },
        "sole_z": (
            None
            if sole1 is None
            else "per frame: lowest collision-sphere bottom (centre z - radius) of each foot body "
            f"and its descendants, feet {list(cfg.foot_links)}; collision meshes not used"
        ),
        "joint_limits_from": str(mjcf),
        "root_rot_convention": "xyzw in the pkl, converted to wxyz in qpos",
        "floor_height_m": 0.0,
        "floor_snap": "none",
        "smoothing": "none",
        "observations": {"robot1": _observations(model, m1), "robot2": _observations(model, m2)},
        "warnings": warnings,
    }
    return ClipData(
        fps=st["output_fps"],
        link_names=names,
        pos_r1=pos1,
        pos_r2=pos2,
        sole_z_r1=sole1,
        sole_z_r2=sole2,
        qpos_r1=q1,
        qpos_r2=q2,
        pos_h1=h1["pos"],
        pos_h2=h2["pos"],
        clip_id=str(clip_id),
        method=method,
        robot=robot,
        source="reference",
        provenance=json.dumps(prov),
    )
