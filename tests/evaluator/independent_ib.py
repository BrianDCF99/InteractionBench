"""An independent recomputation of three physics numbers straight from an InteractionBench outcome
(run.sqlite3) and its reference.json.

It imports nothing from evalkit: only json, sqlite3, numpy, yaml and MuJoCo (for the forward
kinematics of the reference). It is a second,
separately written implementation of the definitions in evalkit/ib_physics.py, so that a mistake
in one of them shows up as a difference:
  * hand gap, window mean (cm): handshake = right wrist link to right wrist link, hug = closest of
  the four wrist-link pairs;
  * fall time by rule A: the START of the first stretch in which the pelvis stays below 0.45 m for
  at least 0.2 s (InteractionBench's docs);
  * MPJPE (m): mean over frames and links of the distance between FK(outcome configuration) and
  FK(reference qpos), links = the robot
    config's emit_links plus the derived head point.
Frames: every `stride`-th reference sample (stride = round(native fps / 30)); each kept frame
takes the sampled state nearest in time (a tie goes
to the earlier one). Actors are taken in sorted order: robot 1 = first, robot 2 = second.
"""

import json
import math
import sqlite3
from pathlib import Path

import numpy as np

HELPER_BODIES = ("world", "head_mocap", "imu_in_torso")
FALL_Z_M, FALL_MIN_S = 0.45, 0.2
HUMAN_FPS = 30.0


def read_reference(path):
    """-> (times_ns int64 (N,), {actor id: qpos (N, nq)}, sorted actor ids)."""
    ref = json.loads(Path(path).read_text(encoding="utf-8"))
    ids = sorted(ref["actors"])
    return (
        np.asarray(ref["times_ns"], dtype=np.int64),
        {a: np.asarray(ref["actors"][a]["qpos"], dtype=float) for a in ids},
        ids,
    )


def kept(times_ns, human_fps=HUMAN_FPS):
    """-> (indices of the kept reference samples, their times in s, the clip fps). stride =
    round(native fps / human fps)."""
    native = 1e9 / float(np.median(np.diff(times_ns)))
    stride = max(1, int(round(native / human_fps)))
    idx = np.arange(0, len(times_ns), stride)
    return idx, times_ns[idx] / 1e9, 1e9 / float(np.median(np.diff(times_ns[idx])))


def read_states(run_dir, ids):
    """-> dict: dt_s, time_s (S,), config {id: (S, nq)}, pelvis_z {id: (S,)}, body {id: {body
    name: (S, 3)}} from the rows that carry a state."""
    db = Path(run_dir) / "run.sqlite3"
    con = sqlite3.connect(f"file:{db.resolve().as_posix()}?mode=ro&immutable=1", uri=True)
    try:
        dt = (
            int(
                json.loads(con.execute("select manifest from run where id = 1").fetchone()[0])[
                    "timestep_ns"
                ]
            )
            / 1e9
        )
        rows = [
            json.loads(r[0])
            for r in con.execute("select state from step where state is not null order by tick")
        ]
    finally:
        con.close()
    out = {
        "dt_s": dt,
        "time_s": np.array([s["time_s"] for s in rows], dtype=float),
        "config": {},
        "pelvis_z": {},
        "body": {},
    }
    for a in ids:
        out["config"][a] = np.array([s["actors"][a]["configuration"] for s in rows], dtype=float)
        out["pelvis_z"][a] = np.array(
            [s["actors"][a]["body_poses"]["pelvis"][2] for s in rows], dtype=float
        )
        names = rows[0]["actors"][a]["body_poses"].keys()
        out["body"][a] = {
            n: np.array([s["actors"][a]["body_poses"][n][:3] for s in rows], dtype=float)
            for n in names
        }
    return out


def nearest_state(state_time_s, t_keep_s):
    """Index of the sampled state nearest to each kept time (argmin takes the earlier one on a
    tie)."""
    return np.abs(np.asarray(state_time_s)[:, None] - np.asarray(t_keep_s)[None, :]).argmin(0)


def rule_a(time_s, pelvis_z, dt_s, z_m=FALL_Z_M, min_s=FALL_MIN_S):
    """Start time of the first stretch of consecutive states with pelvis z < z_m that lasts at
    least min_s (last - first + dt), else None."""
    low = np.asarray(pelvis_z) < z_m
    edges = np.flatnonzero(np.diff(np.concatenate([[0], low.astype(int), [0]])))
    for s, e in zip(edges[::2], edges[1::2], strict=False):  # runs [s, e) of low states
        if time_s[e - 1] - time_s[s] + dt_s >= min_s - 1e-9:
            return float(time_s[s])
    return None


def first_fall_frame(times_s, fps):
    """ceil(first fall time x fps) over the robots' fall times (None entries ignored), the frame
    the page marks."""
    t = [x for x in times_s if x is not None]
    return None if not t else int(math.ceil(min(t) * fps - 1e-9))


def fk(model_xml, qpos, names, head_parent="torso_link", head_offset=(0.0, 0.0, 0.4)):
    """(T, len(names)+1, 3): body ORIGINS by MuJoCo forward kinematics, then the derived head
    point (parent origin + R_parent @ offset)."""
    import mujoco

    m = mujoco.MjModel.from_xml_path(str(model_xml))
    d = mujoco.MjData(m)
    ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in names]
    hp = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, head_parent)
    assert min(ids) >= 0 and hp >= 0, "a link is missing in the model"
    out = np.empty((len(qpos), len(ids) + 1, 3))
    for t, q in enumerate(qpos):
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        out[t, :-1] = d.xpos[ids]
        out[t, -1] = d.xpos[hp] + d.xmat[hp].reshape(3, 3) @ np.asarray(head_offset, dtype=float)
    return out


def link_names(model_xml, emit_links=None):
    """The configured emit_links, or (no list given) every body of the model except the world and
    the helper bodies, in model order."""
    if emit_links:
        return list(emit_links)
    import mujoco

    m = mujoco.MjModel.from_xml_path(str(model_xml))
    return [
        mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i)
        for i in range(m.nbody)
        if mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i) not in HELPER_BODIES
    ]


def wrist_gap_cm(p1, p2, scenario):
    """(T,) hand gap in cm from the wrist-link origins p1, p2 = {"left": (T,3), "right": (T,3)}:
    handshake right-right, hug min over the 4 pairs."""
    if scenario == "hug":
        return 100.0 * np.min(
            [
                np.linalg.norm(p1[a] - p2[b], axis=-1)
                for a in ("left", "right")
                for b in ("left", "right")
            ],
            axis=0,
        )
    return 100.0 * np.linalg.norm(p1["right"] - p2["right"], axis=-1)


def window_mean(series, windows):
    """Mean over the frames inside the half-open windows [(start, end), ...]."""
    m = np.zeros(len(series), bool)
    for s, e in windows:
        m[s:e] = True
    return float(np.mean(np.asarray(series)[m]))


def mpjpe(a, b):
    """Mean over frames and links of ||a - b||, a and b (T, J, 3)."""
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b), axis=-1).mean())


def recompute(run_dir, model_xml, scenario, windows, emit_links=None):
    """Everything above for one outcome folder (it must hold reference.json and run.sqlite3).
    Returns a flat dict of the numbers."""
    times_ns, qpos, ids = read_reference(Path(run_dir) / "reference.json")
    idx, t_keep, fps = kept(times_ns)
    st = read_states(run_dir, ids)
    sel = nearest_state(st["time_s"], t_keep)
    names = link_names(model_xml, emit_links)
    ref_pos = [fk(model_xml, qpos[a][idx], names) for a in ids]
    sim_pos = [fk(model_xml, st["config"][a][sel], names) for a in ids]

    def wl(P):
        return {s: P[:, names.index(f"{s}_wrist_yaw_link")] for s in ("left", "right")}

    res = {
        "fps": fps,
        "n_frames": len(idx),
        "gap_ref_cm": window_mean(wrist_gap_cm(wl(ref_pos[0]), wl(ref_pos[1]), scenario), windows),
        "gap_sim_cm": window_mean(wrist_gap_cm(wl(sim_pos[0]), wl(sim_pos[1]), scenario), windows),
        "fall_s": [rule_a(st["time_s"], st["pelvis_z"][a], st["dt_s"]) for a in ids],
    }
    res["first_fall_s"] = min([t for t in res["fall_s"] if t is not None], default=None)
    res["first_fall_frame"] = first_fall_frame(res["fall_s"], fps)
    res["mpjpe_m"] = [mpjpe(sim_pos[i], ref_pos[i]) for i in range(2)]
    if all(
        "left_wrist_yaw_link" in st["body"][a] for a in ids
    ):  # the raw world poses of the sampled states, no FK at all

        def bp(a):
            return {s: st["body"][a][f"{s}_wrist_yaw_link"][sel] for s in ("left", "right")}

        res["gap_sim_from_body_poses_cm"] = window_mean(
            wrist_gap_cm(bp(ids[0]), bp(ids[1]), scenario), windows
        )
    return res
