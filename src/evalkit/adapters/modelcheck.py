"""Compare two MJCFs of the same robot: joint names, order, ranges, axes and body origins.

Use it before sharing one FK model between two retargeters. Body origins are compared relative to
the
root body at zero pose and at random poses (joints drawn inside BOTH models' ranges, random base
pose).
"""

from __future__ import annotations

import numpy as np

from . import fk
from .common import AdapterError


def _joints(mj, m):
    ji = fk.joint_info(m)
    axes = [m.jnt_axis[j].copy() for j in range(m.njnt) if m.jnt_type[j] != mj.mjtJoint.mjJNT_FREE]
    return ji, np.array(axes)


def compare_models(
    mjcf_a, mjcf_b, aliases=None, n_random: int = 300, seed: int = 0, tol_mm: float = 1.0
) -> dict:
    """aliases: body name in A -> alternative names in B. Returns a dict (see format_compare)."""
    mj = fk._mj()
    ma, mb = fk.load_model(mjcf_a), fk.load_model(mjcf_b)
    if ma.nq != mb.nq:
        raise AdapterError(f"models have different nq: {ma.nq} vs {mb.nq}")
    ja, axa = _joints(mj, ma)
    jb, axb = _joints(mj, mb)
    out = {"nq": [int(ma.nq), int(mb.nq)], "same_joint_names_and_order": ja["names"] == jb["names"]}
    diffs = []
    for k, (na, nb) in enumerate(zip(ja["names"], jb["names"], strict=False)):
        ra = (float(ja["lower"][k]), float(ja["upper"][k]))
        rb = (float(jb["lower"][k]), float(jb["upper"][k]))
        axis_diff = float(np.abs(axa[k] - axb[k]).max())
        if (
            na != nb
            or max(abs(ra[0] - rb[0]), abs(ra[1] - rb[1])) > 1e-4
            or axis_diff > 1e-6
            or bool(ja["limited"][k]) != bool(jb["limited"][k])
        ):
            diffs.append(
                {"joint_a": na, "joint_b": nb, "range_a": ra, "range_b": rb, "axis_diff": axis_diff}
            )
    out["joint_differences"] = diffs
    out["n_joints"] = len(ja["names"])

    names_a = [mj.mj_id2name(ma, mj.mjtObj.mjOBJ_BODY, i) for i in range(1, ma.nbody)]
    names_b = [mj.mj_id2name(mb, mj.mjtObj.mjOBJ_BODY, i) for i in range(1, mb.nbody)]
    pairs = []
    for n in names_a:
        for cand in (n, *((aliases or {}).get(n, ()))):
            if cand in names_b:
                pairs.append((n, cand))
                break
    out["bodies_only_in_a"] = [n for n in names_a if n not in {p[0] for p in pairs}]
    out["bodies_only_in_b"] = [n for n in names_b if n not in {p[1] for p in pairs}]
    ia = [mj.mj_name2id(ma, mj.mjtObj.mjOBJ_BODY, a) for a, _ in pairs]
    ib = [mj.mj_name2id(mb, mj.mjtObj.mjOBJ_BODY, b) for _, b in pairs]
    da, db = mj.MjData(ma), mj.MjData(mb)

    def pose(q, rel):
        da.qpos[:], db.qpos[:] = q, q
        mj.mj_kinematics(ma, da)
        mj.mj_kinematics(mb, db)
        pa, pb = da.xpos[ia], db.xpos[ib]
        if rel:
            pa, pb = pa - da.xpos[1], pb - db.xpos[1]
        return np.linalg.norm(pa - pb, axis=1) * 1000.0

    q0 = np.zeros(ma.nq)
    q0[3] = 1.0
    zero = pose(q0, rel=True)
    rng = np.random.default_rng(seed)
    lo, hi = np.maximum(ja["lower"], jb["lower"]), np.minimum(ja["upper"], jb["upper"])
    worst = np.zeros(len(pairs))
    for _ in range(n_random):
        q = np.zeros(ma.nq)
        quat = rng.normal(size=4)
        q[3:7], q[:3] = quat / np.linalg.norm(quat), rng.normal(size=3)
        q[7:] = rng.uniform(lo, hi)
        worst = np.maximum(worst, pose(q, rel=False))
    out["tol_mm"] = tol_mm
    out["bodies"] = [
        {"a": a, "b": b, "zero_pose_mm": float(z), "random_pose_max_mm": float(w)}
        for (a, b), z, w in zip(pairs, zero, worst, strict=False)
    ]
    out["n_bodies_over_tol_random_poses"] = int((worst > tol_mm).sum())
    out["n_bodies_compared"] = len(pairs)
    out["match_within_tol"] = bool((worst <= tol_mm).all()) and not diffs
    return out


def format_compare(r: dict, key_bodies=()) -> str:
    L = [
        f"nq {r['nq'][0]} vs {r['nq'][1]}; {r['n_joints']} joints; same "
        f"names and order: {r['same_joint_names_and_order']}",
        "JOINTS that differ in range/axis/limited: "
        f"{len(r['joint_differences'])} of {r['n_joints']}",
    ]
    for d in r["joint_differences"]:
        L.append(
            f"  {d['joint_a']:<28} A [{d['range_a'][0]:.4f}, "
            f"{d['range_a'][1]:.4f}]  B [{d['range_b'][0]:.4f}, {d['range_b'][1]:.4f}]"
            + (f"  axis diff {d['axis_diff']:.2g}" if d["axis_diff"] > 1e-6 else "")
        )
    L += [
        f"BODIES only in A: {r['bodies_only_in_a']}",
        f"BODIES only in B: {r['bodies_only_in_b']}",
        f"BODY ORIGINS ({r['n_bodies_compared']} shared): world-position "
        f"difference over random poses, tolerance {r['tol_mm']} mm; "
        f"{r['n_bodies_over_tol_random_poses']} bodies exceed it",
    ]
    for b in sorted(r["bodies"], key=lambda x: -x["random_pose_max_mm"]):
        if b["random_pose_max_mm"] > r["tol_mm"] or b["a"] in key_bodies:
            L.append(
                f"  {b['a']:<28} ~ {b['b']:<28} zero pose (rel. root) "
                f"{b['zero_pose_mm']:7.3f} mm   random poses max "
                f"{b['random_pose_max_mm']:7.3f} mm"
            )
    L.append(
        "VERDICT: "
        + (
            "models agree within tolerance"
            if r["match_within_tol"]
            else "models DIFFER: do not share one FK model between the two retargeters"
        )
    )
    return "\n".join(L)
