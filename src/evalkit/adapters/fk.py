"""MuJoCo forward kinematics on a robot MJCF. mujoco is imported lazily (optional dependency)."""

from __future__ import annotations

import numpy as np

from .common import AdapterError

DEFAULT_EXCLUDE_BODIES = ("world", "head_mocap", "imu_in_torso")  # helper bodies, not robot links


def _mj():
    try:
        import mujoco
    except ImportError as e:
        raise AdapterError(
            "forward kinematics needs the `mujoco` package (pip install mujoco)"
        ) from e
    return mujoco


def load_model(mjcf):
    mj = _mj()
    try:
        return mj.MjModel.from_xml_path(str(mjcf))
    except Exception as e:
        raise AdapterError(f"cannot load MJCF {mjcf}: {e}") from e


def body_names(model, exclude=DEFAULT_EXCLUDE_BODIES) -> tuple:
    mj = _mj()
    names = [mj.mj_id2name(model, mj.mjtObj.mjOBJ_BODY, i) for i in range(model.nbody)]
    return tuple(n for n in names if n and n not in exclude)


def joint_info(model) -> dict:
    """Non-free joints in qpos order: names, lower, upper, limited (matches dof_pos columns)."""
    mj = _mj()
    idx = [j for j in range(model.njnt) if model.jnt_type[j] != mj.mjtJoint.mjJNT_FREE]
    return {
        "names": [mj.mj_id2name(model, mj.mjtObj.mjOBJ_JOINT, j) for j in idx],
        "lower": model.jnt_range[idx, 0].copy(),
        "upper": model.jnt_range[idx, 1].copy(),
        "limited": model.jnt_limited[idx].astype(bool),
    }


def _check_qpos(model, qpos):
    q = np.asarray(qpos, dtype=np.float64)
    if q.ndim != 2 or q.shape[1] != model.nq:
        raise AdapterError(f"qpos must be (T,{model.nq}) for this MJCF, got {q.shape}")
    return q


def resolve_body(model, name, aliases=None) -> str:
    """The body in `model` that stands for canonical link `name` (itself, else the first alias
    present)."""
    mj = _mj()
    for cand in (name, *((aliases or {}).get(name, ()))):
        if mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, cand) >= 0:
            return cand
    raise AdapterError(
        f"link {name!r} (aliases {list((aliases or {}).get(name, ()))}) not in the MJCF"
    )


def fk_positions(model, qpos, names, aliases=None) -> np.ndarray:
    """(T,J,3) world positions of body ORIGINS (MuJoCo xpos) for the named (canonical) links."""
    mj = _mj()
    q = _check_qpos(model, qpos)
    ids = [
        mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, resolve_body(model, n, aliases)) for n in names
    ]
    data = mj.MjData(model)
    out = np.empty((len(q), len(ids), 3))
    for t in range(len(q)):
        data.qpos[:] = q[t]
        mj.mj_kinematics(model, data)
        out[t] = data.xpos[ids]
    return out


def fk_links(model, qpos, names, aliases=None, derived=None):
    """FK for `names` plus derived points. derived: name -> {"parent": link, "offset_m": (3,)}, each
    computed as  parent origin + R_parent @ offset  (a point rigidly attached to the parent; NOT a
    body in
    the MJCF). Returns (positions (T,J+D,3), all_names)."""
    mj = _mj()
    q = _check_qpos(model, qpos)
    base = fk_positions(model, q, names, aliases)
    derived = derived or {}
    if not derived:
        return base, tuple(names)
    data = mj.MjData(model)
    extra = np.empty((len(q), len(derived), 3))
    specs = [
        (
            mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, resolve_body(model, d["parent"], aliases)),
            np.asarray(d["offset_m"], dtype=np.float64),
        )
        for d in derived.values()
    ]
    for t in range(len(q)):
        data.qpos[:] = q[t]
        mj.mj_kinematics(model, data)
        for k, (bid, off) in enumerate(specs):
            extra[t, k] = data.xpos[bid] + data.xmat[bid].reshape(3, 3) @ off
    return np.concatenate([base, extra], axis=1), (*names, *derived)


def _descendants(model, bid: int) -> list:
    out = []
    for i in range(model.nbody):
        j = i
        while j > 0 and j != bid:
            j = int(model.body_parentid[j])
        if j == bid:
            out.append(i)
    return out


def foot_sole_z(model, qpos, foot_bodies) -> np.ndarray:
    """(T,F) lowest world z of the collision SPHERE and CAPSULE geoms attached to each foot body or
    any body below it
    in the kinematic tree (holosoma's G1 puts its foot spheres on child bodies; the mjlab G1 has
    capsules on the ankle link).
    Sphere: centre z - radius. Capsule: centre z - |axis z| * half length - radius (the axis is the
    geom frame's z axis).

    For the G1 these are the foot contact spheres (4 in the GMR MJCF, 5 in holosoma's), so this is
    the real
    sole height with the true foot orientation, not an upright assumption. Collision meshes are not
    used."""
    mj = _mj()
    q = _check_qpos(model, qpos)
    groups = []
    for b in foot_bodies:
        bid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, b)
        if bid < 0:
            raise AdapterError(f"foot body {b!r} not in the MJCF")
        bodies = set(_descendants(model, bid))
        g = np.array(
            [
                k
                for k in range(model.ngeom)
                if int(model.geom_bodyid[k]) in bodies
                and (
                    model.geom_type[k] == mj.mjtGeom.mjGEOM_SPHERE
                    or model.geom_type[k] == mj.mjtGeom.mjGEOM_CAPSULE
                )
            ],
            dtype=int,
        )
        if len(g) == 0:
            raise AdapterError(
                f"foot body {b!r} has no sphere geoms (on it or below it; capsule geoms count too)"
            )
        groups.append(g)
    data = mj.MjData(model)
    out = np.empty((len(q), len(groups)))
    for t in range(len(q)):
        data.qpos[:] = q[t]
        mj.mj_kinematics(model, data)
        for f, g in enumerate(groups):
            half = np.where(
                model.geom_type[g] == mj.mjtGeom.mjGEOM_CAPSULE,
                np.abs(data.geom_xmat[g, 8]) * model.geom_size[g, 1],
                0.0,
            )
            out[t, f] = (data.geom_xpos[g, 2] - half - model.geom_size[g, 0]).min()
    return out
