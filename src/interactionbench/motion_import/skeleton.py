"""Paired SMPL body skeleton: primitive source model, forward kinematics, joint export.

Conventions
-----------
World frame: right-handed, Z up, metres. This is the Blender scene built by the SMPL-X
add-on; nothing is recentred and both persons share it.

Quaternions: unit, scalar first (w, x, y, z).

Blender extraction gives, for every frame and bone, the world position of the bone head
and the world orientation ``q`` of the bone, plus the rest orientation ``q_rest``. The
world delta ``D = q * inv(q_rest)`` is the bone's rotation away from its rest pose,
expressed in world axes.

The primitive model gives every body an identity frame at rest. A child body sits at
``rest_head_child - rest_head_parent`` in its parent's frame, so a ball joint holds
``inv(D_parent) * D_child`` and the root free joint holds ``(head_root, D_root)``. Body
origins are bone heads, so forward kinematics of the model reproduces the extracted
heads.

Exported orientations are ``D * Rx(+90 deg)``: the SMPL body frame, which is Y up at rest,
expressed in the Z-up world. This is the frame GMR's SMPL-X offsets expect, so the GMR
setting ``rest_rotation_x_deg`` stays 0 for these files. At rest every exported
orientation equals ``Rx(+90 deg)``.
"""

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

type Array = NDArray[np.float64]

# SMPL / SMPL+H body joints 0-21. Hands and fingers are not part of the export.
BONE_NAMES: tuple[str, ...] = (
    "pelvis",
    "left_hip",
    "right_hip",
    "spine1",
    "left_knee",
    "right_knee",
    "spine2",
    "left_ankle",
    "right_ankle",
    "spine3",
    "left_foot",
    "right_foot",
    "neck",
    "left_collar",
    "right_collar",
    "head",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
)
PARENTS: tuple[int, ...] = (
    -1,
    0,
    0,
    0,
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    9,
    9,
    9,
    12,
    13,
    14,
    16,
    17,
    18,
    19,
)
N_BONES = len(BONE_NAMES)
ROOT = 0

# Rx(+90 deg), scalar first: the SMPL rest frame (Y up) seen from the Z-up world.
REST_FRAME_WXYZ: tuple[float, float, float, float] = (
    math.cos(math.pi / 4),
    math.sin(math.pi / 4),
    0.0,
    0.0,
)

# Primitive geometry. These shapes exist for stature measurement and floor placement
# during preparation; they are not a physical human model.
MASS_PER_BODY_KG = 70.0 / N_BONES
LEAF_RADIUS_M = 0.06
_PREFERRED_CHILD = {"pelvis": "spine1", "spine1": "spine2", "spine2": "spine3", "spine3": "neck"}
_XML_DECIMALS = 6
_ROTATION_TOLERANCE_RAD = 1e-6
_COLORS = ("0.22 0.53 0.90 1", "0.90 0.40 0.22 1", "0.40 0.75 0.35 1", "0.70 0.45 0.80 1")


# ---------------------------------------------------------------------------
# Quaternions (vectorized over leading dimensions)
# ---------------------------------------------------------------------------


def qmul(a: Array, b: Array) -> Array:
    """Hamilton product of scalar-first quaternions."""
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        axis=-1,
    )


def qinv(q: Array) -> Array:
    """Inverse of a unit quaternion (its conjugate)."""
    result = np.array(q, dtype=np.float64, copy=True)
    result[..., 1:] *= -1
    return result


def qnormalize(q: Array) -> Array:
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    return np.asarray(q / np.maximum(norm, 1e-12), dtype=np.float64)


def qmatrix(q: Array) -> Array:
    """Rotation matrices (..., 3, 3) of unit quaternions."""
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack(
        [
            np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
            np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
            np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
        ],
        axis=-2,
    )


def qangle(a: Array, b: Array) -> Array:
    """Rotation angle in radians between unit quaternions, ignoring sign."""
    dot = np.abs(np.sum(a * b, axis=-1))
    return np.asarray(2 * np.arccos(np.clip(dot, 0.0, 1.0)), dtype=np.float64)


# ---------------------------------------------------------------------------
# Model geometry
# ---------------------------------------------------------------------------


def children(parents: tuple[int, ...] = PARENTS) -> dict[int, list[int]]:
    result: dict[int, list[int]] = {index: [] for index in range(len(parents))}
    for index, parent in enumerate(parents):
        if parent >= 0:
            result[parent].append(index)
    return result


def body_offsets(rest_positions: Array) -> Array:
    """Child offsets in the parent body frame, rounded exactly as written to the XML.

    ``rest_positions`` is (persons, 22, 3). Row 0 of the result holds the root body
    position. Forward kinematics and the XML use these same numbers.
    """
    offsets = np.empty_like(rest_positions, dtype=np.float64)
    offsets[:, ROOT] = rest_positions[:, ROOT]
    for index, parent in enumerate(PARENTS):
        if parent >= 0:
            offsets[:, index] = rest_positions[:, index] - rest_positions[:, parent]
    return np.round(offsets, _XML_DECIMALS)


@dataclass(frozen=True)
class Geom:
    """A primitive attached to one body, in that body's frame."""

    body: int
    kind: str  # "capsule" or "sphere"
    start: tuple[float, float, float]
    end: tuple[float, float, float]
    radius: float


def primitive_geoms(offsets: Array) -> list[Geom]:
    """Capsules from each body towards its primary child; spheres on leaf bodies.

    ``offsets`` is one person's (22, 3) result of :func:`body_offsets`.
    """
    tree = children()
    geoms = []
    for body, kids in tree.items():
        if not kids:
            geoms.append(Geom(body, "sphere", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), LEAF_RADIUS_M))
            continue
        primary = kids[0]
        preferred = _PREFERRED_CHILD.get(BONE_NAMES[body])
        for kid in kids:
            if BONE_NAMES[kid] == preferred:
                primary = kid
        direction = offsets[primary].copy()
        length = float(np.linalg.norm(direction))
        if length < 0.01:
            direction = np.array([0.0, 0.0, 0.10])
            length = 0.10
        radius = round(max(0.035, min(0.085, length * 0.15)), 4)
        end = tuple(float(v) for v in np.round(direction, _XML_DECIMALS))
        geoms.append(Geom(body, "capsule", (0.0, 0.0, 0.0), (end[0], end[1], end[2]), radius))
    return geoms


def _number(value: float) -> str:
    text = f"{value:.{_XML_DECIMALS}f}"
    return "0.000000" if text == "-0.000000" else text


def _vector(values: Any) -> str:
    return " ".join(_number(float(v)) for v in values)


def build_source_xml(rest_positions: Array, prefixes: tuple[str, ...]) -> str:
    """Self-contained MJCF with one primitive body tree per person.

    Body ``{prefix}{bone}`` has a ball joint ``{prefix}{bone}_j``; the root has a free
    joint ``{prefix}root``. Geoms are named ``{prefix}{bone}_g``. Persons do not collide
    with themselves. The file has no external references.
    """
    if rest_positions.shape != (len(prefixes), N_BONES, 3):
        raise ValueError("rest positions do not match the person prefixes")
    offsets = body_offsets(rest_positions)
    root = ET.Element("mujoco", model="interactionbench_source_pair")
    root.append(
        ET.Comment(
            " Generated by interactionbench import-motion. Primitive preparation model for"
            " stature measurement and kinematic checks; not a physical human model. "
        )
    )
    ET.SubElement(root, "compiler", angle="radian")
    ET.SubElement(root, "option", timestep="0.002", gravity="0 0 -9.81")
    default = ET.SubElement(root, "default")
    ET.SubElement(default, "joint", damping="2.0", armature="0.01")
    ET.SubElement(default, "geom", condim="3")
    world = ET.SubElement(root, "worldbody")
    others = sum(2 ** (index + 1) for index in range(len(prefixes)))
    ET.SubElement(
        world,
        "geom",
        name="floor",
        type="plane",
        size="10 10 0.1",
        contype="1",
        conaffinity=str(others),
        rgba="0.55 0.55 0.55 1",
    )
    for person, prefix in enumerate(prefixes):
        own = 2 ** (person + 1)
        style = {
            "contype": str(own),
            "conaffinity": str(1 + others - own),
            "rgba": _COLORS[person % len(_COLORS)],
        }
        geoms = {geom.body: geom for geom in primitive_geoms(offsets[person])}
        _add_body(world, ROOT, prefix, offsets[person], geoms, style)
    ET.indent(root, space="  ")
    return ET.tostring(root, encoding="unicode") + "\n"


def _add_body(
    parent: ET.Element,
    body: int,
    prefix: str,
    offsets: Array,
    geoms: dict[int, Geom],
    style: dict[str, str],
) -> None:
    name = f"{prefix}{BONE_NAMES[body]}"
    element = ET.SubElement(parent, "body", name=name, pos=_vector(offsets[body]))
    if body == ROOT:
        ET.SubElement(element, "freejoint", name=f"{prefix}root")
    else:
        ET.SubElement(element, "joint", name=f"{name}_j", type="ball")
    geom = geoms[body]
    attributes = {
        "name": f"{name}_g",
        "type": geom.kind,
        "size": f"{geom.radius:.4f}",
        **style,
        "mass": f"{MASS_PER_BODY_KG:.4f}",
    }
    if geom.kind == "capsule":
        attributes["fromto"] = _vector((*geom.start, *geom.end))
    ET.SubElement(element, "geom", attributes)
    for kid in children()[body]:
        _add_body(element, kid, prefix, offsets, geoms, style)


# ---------------------------------------------------------------------------
# Kinematics
# ---------------------------------------------------------------------------


def world_deltas(quaternions: Array, rest_quaternions: Array) -> Array:
    """``D = q * inv(q_rest)`` for (frames, persons, 22, 4) and (persons, 22, 4)."""
    return qnormalize(qmul(quaternions, qinv(rest_quaternions)[None]))


def forward_kinematics(offsets: Array, roots: Array, deltas: Array) -> Array:
    """Body origins (frames, persons, 22, 3) of the primitive model.

    ``offsets`` is (persons, 22, 3) from :func:`body_offsets`, ``roots`` the root body
    positions (frames, persons, 3) and ``deltas`` the world deltas (frames, persons, 22, 4).
    """
    rotations = qmatrix(deltas)
    frames, persons = deltas.shape[:2]
    positions = np.empty((frames, persons, N_BONES, 3), dtype=np.float64)
    positions[:, :, ROOT] = roots
    for body, parent in enumerate(PARENTS):
        if parent < 0:
            continue
        positions[:, :, body] = positions[:, :, parent] + np.einsum(
            "fpij,pj->fpi", rotations[:, :, parent], offsets[:, body]
        )
    return positions


def lowest_geom_point(offsets: Array, positions: Array, deltas: Array) -> float:
    """Lowest world z of any primitive geom for one frame of all persons.

    ``positions`` and ``deltas`` are (persons, 22, 3) and (persons, 22, 4).
    """
    rotations = qmatrix(deltas)
    lowest = math.inf
    for person in range(offsets.shape[0]):
        for geom in primitive_geoms(offsets[person]):
            origin = positions[person, geom.body]
            rotation = rotations[person, geom.body]
            start = origin + rotation @ np.array(geom.start)
            end = origin + rotation @ np.array(geom.end)
            lowest = min(lowest, float(min(start[2], end[2])) - geom.radius)
    return lowest


def export_rotations(deltas: Array) -> Array:
    """World orientations of the SMPL body frames: ``D * Rx(+90 deg)``."""
    rest = np.broadcast_to(np.array(REST_FRAME_WXYZ), deltas.shape)
    return qnormalize(qmul(deltas, rest))


def check_rest_convention(rest_positions: Array) -> dict[str, Any]:
    """Confirm each rest skeleton stands upright in the Z-up world with left on +x.

    These are the conventions the export and GMR's SMPL-X tables rely on. A violation
    means the add-on produced a different frame and the conversion would be wrong.
    """
    index = {name: i for i, name in enumerate(BONE_NAMES)}
    report = []
    for person, rest in enumerate(rest_positions):
        up = float(rest[index["head"], 2] - rest[index["pelvis"], 2])
        left = float(rest[index["left_hip"], 0] - rest[index["right_hip"], 0])
        shoulders = float(rest[index["left_shoulder"], 0] - rest[index["right_shoulder"], 0])
        if up < 0.3 or left <= 0.02 or shoulders <= 0.05:
            raise ValueError(
                f"Rest skeleton {person + 1} is not upright in a Z-up frame with its left side "
                f"on +x (head-pelvis dz={up:.3f} m, left-right hip dx={left:.3f} m, "
                f"shoulder dx={shoulders:.3f} m)"
            )
        report.append(
            {"head_above_pelvis_m": up, "hip_width_x_m": left, "shoulder_width_x_m": shoulders}
        )
    return {"passed": True, "persons": report}


def mujoco_check(
    xml: str,
    prefixes: tuple[str, ...],
    positions: Array,
    deltas: Array,
    tolerance_m: float = 1e-5,
) -> dict[str, Any]:
    """Compile the source model and compare MuJoCo kinematics with the NumPy result.

    ``positions`` are the exported body origins (frames, persons, 22, 3), ``deltas`` the
    world deltas. Raises ``ValueError`` when the model does not reproduce them.
    """
    import mujoco

    model = mujoco.MjModel.from_xml_string(xml)
    persons = len(prefixes)
    expected_nq = persons * (7 + (N_BONES - 1) * 4)
    expected_nv = persons * (6 + (N_BONES - 1) * 3)
    if (model.nq, model.nv) != (expected_nq, expected_nv):
        raise ValueError(
            f"Source model has nq={model.nq}, nv={model.nv}; expected {expected_nq}, {expected_nv}"
        )
    data = mujoco.MjData(model)

    def address(prefix: str, body: int) -> int:
        joint = f"{prefix}root" if body == ROOT else f"{prefix}{BONE_NAMES[body]}_j"
        identifier = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint)
        if identifier < 0:
            raise ValueError(f"Source model lacks joint {joint}")
        return int(model.jnt_qposadr[identifier])

    addresses = [[address(prefix, body) for body in range(N_BONES)] for prefix in prefixes]
    bodies = [
        [
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{prefix}{name}")
            for name in BONE_NAMES
        ]
        for prefix in prefixes
    ]
    # Ball joint rotations inv(D_parent) * D_child; the root row is unused.
    local = qnormalize(qmul(qinv(deltas[:, :, [max(p, 0) for p in PARENTS]]), deltas))
    position_error = 0.0
    rotation_error = 0.0
    for frame in range(positions.shape[0]):
        qpos = model.qpos0.copy()
        for person in range(persons):
            for body in range(N_BONES):
                start = addresses[person][body]
                if body == ROOT:
                    qpos[start : start + 3] = positions[frame, person, ROOT]
                    qpos[start + 3 : start + 7] = deltas[frame, person, ROOT]
                else:
                    qpos[start : start + 4] = local[frame, person, body]
        data.qpos[:] = qpos
        mujoco.mj_kinematics(model, data)
        for person in range(persons):
            ids = bodies[person]
            position_error = max(
                position_error,
                float(np.max(np.linalg.norm(data.xpos[ids] - positions[frame, person], axis=-1))),
            )
            rotation_error = max(
                rotation_error, float(np.max(qangle(data.xquat[ids], deltas[frame, person])))
            )
    report: dict[str, Any] = {
        "engine": "mujoco",
        "version": str(mujoco.__version__),
        "nq": int(model.nq),
        "nv": int(model.nv),
        "frames": int(positions.shape[0]),
        "max_position_error_m": position_error,
        "max_rotation_error_rad": rotation_error,
        "tolerance_m": tolerance_m,
        "tolerance_rad": _ROTATION_TOLERANCE_RAD,
        "passed": position_error <= tolerance_m and rotation_error <= _ROTATION_TOLERANCE_RAD,
    }
    if not report["passed"]:
        raise ValueError(
            f"MuJoCo kinematics of the source model disagree with the export: "
            f"position {position_error:.3g} m, rotation {rotation_error:.3g} rad"
        )
    return report
