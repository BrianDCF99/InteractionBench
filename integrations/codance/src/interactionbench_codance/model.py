"""Model descriptors for the CoDance robot and its kinematic partner.

The robot profile is a floating-base MJCF whose motors are MuJoCo affine-bias position
servos: `force = gain * ctrl + bias0 + bias1 * q + bias2 * qdot`. The simulation rewrites
the gain and bias terms every step from the controller's impedance command, so a
torque motor with no bias term cannot express the command and is rejected.

Effort limits come from `forcerange` and `actuatorfrcrange` only. `ctrlrange` bounds
the position target of a servo and is applied to the target separately.
"""

from __future__ import annotations

import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np

from interactionbench.api import InteractionBenchError, Joint, Model
from interactionbench.files import directory_hash
from interactionbench.mujoco_simulation import effort_limits, quaternion_indices

_GEOM_TYPES = {
    0: "plane",
    2: "sphere",
    3: "capsule",
    4: "ellipsoid",
    5: "cylinder",
    6: "box",
    7: "mesh",
}


def _names(native: Any, path: Path) -> tuple[tuple[str, ...], tuple[str, ...]]:
    joints = tuple(native.joint(i).name for i in range(native.njnt))
    bodies = tuple(native.body(i).name for i in range(1, native.nbody))
    if any(not name or "/" in name for name in bodies + joints):
        raise InteractionBenchError(
            f"{path.name}: body and joint names must be non-empty and slash-free"
        )
    return joints, bodies


def free_root(engine: Any, native: Any) -> int | None:
    """qpos address of the single floating root, or None for a fixed base."""
    roots = [
        int(native.jnt_qposadr[j])
        for j in range(native.njnt)
        if int(native.jnt_type[j]) == int(engine.mjtJoint.mjJNT_FREE)
    ]
    if len(roots) > 1:
        raise InteractionBenchError("A CoDance actor may have at most one floating root")
    return roots[0] if roots else None


def robot_model(engine: Any, path: Path) -> tuple[Any, Model]:
    """Load the robot XML, verify the servo profile, and build its descriptor."""
    try:
        native = engine.MjModel.from_xml_path(str(path))
    except (OSError, ValueError) as error:
        raise InteractionBenchError(f"Cannot load robot model {path}: {error}") from error

    if native.nu == 0 or native.nbody < 2:
        raise InteractionBenchError(f"{path.name}: robot needs at least one body and actuator")
    if np.any(native.body_gravcomp):
        raise InteractionBenchError(f"{path.name}: body gravity compensation is not supported")
    if np.any(native.body_mocapid >= 0) or np.any(native.geom_bodyid == 0):
        raise InteractionBenchError(
            f"{path.name}: robot model must not contain mocap or world geoms"
        )
    joints_by_id, bodies = _names(native, path)
    free_root(engine, native)

    channels = []
    seen_joints: set[int] = set()
    for motor in range(native.nu):
        name = native.actuator(motor).name
        if not name or "/" in name:
            raise InteractionBenchError(
                f"{path.name}: actuator {motor} needs a non-empty, slash-free name"
            )
        if int(native.actuator_trntype[motor]) != int(engine.mjtTrn.mjTRN_JOINT):
            raise InteractionBenchError(f"{path.name}/{name}: must drive a joint directly")
        joint = int(native.actuator_trnid[motor, 0])
        if joint in seen_joints:
            raise InteractionBenchError(f"{path.name}/{name}: joint driven by multiple actuators")
        if int(native.jnt_type[joint]) != int(engine.mjtJoint.mjJNT_HINGE):
            raise InteractionBenchError(f"{path.name}/{name}: must drive a hinge joint")
        if int(native.actuator_dyntype[motor]) != int(engine.mjtDyn.mjDYN_NONE):
            raise InteractionBenchError(f"{path.name}/{name}: dynamics must be none")
        if int(native.actuator_gaintype[motor]) != int(engine.mjtGain.mjGAIN_FIXED):
            raise InteractionBenchError(f"{path.name}/{name}: gain must be fixed")
        if int(native.actuator_biastype[motor]) != int(engine.mjtBias.mjBIAS_AFFINE):
            raise InteractionBenchError(
                f"{path.name}/{name}: CoDance commands need an affine-bias position servo "
                "(MJCF <position>); a plain torque motor cannot apply the impedance terms"
            )
        if tuple(native.actuator_gear[motor]) != (1, 0, 0, 0, 0, 0):
            raise InteractionBenchError(f"{path.name}/{name}: gear must be [1,0,0,0,0,0]")
        seen_joints.add(joint)
        try:
            limit = effort_limits(native, motor, joint, control_is_effort=False)
        except InteractionBenchError as error:
            raise InteractionBenchError(f"{path.name}/{name}: {error}") from error
        channels.append(
            Joint(
                joints_by_id[joint],
                int(native.jnt_qposadr[joint]),
                int(native.jnt_dofadr[joint]),
                limit,
            )
        )

    return native, Model(
        path,
        directory_hash(path),
        native.nq,
        native.nv,
        tuple(channels),
        bodies,
        tuple(float(v) for v in native.qpos0),
        quaternion_indices(engine, native),
    )


def partner_model(engine: Any, path: Path) -> tuple[Any, Model]:
    """Load the partner XML and build a kinematic descriptor with no joints."""
    try:
        native = engine.MjModel.from_xml_path(str(path))
    except (OSError, ValueError) as error:
        raise InteractionBenchError(f"Cannot load partner model {path}: {error}") from error

    if native.nu != 0:
        raise InteractionBenchError(f"{path.name}: partner must have no actuators")
    if native.nbody < 2:
        raise InteractionBenchError(f"{path.name}: partner must have at least one body")
    if np.any(native.geom_bodyid == 0) or np.any(native.body_mocapid >= 0):
        raise InteractionBenchError(
            f"{path.name}: partner must exclude world geometry and mocap bodies"
        )
    _, bodies = _names(native, path)
    free_root(engine, native)
    return native, Model(
        path,
        directory_hash(path),
        native.nq,
        native.nv,
        (),  # the partner is kinematic and accepts no commands
        bodies,
        tuple(float(v) for v in native.qpos0),
        quaternion_indices(engine, native),
    )


def write_partner_proxy_xml(native: Any, engine: Any) -> Path:
    """Flatten the partner body tree into a mocap-body XML for the combined scene."""
    root = ET.Element("mujoco", model="partner_proxy")
    ET.SubElement(root, "compiler", angle="radian")
    assets_el = ET.SubElement(root, "asset")

    def numbers(values: Any) -> str:
        return " ".join(format(float(v), ".17g") for v in np.asarray(values).ravel())

    mesh_type = int(engine.mjtGeom.mjGEOM_MESH)
    mesh_ids = {
        int(native.geom_dataid[g])
        for g in range(native.ngeom)
        if int(native.geom_type[g]) == mesh_type
    }
    for mid in sorted(mesh_ids):
        va, vc = int(native.mesh_vertadr[mid]), int(native.mesh_vertnum[mid])
        fa, fc = int(native.mesh_faceadr[mid]), int(native.mesh_facenum[mid])
        ET.SubElement(
            assets_el,
            "mesh",
            name=f"mesh_{mid}",
            vertex=numbers(native.mesh_vert[va : va + vc]),
            face=" ".join(str(int(i)) for i in native.mesh_face[fa : fa + fc].ravel()),
        )

    world_el = ET.SubElement(root, "worldbody")
    for body_id in range(1, native.nbody):
        bname = engine.mj_id2name(native, engine.mjtObj.mjOBJ_BODY, body_id)
        if bname is None:
            raise InteractionBenchError("Partner kinematic bodies require names")
        body_el = ET.SubElement(world_el, "body", name=bname, mocap="true")
        if native.body_mass[body_id] > 0:
            ET.SubElement(
                body_el,
                "inertial",
                pos=numbers(native.body_ipos[body_id]),
                quat=numbers(native.body_iquat[body_id]),
                mass=str(float(native.body_mass[body_id])),
                diaginertia=numbers(native.body_inertia[body_id]),
            )
        for geom_id in np.flatnonzero(native.geom_bodyid == body_id):
            kind = int(native.geom_type[geom_id])
            if kind not in _GEOM_TYPES:
                raise InteractionBenchError(f"Unsupported partner geometry type: {kind}")
            gname = engine.mj_id2name(native, engine.mjtObj.mjOBJ_GEOM, int(geom_id))
            attrs: dict[str, str] = {
                "name": gname or f"geom_{geom_id}",
                "type": _GEOM_TYPES[kind],
                "pos": numbers(native.geom_pos[geom_id]),
                "quat": numbers(native.geom_quat[geom_id]),
                "rgba": numbers(native.geom_rgba[geom_id]),
                "mass": "0",
                "contype": str(int(native.geom_contype[geom_id])),
                "conaffinity": str(int(native.geom_conaffinity[geom_id])),
                "condim": str(int(native.geom_condim[geom_id])),
                "priority": str(int(native.geom_priority[geom_id])),
                "friction": numbers(native.geom_friction[geom_id]),
                "solref": numbers(native.geom_solref[geom_id]),
                "solimp": numbers(native.geom_solimp[geom_id]),
                "solmix": str(float(native.geom_solmix[geom_id])),
                "margin": str(float(native.geom_margin[geom_id])),
                "gap": str(float(native.geom_gap[geom_id])),
                "group": str(int(native.geom_group[geom_id])),
            }
            if kind == mesh_type:
                attrs["mesh"] = f"mesh_{int(native.geom_dataid[geom_id])}"
            else:
                attrs["size"] = numbers(native.geom_size[geom_id])
            ET.SubElement(body_el, "geom", attrs)

    with tempfile.NamedTemporaryFile(mode="w", suffix=".xml", delete=False) as f:
        f.write(ET.tostring(root, encoding="unicode"))
        return Path(f.name)
