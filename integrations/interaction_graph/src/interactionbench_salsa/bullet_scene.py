"""Line-based JSON stdio simulation service for the salsa interaction-graph scene.

Runs inside the ``interactiongraph-local:setup`` Docker image (Python 3.7,
PyBullet 3.0.8).  One process == one deterministic episode.

Wire protocol
-------------
* Construction: load the upstream spec YAML, verify its sha256 against the
  pinned release digest, build the HumanoidImitationInteractionGraphTwo env,
  reset at time zero with ref_motion_id=[0,0], then emit a ``ready`` line.
* Each ``{"targets": {actor: {joint: [w,x,y,z], ...}, ...}}`` line advances
  one control interval (1/30 s) through the upstream timed-grasp callbacks,
  raw tracking-env stable-PD step, kinematic reference update, and reward /
  early-termination bookkeeping, then emits a ``state`` line. The state carries
  the contacts observed after the last of the 16 substeps and one ``effects``
  entry per timed grasp constraint, active or not.
* EOF on stdin shuts the process.

Optional physical scene: when started with ``--physical-scene``, the first stdin
line is ``{"physical_scene": <interactionbench.physical_scene.v1 document>}``.
It is validated here again, then realized after the environment is built and
before the reset: the upstream ground (verified by ray tests to be the plane
z = 0 with normal +Z) takes the floor material, and every static object becomes
a fixed (mass 0) Bullet body whose contacts are named ``scene:<id>``. The
``ready`` line then carries a ``physical_scene`` report of what was realized.
Without the flag nothing is read and nothing in the world is changed.

Protocol lines are written to the *original* file descriptor 1 (before it is
redirected) and carry the prefix ``IB ``.  All other output goes to stderr.
"""

import copy
import hashlib
import json
import math
import os
import sys
import traceback
from pathlib import Path

# ---------------------------------------------------------------------------
# Fixed configuration
# ---------------------------------------------------------------------------
UPSTREAM = Path("/upstream")
SPEC_PATH = UPSTREAM / "data/spec/IG/salsa_grasp_scaled_exp01.yaml"
SPEC_SHA256 = "234647523c4b14a9765f00a8b86baa4bc728b516248d195879c5a93e8aa5fa76"

ACTORS = ("player1", "player2")
RESET_INFO = {"ref_motion_id": [0, 0], "start_time": [0.0, 0.0], "add_noise": False}
QUAT_NORM_TOL = 1e-3
OBS_DIM = 1830
GRASP_CONSTRAINTS = 7
FLOOR = "floor"

# Physical scene wire contract (mirrors interactionbench.scenes; no host import here).
SCENE_FLAG = "--physical-scene"
PHYSICAL_SCENE_SCHEMA = "interactionbench.physical_scene.v1"
COORDINATES = "right_handed_z_up_metres"
STATIC_PREFIX = "scene:"
SHAPE_SIZES = {
    "box": ("half_extents",),
    "sphere": ("radius",),
    "capsule": ("radius", "half_length"),
    "cylinder": ("radius", "half_length"),
}
MATERIAL_FIELDS = ("sliding_friction", "torsional_friction", "rolling_friction")
# Vertical rays at these (x, y) points must hit the upstream ground at z = 0.
FLOOR_PROBES = ((6.0, 6.0), (-6.0, 6.0), (6.0, -6.0), (-6.0, -6.0))
UNIT_TOL = 1e-6
POSE_TOL = 1e-6
MATERIAL_TOL = 1e-6

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class SceneError(RuntimeError):
    pass


class RequestError(ValueError):
    pass


def _require(cond, msg):
    if not cond:
        raise SceneError(msg)


# ---------------------------------------------------------------------------
# Protocol I/O
# ---------------------------------------------------------------------------


class Protocol:
    """Owns the wire channel: duplicates fd 1 before redirecting C output."""

    PREFIX = "IB "

    def __init__(self):
        sys.stdout.flush()
        fd = os.dup(1)
        os.dup2(2, 1)  # C-level output now goes to stderr
        sys.stdout = sys.stderr
        self._out = os.fdopen(fd, "w", encoding="utf-8")

    def send(self, payload):
        line = json.dumps(payload, allow_nan=False, separators=(",", ":"))
        self._out.write(self.PREFIX + line + "\n")
        self._out.flush()


# ---------------------------------------------------------------------------
# Spec loading
# ---------------------------------------------------------------------------


def _load_spec(yaml):
    _require(SPEC_PATH.is_file(), f"missing spec file: {SPEC_PATH}")
    raw = SPEC_PATH.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    _require(
        digest == SPEC_SHA256,
        f"spec sha256 {digest} does not match pinned {SPEC_SHA256}",
    )
    return yaml.safe_load(raw)


# ---------------------------------------------------------------------------
# Request parsing
# ---------------------------------------------------------------------------


def _reject_nan(name):
    raise RequestError(f"non-finite JSON constant: {name}")


def parse_request(line, joint_names):
    """Return {actor: [[x,y,z,w], ...]} or raise RequestError."""
    try:
        msg = json.loads(line, parse_constant=_reject_nan)
    except RequestError:
        raise
    except ValueError as exc:
        raise RequestError(f"invalid JSON: {exc}") from exc

    if not isinstance(msg, dict) or set(msg) != {"targets"}:
        raise RequestError('expected {"targets": {...}}')
    targets = msg["targets"]
    if not isinstance(targets, dict) or set(targets) != set(ACTORS):
        raise RequestError(f"targets must have exactly: {list(ACTORS)}")

    result = {}
    for actor in ACTORS:
        batch = targets[actor]
        if not isinstance(batch, dict):
            raise RequestError(f"{actor}: targets must be a joint -> quaternion object")
        expected = joint_names[actor]
        missing = [n for n in expected if n not in batch]
        extra = sorted(n for n in batch if n not in expected)
        if missing or extra:
            raise RequestError(f"{actor}: missing={missing} unknown={extra}")
        quats = []
        for name in expected:
            q = batch[name]
            if (
                not isinstance(q, list)
                or len(q) != 4
                or any(isinstance(c, bool) or not isinstance(c, (int, float)) for c in q)
            ):
                raise RequestError(f"{actor}.{name}: need 4 numbers [w,x,y,z]")
            q = [float(c) for c in q]
            if not all(math.isfinite(c) for c in q):
                raise RequestError(f"{actor}.{name}: non-finite quaternion")
            norm = math.sqrt(sum(c * c for c in q))
            if abs(norm - 1.0) > QUAT_NORM_TOL:
                raise RequestError(f"{actor}.{name}: not a unit quaternion (norm={norm:.6f})")
            w, x, y, z = (c / norm for c in q)
            quats.append([x, y, z, w])  # upstream fairmotion order: XYZW
        result[actor] = quats
    return result


def _keys(value, label, required, optional=()):
    if not isinstance(value, dict):
        raise RequestError("{} must be an object".format(label))
    missing = sorted(set(required) - set(value))
    unknown = sorted(set(value) - set(required) - set(optional))
    if missing or unknown:
        raise RequestError("{}: missing {}, unknown {}".format(label, missing, unknown))
    return value


def _finite(value, label, low=None, positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise RequestError("{} must be a finite number".format(label))
    value = float(value)
    if positive and value <= 0.0:
        raise RequestError("{} must be positive".format(label))
    if low is not None and value < low:
        raise RequestError("{} must be at least {}".format(label, low))
    return value


def _finite_list(value, width, label, positive=False):
    if not isinstance(value, list) or len(value) != width:
        raise RequestError("{} must have {} numbers".format(label, width))
    return [_finite(item, label, positive=positive) for item in value]


def parse_physical_scene(line):
    """Validate the host's physical scene line and return Bullet-ready data.

    The host already validated the document with the interactionbench rules; this
    second check keeps the worker from realizing anything it does not understand.
    Orientations are converted from WXYZ to Bullet's XYZW.
    """
    try:
        message = json.loads(line, parse_constant=_reject_nan)
    except RequestError:
        raise
    except ValueError as exc:
        raise RequestError("invalid physical scene JSON: {}".format(exc)) from exc
    message = _keys(message, "physical scene message", ("physical_scene",))
    document = _keys(
        message["physical_scene"],
        "physical scene",
        ("schema", "coordinates", "materials", "floor", "objects"),
    )
    if document["schema"] != PHYSICAL_SCENE_SCHEMA:
        raise RequestError("physical scene schema must be " + PHYSICAL_SCENE_SCHEMA)
    if document["coordinates"] != COORDINATES:
        raise RequestError("physical scene coordinates must be " + COORDINATES)
    if not isinstance(document["materials"], dict) or not document["materials"]:
        raise RequestError("physical scene needs at least one material")
    materials = {}
    for name, spec in document["materials"].items():
        spec = _keys(spec, "material " + str(name), MATERIAL_FIELDS)
        materials[name] = {
            key: _finite(spec[key], "material {} {}".format(name, key), low=0.0)
            for key in MATERIAL_FIELDS
        }
    floor = _keys(document["floor"], "floor", ("material", "collision"))
    if floor["collision"] is not True or floor["material"] not in materials:
        raise RequestError("floor must be a collision surface with a known material")
    if not isinstance(document["objects"], list):
        raise RequestError("objects must be a list")
    objects = []
    seen = set()
    for index, item in enumerate(document["objects"]):
        label = "objects[{}]".format(index)
        item = _keys(
            item, label, ("id", "shape", "material", "position", "orientation", "collision")
        )
        identifier = item["id"]
        if not isinstance(identifier, str) or not identifier or identifier in seen:
            raise RequestError("{} needs a unique nonempty id".format(label))
        seen.add(identifier)
        if item["collision"] is not True:
            raise RequestError("{} must be a collision proxy".format(label))
        if item["material"] not in materials:
            raise RequestError("{} uses an unknown material".format(label))
        shape = item["shape"]
        kind = shape.get("kind") if isinstance(shape, dict) else None
        if kind not in SHAPE_SIZES:
            raise RequestError("{} shape kind must be one of {}".format(label, sorted(SHAPE_SIZES)))
        shape = _keys(shape, label + ".shape", ("kind",) + SHAPE_SIZES[kind])
        size = {}
        for key in SHAPE_SIZES[kind]:
            if key == "half_extents":
                size[key] = _finite_list(shape[key], 3, label + " half_extents", positive=True)
            else:
                size[key] = _finite(shape[key], "{} {}".format(label, key), positive=True)
        w, x, y, z = _finite_list(item["orientation"], 4, label + " orientation")
        if abs(math.sqrt(w * w + x * x + y * y + z * z) - 1.0) > UNIT_TOL:
            raise RequestError("{} orientation must be a unit WXYZ quaternion".format(label))
        objects.append(
            {
                "name": STATIC_PREFIX + identifier,
                "kind": kind,
                "size": size,
                "material": item["material"],
                "position": _finite_list(item["position"], 3, label + " position"),
                "orientation_xyzw": [x, y, z, w],
            }
        )
    return {"materials": materials, "floor_material": floor["material"], "objects": objects}


def _close(first, second, tolerance):
    return all(abs(float(a) - float(b)) <= tolerance for a, b in zip(first, second))  # noqa: B905


def _same_rotation(first_xyzw, second_xyzw):
    """Unit quaternions q and -q are the same rotation."""
    dot = sum(float(a) * float(b) for a, b in zip(first_xyzw, second_xyzw))  # noqa: B905
    return abs(abs(dot) - 1.0) <= POSE_TOL


def _material_close(actual, requested):
    return all(
        abs(actual[key] - requested[key]) <= MATERIAL_TOL * max(1.0, abs(requested[key]))
        for key in MATERIAL_FIELDS
    )


# ---------------------------------------------------------------------------
# Quaternion / pose helpers
# ---------------------------------------------------------------------------


def _as_floats(seq):
    return [float(v) for v in seq]


def _xyzw_to_wxyz(xyzw):
    return [float(xyzw[3]), float(xyzw[0]), float(xyzw[1]), float(xyzw[2])]


def _body_pose(pos, xyzw):
    """[x, y, z, qw, qx, qy, qz]: the interactionbench pose layout (xyz_qw_qx_qy_qz)."""
    return _as_floats(pos) + _xyzw_to_wxyz(xyzw)


# ---------------------------------------------------------------------------
# GraspLedger – tracks timed-constraint transitions per tick
# ---------------------------------------------------------------------------


class GraspLedger:
    """Records which of the seven timed grasp constraints are active each tick.

    Transitions (None -> constraint, constraint -> None) are written to stderr
    for diagnostics without touching the protocol stream.
    """

    def __init__(self, n_constraints):
        self._n = n_constraints
        self._prev = [None] * n_constraints
        self._active_ticks = 0

    def update(self, constraints, tick):
        active = sum(1 for c in constraints if c is not None)
        if active > 0:
            self._active_ticks += 1
        for i, (prev, cur) in enumerate(zip(self._prev, constraints)):  # noqa: B905
            if prev is None and cur is not None:
                print(f"tick {tick}: grasp constraint {i} activated", file=sys.stderr)
            elif prev is not None and cur is None:
                print(f"tick {tick}: grasp constraint {i} released", file=sys.stderr)
        self._prev = list(constraints)

    @property
    def active_ticks(self):
        return self._active_ticks


# ---------------------------------------------------------------------------
# Scene
# ---------------------------------------------------------------------------


class SalsaScene:
    def __init__(self, physical=None):
        """Build the upstream scene; `physical` is `parse_physical_scene` output or None."""
        import numpy as np
        import yaml

        sys.path.insert(0, str(UPSTREAM))
        import sim_agent
        from envs import rllib_env_imitation_interaction_graph_two as salsa_mod
        from fairmotion.ops import conversions

        self._np = np
        self._conv = conversions

        spec = _load_spec(yaml)
        cfg = spec["config"]
        self._horizon = cfg["horizon"]
        env_config = copy.deepcopy(cfg["env_config"])
        env_config.update(project_dir=str(UPSTREAM), horizon=self._horizon)

        np.random.seed(0)
        self._env = salsa_mod.env_cls(env_config)
        self._base = self._env.base_env
        self._tracking = self._base._base_env
        self._pb = self._base._pb_client
        self._ground = self._tracking._ground
        self._static_names = {}  # Bullet body_id -> "scene:<id>"; empty without a scene
        self._static_bodies = []
        self._static_report = None

        self._verify_structure(env_config, sim_agent)
        self._build_index()
        if physical is not None:
            self._static_report = self._build_static_scene(physical)
        self._grasp_ledger = GraspLedger(GRASP_CONSTRAINTS)
        self._do_reset()
        if physical is not None:
            self._check_static_scene(physical, "after the upstream reset")

    # -- structural verification --------------------------------------------

    def _verify_structure(self, env_config, sim_agent):
        base = self._base
        tracking = self._tracking
        pb = self._pb

        _require(
            base._num_agent == 2 and len(base._sim_agent) == 2 and len(base._kin_agent) == 2,
            "expected exactly two simulated actors",
        )
        _require(
            tracking._fps_sim == 480 and tracking._fps_con == 30 and tracking._num_substep == 16,
            "expected 480 Hz simulation / 30 Hz control / 16 substeps",
        )
        _require(abs(base._dt_con - 1.0 / 30.0) < 1e-12, "expected 1/30 s control step")
        _require(self._ground is not None, "expected a ground body")
        _require(
            len(base._target_constraints) == GRASP_CONSTRAINTS
            and len(base._constraints) == GRASP_CONSTRAINTS,
            f"expected {GRASP_CONSTRAINTS} timed grasp constraints",
        )
        _require(
            list(base._early_term_choices) == ["ref_motion_end", "low_reward"],
            f"unexpected early-termination choices: {base._early_term_choices}",
        )
        char = env_config["character"]
        for idx, actor in enumerate(ACTORS):
            agent = base._sim_agent[idx]
            _require(
                agent._actuation == sim_agent.SimAgent.Actuation.SPD,
                f"{actor}: expected stable-PD actuation",
            )
            _require(
                bool(agent._self_collision),
                f"{actor}: expected self collision",
            )
            _require(
                float(agent._ref_scale) == float(char["ref_motion_scale"][idx]),
                f"{actor}: reference scale differs from spec",
            )
            _require(
                agent._reshape_config == char["reshape"][idx],
                f"{actor}: link reshape differs from spec",
            )
            _require(
                agent._act_all_spherical_joints,
                f"{actor}: not all actuated joints are spherical",
            )
            for j in agent._act_joint_indices:
                _require(
                    agent.get_joint_type(j) == pb.JOINT_SPHERICAL,
                    f"{actor}: actuated joint {j} is not spherical",
                )
                _require(
                    agent._char_info.bvh_map[j] is not None,
                    f"{actor}: actuated joint {j} has no BVH reference mapping",
                )
            _require(
                3 * len(agent._act_joint_indices) == agent.get_num_dofs(),
                f"{actor}: DoF count != 3 * actuated joints",
            )
            _require(
                len(base._ref_motion_all[idx]) == 1,
                f"{actor}: expected exactly one reference motion",
            )

    # -- index (joint/link/body lookups) ------------------------------------

    def _build_index(self):
        """Build joint names, link names, and body->actor reverse map."""
        self._joint_names = {}  # actor -> [joint_name, ...]
        self._link_names = {}  # actor -> {joint_idx: link_name, -1: root_name}
        self._body_to_actor = {}  # Bullet body_id -> actor name
        self._model_spec = {}  # actor -> {"joints": [...], "bodies": [...]}

        base = self._base
        for idx, actor in enumerate(ACTORS):
            agent = base._sim_agent[idx]
            client, body_id = agent._pb_client, agent._body_id
            n_joints = client.getNumJoints(body_id)
            infos = {j: client.getJointInfo(body_id, j) for j in range(n_joints)}

            links = {j: row[12].decode("utf-8") for j, row in infos.items()}
            links[-1] = client.getBodyInfo(body_id)[0].decode("utf-8")
            _require(
                len(set(links.values())) == len(links) and all(links.values()),
                f"{actor}: Bullet link names are empty or not unique",
            )

            joints = [infos[j][1].decode("utf-8") for j in agent._act_joint_indices]
            _require(
                len(set(joints)) == len(joints) and all(joints),
                f"{actor}: Bullet joint names are empty or not unique",
            )

            self._joint_names[actor] = joints
            self._link_names[actor] = links
            self._body_to_actor[body_id] = actor
            self._model_spec[actor] = {
                "joints": joints,
                "bodies": [links[k] for k in sorted(links)],
            }

    # -- optional physical scene --------------------------------------------

    def _material_of(self, body_id):
        info = self._pb.getDynamicsInfo(body_id, -1)
        return {
            "sliding_friction": float(info[1]),
            "rolling_friction": float(info[6]),
            "torsional_friction": float(info[7]),
        }

    def _set_material(self, body_id, material, label):
        self._pb.changeDynamics(
            body_id,
            -1,
            lateralFriction=material["sliding_friction"],
            spinningFriction=material["torsional_friction"],
            rollingFriction=material["rolling_friction"],
        )
        applied = self._material_of(body_id)
        _require(
            _material_close(applied, material),
            "{}: Bullet reports material {} after setting {}".format(label, applied, material),
        )
        return applied

    def _check_floor_plane(self):
        """The scene contract's floor is z = 0 with normal +Z; prove the upstream ground is."""
        pb = self._pb
        starts = [[x, y, 1.0] for x, y in FLOOR_PROBES]
        ends = [[x, y, -1.0] for x, y in FLOOR_PROBES]
        for start, hit in zip(starts, pb.rayTestBatch(starts, ends)):  # noqa: B905
            body, position, normal = hit[0], hit[3], hit[4]
            _require(
                body == self._ground
                and abs(float(position[2])) <= POSE_TOL
                and _close(normal, (0.0, 0.0, 1.0), POSE_TOL),
                "cannot realize a physical scene: a vertical ray at {} hit body {} at {} with "
                "normal {}, not the upstream ground plane z = 0 with normal +Z".format(
                    start[:2], body, list(position), list(normal)
                ),
            )
        gravity = None
        getter = getattr(pb, "getPhysicsEngineParameters", None)
        if getter is not None:
            parameters = getter()
            keys = ("gravityAccelerationX", "gravityAccelerationY", "gravityAccelerationZ")
            if all(key in parameters for key in keys):
                gravity = [float(parameters[key]) for key in keys]
                _require(
                    abs(gravity[0]) <= POSE_TOL and abs(gravity[1]) <= POSE_TOL and gravity[2] < 0,
                    "cannot realize a Z-up physical scene: gravity is {}".format(gravity),
                )
        return {"plane_probes": [list(point) for point in FLOOR_PROBES], "gravity": gravity}

    def _collision_shape(self, item):
        pb = self._pb
        size = item["size"]
        if item["kind"] == "box":
            shape = pb.createCollisionShape(pb.GEOM_BOX, halfExtents=size["half_extents"])
        elif item["kind"] == "sphere":
            shape = pb.createCollisionShape(pb.GEOM_SPHERE, radius=size["radius"])
        else:
            # Bullet capsules and cylinders lie along local +Z; `height` is the full length
            # of the cylindrical part, i.e. twice the contract's half_length.
            geometry = pb.GEOM_CAPSULE if item["kind"] == "capsule" else pb.GEOM_CYLINDER
            shape = pb.createCollisionShape(
                geometry, radius=size["radius"], height=2.0 * size["half_length"]
            )
        _require(shape >= 0, "{}: Bullet could not create the collision shape".format(item["name"]))
        return shape

    def _actor_friction(self):
        """Each actor's own link friction range; Bullet combines it with the scene's."""
        report = {}
        for index, actor in enumerate(ACTORS):
            agent = self._base._sim_agent[index]
            client, body_id = agent._pb_client, agent._body_id
            values = [
                float(client.getDynamicsInfo(body_id, link)[1])
                for link in range(-1, client.getNumJoints(body_id))
            ]
            report[actor] = {"min": min(values), "max": max(values)}
        return report

    def _build_static_scene(self, physical):
        """Apply the floor material to the upstream ground and add static collision bodies."""
        pb = self._pb
        floor = self._check_floor_plane()
        upstream_material = self._material_of(self._ground)
        floor_material = physical["materials"][physical["floor_material"]]
        applied = self._set_material(self._ground, floor_material, FLOOR)
        for item in physical["objects"]:
            body_id = pb.createMultiBody(
                baseMass=0,
                baseCollisionShapeIndex=self._collision_shape(item),
                baseVisualShapeIndex=-1,
                basePosition=item["position"],
                baseOrientation=item["orientation_xyzw"],
            )
            _require(body_id >= 0, "{}: Bullet could not create the body".format(item["name"]))
            _require(
                body_id != self._ground and body_id not in self._body_to_actor,
                "{}: Bullet reused body id {}".format(item["name"], body_id),
            )
            self._set_material(body_id, physical["materials"][item["material"]], item["name"])
            self._static_names[body_id] = item["name"]
            self._static_bodies.append((body_id, item))
        statics = []
        for body_id, item in self._static_bodies:
            lower, upper = pb.getAABB(body_id)
            statics.append(
                {
                    "name": item["name"],
                    "bullet_body": int(body_id),
                    "kind": item["kind"],
                    "material": self._material_of(body_id),
                    "aabb": [_as_floats(lower), _as_floats(upper)],
                }
            )
        self._check_static_scene(physical, "after construction")
        return {
            "floor_contact_body": FLOOR,
            "ground": dict(
                floor,
                bullet_body=int(self._ground),
                upstream_material=upstream_material,
                material=applied,
            ),
            "static_bodies": statics,
            "actor_link_sliding_friction": self._actor_friction(),
        }

    def _check_static_scene(self, physical, when):
        """Every static body keeps its pose and material; the ground keeps the floor's."""
        pb = self._pb
        floor_material = physical["materials"][physical["floor_material"]]
        _require(
            _material_close(self._material_of(self._ground), floor_material),
            "the ground material changed {}".format(when),
        )
        for body_id, item in self._static_bodies:
            position, orientation = pb.getBasePositionAndOrientation(body_id)
            _require(
                _close(position, item["position"], POSE_TOL)
                and _same_rotation(orientation, item["orientation_xyzw"]),
                "{} is not at its requested pose {}".format(item["name"], when),
            )
            _require(
                _material_close(self._material_of(body_id), physical["materials"][item["material"]]),
                "{} lost its material {}".format(item["name"], when),
            )

    # -- reset --------------------------------------------------------------

    def _do_reset(self):
        base = self._base
        self._env.reset(copy.deepcopy(RESET_INFO))
        # callback_step_after reads episode_start_time / episode_expected_duration,
        # which the env only sets when it samples a start time internally.
        base.episode_start_time = 0.0
        base.episode_expected_duration = min(
            base._ref_motion[0].length(),
            self._horizon / float(base._fps_con),
        )
        _require(
            list(base._ref_motion_idx) == RESET_INFO["ref_motion_id"],
            f"reset chose wrong ref_motion_id: {list(base._ref_motion_idx)}",
        )
        _require(
            self._np.allclose(base._start_time, 0.0) and base.get_elapsed_time() == 0.0,
            "reset did not start at time zero",
        )
        _require(
            all(c is None for c in base._constraints),
            "grasp constraints active immediately after reset",
        )
        _require(not base._end_of_episode, "episode marked ended at reset")
        self._tick = 0
        self._termination = None

    # -- reference-pose helpers ---------------------------------------------

    def _live_reference_quats(self, actor_idx):
        """Compute reference-motion quaternions from the current motion clock."""
        base = self._base
        conv = self._conv
        agent = base._sim_agent[actor_idx]
        ref_pose = base.get_current_pose_from_motion(actor_idx)
        quats = []
        for j in agent._act_joint_indices:
            Q, _ = conv.T2Qp(ref_pose.get_transform(agent._char_info.bvh_map[j], local=True))
            quats.append(_xyzw_to_wxyz(Q))
        return quats

    def _make_pose_target(self, actor_idx, quats_xyzw):
        """Build a kinematic pose: current reference root + supplied joint rotations."""
        conv = self._conv
        base = self._base
        agent = base._sim_agent[actor_idx]
        pose = copy.deepcopy(base.get_current_pose_from_motion(actor_idx))
        for j, q in zip(agent._act_joint_indices, quats_xyzw):  # noqa: B905
            bvh_joint = agent._char_info.bvh_map[j]
            _, p = conv.T2Rp(pose.get_transform(bvh_joint, local=True))
            R = conv.Q2R(self._np.array(q))
            pose.set_transform(bvh_joint, conv.Rp2T(R, p), do_ortho_norm=False, local=True)
        return pose

    # -- advance ------------------------------------------------------------

    def advance(self, targets):
        """Step one control interval; mirror env_humanoid_base.Env.step without RL."""
        base = self._base
        n = base._num_agent
        actions = None  # upstream hooks receive it but do not use the value here
        infos = [{} for _ in range(n)]

        base.callback_step_prev(actions, infos)  # activate/deactivate grasp constraints

        poses = [self._make_pose_target(i, targets[ACTORS[i]]) for i in range(n)]
        for i in range(n):
            base._target_pose[i] = poses[i]
        # 16 substeps of stable PD + stepSimulation each
        self._tracking.step([{"pose": p} for p in poses])

        base.callback_step_after(actions, infos)  # advance kinematic refs, update IG

        # Reward bookkeeping and early-termination detection.
        rew_next = [base.reward_data(i) for i in range(n)]
        if not base._end_of_episode_intermediate:
            reason = base.inspect_end_of_episode()
            if len(reason) > 0:
                base._end_of_episode_intermediate = True
                base._end_of_episode_reason_intermediate = reason
        if base._end_of_episode_intermediate:
            base._time_elapsed_after_end_of_episode += base._dt_con
            if base._time_elapsed_after_end_of_episode >= base._eoe_margin:
                base._end_of_episode = True
                base._end_of_episode_reason = base._end_of_episode_reason_intermediate
        for i in range(n):
            reward, _ = base.reward(i, base._rew_data_prev, rew_next, actions)
            base._rew_queue[i].append(reward)
        base._rew_data_prev = rew_next
        base.callback_step_end(actions, infos)

        self._tick += 1
        self._grasp_ledger.update(base._constraints, self._tick)

        if base._end_of_episode:
            reasons = [str(r) for r in base._end_of_episode_reason]
            self._termination = {
                "success": bool(reasons) and all("end_of_motion" in r for r in reasons),
                "reason": "; ".join(reasons),
            }

    # -- state reading ------------------------------------------------------

    def _resolve_contact_name(self, body_id, link_idx):
        actor = self._body_to_actor.get(body_id)
        if actor is not None:
            return f"{actor}/{self._link_names[actor][link_idx]}"
        static = self._static_names.get(body_id)
        if static is not None:
            return static
        _require(
            body_id == self._ground,
            f"contact involves unknown Bullet body {body_id}",
        )
        return FLOOR

    def _get_effects(self):
        """One row per timed grasp constraint: a fixed constraint between two links."""
        base = self._base
        rows = []
        for index, target in enumerate(base._target_constraints):
            constraint_id = base._constraints[index]
            parent_actor = ACTORS[target["parent_agent"]]
            child_actor = ACTORS[target["child_agent"]]
            parent_agent = base._sim_agent[target["parent_agent"]]
            child_agent = base._sim_agent[target["child_agent"]]
            parent_link = parent_agent._char_info.joint_idx[target["parent_link"]]
            child_link = child_agent._char_info.joint_idx[target["child_link"]]
            detail = {
                "child_actor": child_actor,
                "child_body": self._link_names[child_actor][child_link],
                "start_time_s": float(target["start_time"]),
                "duration_s": float(target["duration"]),
                "bullet_constraint_id": constraint_id,
                "constraint_type": "JOINT_FIXED",
                "activation": "upstream callback_step_prev distance test",
            }
            if constraint_id is not None:
                try:
                    detail["applied_constraint_force_raw"] = _as_floats(
                        self._pb.getConstraintState(constraint_id)
                    )
                except Exception as exc:  # pragma: no cover - engine specific
                    detail["applied_constraint_force_error"] = f"{type(exc).__name__}: {exc}"
            rows.append(
                {
                    "effect_id": f"grasp-{index}",
                    "kind": "fixed_constraint",
                    "actor": parent_actor,
                    "body": self._link_names[parent_actor][parent_link],
                    "active": constraint_id is not None,
                    "force": None,
                    "torque": None,
                    "point": None,
                    "detail": detail,
                }
            )
        return rows

    def _get_contacts(self):
        rows = []
        for c in self._pb.getContactPoints():
            body_a, body_b = c[1], c[2]
            link_a, link_b = c[3], c[4]
            normal_ba = c[7]  # on B, points B -> A
            fn = c[9]
            f1, dir1 = c[10], c[11]
            f2, dir2 = c[12], c[13]
            # Net force on B (applied to A is the negative of this).
            force_b = [-(fn * normal_ba[k] + f1 * dir1[k] + f2 * dir2[k]) for k in range(3)]
            rows.append(
                {
                    "body_a": self._resolve_contact_name(body_a, link_a),
                    "body_b": self._resolve_contact_name(body_b, link_b),
                    "point": _as_floats(c[6]),
                    "normal": [-float(x) for x in normal_ba],  # convention: A -> B
                    "force_on_b": _as_floats(force_b),
                }
            )
        return rows

    def _actor_state(self, idx, actor):
        base = self._base
        agent = base._sim_agent[idx]
        client = agent._pb_client
        body_id = agent._body_id
        links = self._link_names[actor]

        # Generalised position (qpos): floating root then per-joint quaternion.
        root_p, root_q = client.getBasePositionAndOrientation(body_id)
        root_v, root_w = client.getBaseVelocity(body_id)
        qpos = _as_floats(root_p) + _xyzw_to_wxyz(root_q)
        qvel = _as_floats(root_v) + _as_floats(root_w)
        for j in agent._act_joint_indices:
            jq, jw = client.getJointStateMultiDof(body_id, j)[:2]
            _require(
                len(jq) == 4 and len(jw) == 3,
                f"{actor}: unexpected joint-state dimensions at joint {j}",
            )
            qpos += _xyzw_to_wxyz(jq)
            qvel += _as_floats(jw)

        # Body world poses in the interactionbench layout [x, y, z, qw, qx, qy, qz].
        offset, rotation = client.getDynamicsInfo(body_id, -1)[3:5]
        inv_p, inv_q = client.invertTransform(offset, rotation)
        urdf_p, urdf_q = client.multiplyTransforms(root_p, root_q, inv_p, inv_q)
        poses = {links[-1]: _body_pose(urdf_p, urdf_q)}
        link_indices = sorted(k for k in links if k >= 0)
        for li, state in zip(  # noqa: B905
            link_indices,
            client.getLinkStates(body_id, link_indices, computeForwardKinematics=True),
        ):
            poses[links[li]] = _body_pose(state[4], state[5])

        # Observation vector from the upstream state function.
        obs = _as_floats(self._np.asarray(base.state(idx)).ravel())
        _require(
            len(obs) == OBS_DIM,
            f"{actor}: observation length {len(obs)} != {OBS_DIM}",
        )

        # Reference motion quaternions (w,x,y,z) live from current motion clock.
        ref_quats = self._live_reference_quats(idx)

        return {
            "qpos": qpos,
            "qvel": qvel,
            "poses": poses,
            "sensors": {
                "policy_observation": obs,
                "reference_orientation": [v for q in ref_quats for v in q],
            },
        }

    def read_state(self):
        actors = {actor: self._actor_state(idx, actor) for idx, actor in enumerate(ACTORS)}
        state = {
            "tick": self._tick,
            "actors": actors,
            "contacts": self._get_contacts(),
            "effects": self._get_effects(),
        }
        if self._termination is not None:
            state["termination"] = dict(self._termination)
        return state

    # -- ready message ------------------------------------------------------

    def ready_message(self):
        reset_state = self.read_state()
        import pkg_resources

        pybullet_version = pkg_resources.get_distribution("pybullet").version
        models = {}
        for actor in ACTORS:
            models[actor] = dict(
                self._model_spec[actor],
                qpos=list(reset_state["actors"][actor]["qpos"]),
            )
        message = {
            "type": "ready",
            "engine_version": pybullet_version,
            "models": models,
            "state": reset_state,
        }
        if self._static_report is not None:
            message["physical_scene"] = self._static_report
        return message

    def visuals(self):
        """Extract the released characters' link geometry after scaling by the scene."""
        output = {}
        for index, actor in enumerate(ACTORS):
            agent = self._base._sim_agent[index]
            client = agent._pb_client
            body_id = agent._body_id
            shapes = {}
            for link, name in self._link_names[actor].items():
                origin, orientation = client.getDynamicsInfo(body_id, link)[3:5]
                parts = []
                for part in client.getCollisionShapeData(body_id, link):
                    kind, size, _, position, rotation = part[2:7]
                    types = {
                        client.GEOM_BOX: ("box", 3),
                        client.GEOM_SPHERE: ("sphere", 1),
                        client.GEOM_CAPSULE: ("capsule", 2),
                        client.GEOM_CYLINDER: ("cylinder", 2),
                    }
                    _require(kind in types, f"{actor}/{name}: unsupported visual geometry {kind}")
                    shape, dimensions = types[kind]
                    position, rotation = client.multiplyTransforms(
                        origin, orientation, position, rotation
                    )
                    parts.append(
                        {
                            "kind": shape,
                            "size": _as_floats(size[:dimensions]),
                            "pose": _body_pose(position, rotation),
                        }
                    )
                if parts:
                    shapes[name] = parts
            output[actor] = shapes
        return output


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--visuals":
        Path(sys.argv[2]).write_text(json.dumps(SalsaScene().visuals(), allow_nan=False))
        return 0
    proto = Protocol()
    try:
        physical = None
        if sys.argv[1:] == [SCENE_FLAG]:
            physical = parse_physical_scene(sys.stdin.readline())
        elif len(sys.argv) != 1:
            raise RequestError("unexpected arguments: {}".format(sys.argv[1:]))
        scene = SalsaScene(physical)
        proto.send(scene.ready_message())
    except Exception as exc:
        traceback.print_exc(file=sys.stderr)
        proto.send(
            {
                "type": "error",
                "fatal": True,
                "message": f"{type(exc).__name__}: {exc}",
            }
        )
        return 1

    while True:
        line = sys.stdin.readline()
        if not line:
            return 0  # EOF -> clean shutdown
        line = line.strip()
        if not line:
            continue
        try:
            if scene._termination is not None:
                raise RequestError(f"episode terminated at tick {scene._tick}; no further steps")
            targets = parse_request(line, scene._joint_names)
        except RequestError as exc:
            proto.send({"type": "error", "fatal": False, "message": str(exc)})
            continue
        try:
            scene.advance(targets)
            proto.send({"type": "state", "state": scene.read_state()})
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            proto.send(
                {
                    "type": "error",
                    "fatal": True,
                    "message": f"{type(exc).__name__}: {exc}",
                }
            )
            return 1


if __name__ == "__main__":
    sys.exit(main())
