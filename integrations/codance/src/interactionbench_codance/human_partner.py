"""Give the CoDance partner a human body while keeping its recorded skeleton and motion.

The released waltz stores the human partner's dance only on a G1 skeleton (CoDance's
`g1_human`). There is no SMPL or other human-skeleton version of this clip in the pinned
release, so this module does not retarget anything. It keeps the partner's joints, joint
layout, configurations, and replay, and swaps its G1 link meshes for human-proportioned
shapes:

* Pelvis, hips, thighs, shins, and feet become capsules and spheres on the same
  colliding bodies as the source partner. Each primitive carries the compiled contact
  parameters of the source geometry on the same body: contact filter masks, condim,
  friction, priority, solref, solimp, solmix, margin and gap. A body whose colliding
  source geometry disagrees on any of these cannot be represented by one primitive and
  is rejected, as is a source model that collides on any other body.
* Torso, neck, head, arms, and hands become human shapes that never collide, matching
  the original partner, whose upper body is visual only. The hand-holding in this
  waltz is modelled by the released wrist springs on the robot, not by contact.

The policy observes the partner's pelvis and knee positions. Both stay exactly where they
were, so the robot runs the same setup against a human-shaped partner. `avatar_rig`
describes how a viewer can render that partner with a skinned human avatar.
"""

from __future__ import annotations

import argparse
import hashlib
import secrets
import shutil
import warnings
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from interactionbench.api import InteractionBenchError
from interactionbench.files import (
    asset_path,
    directory_hash,
    fields,
    file_hash,
    parse_json,
    publish_directory,
    read_json,
    write_json,
)
from interactionbench.plugins import code_identity
from interactionbench.reference import PROVENANCE_SCHEMA
from interactionbench.scenes import ResolvedScene, persist_scene, resolve_scene
from interactionbench.setup import scene_selection

RIG_SCHEMA = "interactionbench.avatar-rig.v1"
BIPED = "Bip01"

_SKIN = (0.86, 0.68, 0.56, 1.0)
# Compiled geom fields that decide whether and how a geom makes contact.
CONTACT_FIELDS = (
    "contype",
    "conaffinity",
    "condim",
    "priority",
    "friction",
    "solref",
    "solimp",
    "solmix",
    "margin",
    "gap",
)
# Where the human model goes in the derived setup; the first one outside every copied
# model bundle is used.
_HUMAN_DIRECTORIES = ("assets/partner-human", "partner-human")


def _shapes() -> list[dict[str, Any]]:
    """Human shapes in world rest coordinates of the G1 partner skeleton (metres).

    Each entry names the body it rides on. Contact roles come from that source body.
    Capsules use
    `fromto`; spheres use `center`.
    """
    shapes: list[dict[str, Any]] = [
        # Colliding lower body.
        {"body": "pelvis", "fromto": (0.0, 0.075, 0.74, 0.0, -0.075, 0.74), "radius": 0.1,
         },
    ]  # fmt: skip
    for side, sign in (("left", 1.0), ("right", -1.0)):
        y = 0.118 * sign
        shapes += [
            {"body": f"{side}_hip_roll_link", "center": (0.0, 0.105 * sign, 0.69),
             "radius": 0.075},
            {"body": f"{side}_hip_yaw_link", "fromto": (0.0, 0.105 * sign, 0.66, 0.0, y, 0.38),
             "radius": 0.068},
            {"body": f"{side}_knee_link", "fromto": (0.0, y, 0.34, 0.0, y, 0.085),
             "radius": 0.05},
            {"body": f"{side}_ankle_roll_link", "fromto": (-0.045, y, 0.03, 0.15, y, 0.03),
             "radius": 0.03},
            # Visual upper limbs.
            {"body": f"{side}_shoulder_yaw_link",
             "fromto": (0.0, 0.15 * sign, 1.06, 0.016, 0.148 * sign, 0.9), "radius": 0.042},
            {"body": f"{side}_elbow_link",
             "fromto": (0.016, 0.148 * sign, 0.898, 0.116, 0.149 * sign, 0.888), "radius": 0.036},
            {"body": f"{side}_wrist_roll_link",
             "fromto": (0.116, 0.149 * sign, 0.888, 0.2, 0.149 * sign, 0.888), "radius": 0.031},
            {"body": f"{side}_wrist_yaw_link",
             "fromto": (0.205, 0.149 * sign, 0.888, 0.27, 0.149 * sign, 0.888), "radius": 0.03},
        ]  # fmt: skip
    shapes += [
        # Visual trunk and head.
        {"body": "torso_link", "fromto": (-0.01, 0.0, 0.86, -0.01, 0.0, 0.98), "radius": 0.115},
        {"body": "torso_link", "fromto": (-0.01, 0.075, 1.03, -0.01, -0.075, 1.03),
         "radius": 0.1},
        {"body": "torso_link", "fromto": (-0.01, 0.0, 1.1, -0.005, 0.0, 1.16), "radius": 0.045},
        {"body": "torso_link", "center": (0.005, 0.0, 1.24), "radius": 0.095},
    ]  # fmt: skip
    return shapes


def _rest_frames(engine: Any, model: Any) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    data = engine.MjData(model)
    engine.mj_kinematics(model, data)
    frames = {}
    for body in range(1, model.nbody):
        rotation = np.zeros(9)
        engine.mju_quat2Mat(rotation, data.xquat[body])
        frames[model.body(body).name] = (data.xpos[body].copy(), rotation.reshape(3, 3))
    return frames


def kinematic_signature(engine: Any, model: Any) -> dict[str, Any]:
    """Joints and body tree of a compiled model, without geometry or inertia."""
    return {
        "nq": int(model.nq),
        "nv": int(model.nv),
        "joints": [
            (
                model.joint(j).name,
                int(model.jnt_type[j]),
                int(model.jnt_qposadr[j]),
                model.body(int(model.jnt_bodyid[j])).name,
                tuple(np.round(model.jnt_axis[j], 9)),
                tuple(np.round(model.jnt_pos[j], 9)),
            )
            for j in range(model.njnt)
        ],
        "bodies": [
            (
                model.body(b).name,
                model.body(int(model.body_parentid[b])).name,
                tuple(np.round(model.body_pos[b], 9)),
                tuple(np.round(model.body_quat[b], 9)),
            )
            for b in range(model.nbody)
        ],
        "qpos0": tuple(np.round(model.qpos0, 9)),
    }


def geom_contact(model: Any, geom: int) -> dict[str, Any]:
    """The compiled contact parameters of one geom, as MJCF attribute values."""
    return {
        "contype": int(model.geom_contype[geom]),
        "conaffinity": int(model.geom_conaffinity[geom]),
        "condim": int(model.geom_condim[geom]),
        "priority": int(model.geom_priority[geom]),
        "friction": [float(v) for v in model.geom_friction[geom]],
        "solref": [float(v) for v in model.geom_solref[geom]],
        "solimp": [float(v) for v in model.geom_solimp[geom]],
        "solmix": float(model.geom_solmix[geom]),
        "margin": float(model.geom_margin[geom]),
        "gap": float(model.geom_gap[geom]),
    }


def body_contacts(model: Any) -> dict[str, dict[str, Any]]:
    """Contact parameters of each body that has colliding geometry, by body name.

    A geom collides when its contype or conaffinity is nonzero. Raises when one body's
    colliding geoms differ in any contact parameter, because a single replacement
    primitive could only keep one of them.
    """
    found: dict[str, list[dict[str, Any]]] = {}
    for geom in range(model.ngeom):
        if not (model.geom_contype[geom] or model.geom_conaffinity[geom]):
            continue
        body = model.body(int(model.geom_bodyid[geom])).name or "world"
        found.setdefault(body, []).append(geom_contact(model, geom))
    contacts = {}
    for body, settings in found.items():
        for other in settings[1:]:
            differing = [name for name in CONTACT_FIELDS if other[name] != settings[0][name]]
            if differing:
                raise InteractionBenchError(
                    f"The partner body {body!r} has colliding geometry with different "
                    f"{', '.join(differing)}; one human primitive cannot keep them all. "
                    "Give that body's colliding geoms the same contact parameters."
                )
        contacts[body] = settings[0]
    return contacts


def _check_human(engine: Any, human: Any, source: Any, contacts: dict[str, Any]) -> None:
    """The written model keeps the skeleton, inertia and every body's contact parameters."""
    if kinematic_signature(engine, human) != kinematic_signature(engine, source):
        raise InteractionBenchError("The written human partner changed the partner's skeleton")
    if not (
        np.allclose(human.body_mass, source.body_mass, rtol=0, atol=1e-12)
        and np.allclose(human.body_inertia, source.body_inertia, rtol=0, atol=1e-12)
    ):
        raise InteractionBenchError("The written human partner changed the partner's inertia")
    written = body_contacts(human)
    if written != contacts:
        raise InteractionBenchError(
            "The written human partner does not reproduce the source contact parameters "
            f"(source bodies {sorted(contacts)}, written bodies {sorted(written)})"
        )


def build_human_partner(partner_xml: Path, destination: Path) -> Path:
    """Write a human-bodied copy of the G1 partner model to `destination/model.xml`."""
    import mujoco

    source = mujoco.MjModel.from_xml_path(str(partner_xml))
    if source.nu != 0:
        raise InteractionBenchError("The CoDance partner model must be kinematic (no actuators)")
    frames = _rest_frames(mujoco, source)
    shapes = _shapes()
    missing = sorted({shape["body"] for shape in shapes} - set(frames))
    if missing:
        raise InteractionBenchError(f"The partner model lacks the G1 bodies {missing}")
    contacts = body_contacts(source)
    unsupported = set(contacts) - {shape["body"] for shape in shapes}
    if unsupported:
        raise InteractionBenchError(
            "The source has colliding bodies without replacement human geometry: "
            f"{sorted(unsupported)}"
        )

    spec = mujoco.MjSpec.from_file(str(partner_xml))
    spec.modelname = "codance_human_partner"
    for body in spec.bodies:
        for geom in list(body.geoms):
            spec.delete(geom)
        if body.name and body.name != "world":
            # Keep the compiled inertia so the swap changes geometry and nothing else.
            index = source.body(body.name).id
            body.explicitinertial = True
            body.mass = float(source.body_mass[index])
            body.ipos = source.body_ipos[index].tolist()
            body.iquat = source.body_iquat[index].tolist()
            body.inertia = source.body_inertia[index].tolist()
    for collection in (spec.meshes, spec.materials, spec.textures):
        for item in list(collection):
            spec.delete(item)
    spec.compiler.meshdir = ""
    spec.compiler.texturedir = ""

    for index, shape in enumerate(shapes):
        origin, rotation = frames[shape["body"]]
        body = spec.body(shape["body"])
        attributes: dict[str, Any] = {
            "name": f"human_{index}_{shape['body']}",
            "rgba": list(_SKIN),
        }
        if shape["body"] in contacts:
            attributes.update(group=3, **contacts[shape["body"]])
        else:
            attributes.update(contype=0, conaffinity=0, group=2)
        if "fromto" in shape:
            ends = np.array(shape["fromto"], dtype=float).reshape(2, 3)
            local = (ends - origin) @ rotation
            attributes.update(
                type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                fromto=local.reshape(-1).tolist(),
                size=[shape["radius"], 0.0, 0.0],
            )
        else:
            center = (np.array(shape["center"], dtype=float) - origin) @ rotation
            attributes.update(
                type=mujoco.mjtGeom.mjGEOM_SPHERE,
                pos=center.tolist(),
                size=[shape["radius"], 0.0, 0.0],
            )
        body.add_geom(**attributes)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        spec.compile()
    destination.mkdir(parents=True, exist_ok=False)
    model_path = destination / "model.xml"
    model_path.write_text(spec.to_xml(), encoding="utf-8")
    # Validate what was written, as the simulation will load it.
    _check_human(mujoco, mujoco.MjModel.from_xml_path(str(model_path)), source, contacts)
    return model_path


# ---------------------------------------------------------------------------
# Avatar rig for viewers
# ---------------------------------------------------------------------------


def _segments() -> list[dict[str, Any]]:
    """How each Biped bone follows a partner body.

    `source` is the bone's rest direction in the partner skeleton, from one body origin
    to another or along a fixed world vector. `child` is the avatar bone that marks the
    avatar's own rest direction. `hint` picks the character axis that fixes the twist.
    """
    segments: list[dict[str, Any]] = [
        {"bone": "Bip01 Pelvis", "body": "pelvis", "source": ["pelvis", "torso_link"],
         "child": "Bip01 Spine", "hint": "left"},
        {"bone": "Bip01 Spine", "body": "torso_link",
         "source": ["torso_link", "left_shoulder_pitch_link", "right_shoulder_pitch_link"],
         "child": "Bip01 Neck", "hint": "left"},
    ]  # fmt: skip
    for side, letter in (("left", "L"), ("right", "R")):
        segments += [
            {"bone": f"{BIPED} {letter} Thigh", "body": f"{side}_hip_yaw_link",
             "source": [f"{side}_hip_pitch_link", f"{side}_knee_link"],
             "child": f"{BIPED} {letter} Calf", "hint": "forward"},
            {"bone": f"{BIPED} {letter} Calf", "body": f"{side}_knee_link",
             "source": [f"{side}_knee_link", f"{side}_ankle_roll_link"],
             "child": f"{BIPED} {letter} Foot", "hint": "forward"},
            {"bone": f"{BIPED} {letter} Foot", "body": f"{side}_ankle_roll_link",
             "source": {"vector": [0.15, 0.0, -0.035]},
             "child": f"{BIPED} {letter} Toe0", "hint": "up"},
            {"bone": f"{BIPED} {letter} UpperArm", "body": f"{side}_shoulder_yaw_link",
             "source": [f"{side}_shoulder_roll_link", f"{side}_elbow_link"],
             "child": f"{BIPED} {letter} Forearm", "hint": "forward"},
            {"bone": f"{BIPED} {letter} Forearm", "body": f"{side}_elbow_link",
             "source": [f"{side}_elbow_link", f"{side}_wrist_yaw_link"],
             "child": f"{BIPED} {letter} Hand", "hint": "up"},
            {"bone": f"{BIPED} {letter} Hand", "body": f"{side}_wrist_yaw_link",
             "source": {"vector": [1.0, 0.0, 0.0]},
             "child": f"{BIPED} {letter} Finger2", "hint": "up"},
        ]  # fmt: skip
    return segments


def avatar_rig(partner_xml: Path, glb: str) -> dict[str, Any]:
    """Describe how a Biped-rigged avatar follows the partner's body poses.

    The rig stores the partner skeleton's rest frames so a viewer can turn each recorded
    body pose into a rotation from rest. Positions are anchored at the hip midpoint and
    the avatar is scaled to the partner's hip-to-ankle length.
    """
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(partner_xml))
    frames = _rest_frames(mujoco, model)
    segments = _segments()
    used: set[str] = {"left_hip_pitch_link", "right_hip_pitch_link", "left_ankle_roll_link"}
    for segment in segments:
        used.add(segment["body"])
        if isinstance(segment["source"], list):
            used.update(segment["source"])
    missing = sorted(used - set(frames))
    if missing:
        raise InteractionBenchError(f"The partner model lacks the bodies {missing} used by the rig")
    rest = {}
    for name in sorted(used):
        position, rotation = frames[name]
        quaternion = np.zeros(4)
        mujoco.mju_mat2Quat(quaternion, rotation.reshape(-1))
        rest[name] = {
            "position": [float(v) for v in position],
            "orientation": [float(v) for v in quaternion],
        }
    return {
        "schema": RIG_SCHEMA,
        "glb": glb,
        "coordinates": "right_handed_z_up_metres",
        "quaternion_layout": "wxyz",
        "rest": rest,
        "anchor": {
            "bodies": ["left_hip_pitch_link", "right_hip_pitch_link"],
            "bones": [f"{BIPED} L Thigh", f"{BIPED} R Thigh"],
        },
        "scale": {
            "bodies": ["left_hip_pitch_link", "left_ankle_roll_link"],
            "bones": [f"{BIPED} L Thigh", f"{BIPED} L Foot"],
        },
        "left": {
            "bodies": ["left_hip_pitch_link", "right_hip_pitch_link"],
            "bones": [f"{BIPED} L Thigh", f"{BIPED} R Thigh"],
        },
        "segments": segments,
    }


def viewer_geometry(partner_xml: Path, actor: str = "partner") -> dict[str, Any]:
    """The human shapes in the viewer's `--geometry-file` format, keyed by body.

    Capsules become `{"kind": "capsule", "size": [length, radius]}` and spheres
    `{"kind": "sphere", "size": [radius]}`, each with its pose in the body frame. Bodies
    without a shape, such as the G1's intermediate joint links, get an empty list so the
    viewer draws nothing for them instead of a fallback marker.
    """
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(partner_xml))
    bodies: dict[str, list[dict[str, Any]]] = {
        model.body(index).name: [] for index in range(1, model.nbody)
    }
    for geom in range(model.ngeom):
        kind = int(model.geom_type[geom])
        size = model.geom_size[geom]
        if kind == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
            shape = {"kind": "capsule", "size": [float(2 * size[1]), float(size[0])]}
        elif kind == int(mujoco.mjtGeom.mjGEOM_SPHERE):
            shape = {"kind": "sphere", "size": [float(size[0])]}
        else:
            continue
        shape["pose"] = [*map(float, model.geom_pos[geom]), *map(float, model.geom_quat[geom])]
        bodies.setdefault(model.body(int(model.geom_bodyid[geom])).name, []).append(shape)
    return {actor: bodies}


# ---------------------------------------------------------------------------
# Input-copy plan
# ---------------------------------------------------------------------------


@dataclass
class InputPlan:
    """The files a derived setup needs from its source setup, by relative POSIX path.

    `files` maps each path to its source file and SHA-256. `bundles` are the model
    directories copied whole, because an actor's model identity is the hash of its whole
    directory. Nothing else in the source folder is copied.
    """

    root: Path
    runs: Path
    files: dict[str, tuple[Path, str]] = field(default_factory=dict)
    bundles: set[str] = field(default_factory=set)
    frozen_scene: ResolvedScene | None = None

    def relative(self, path: Path, label: str) -> str:
        resolved = path.resolve()
        if not resolved.is_relative_to(self.root):
            raise InteractionBenchError(
                f"{label} {path} is outside the source setup folder, so the derived setup "
                "could not be standalone"
            )
        return resolved.relative_to(self.root).as_posix()

    def add_file(self, path: Path, label: str) -> str:
        if path.is_symlink() or not path.is_file():
            raise InteractionBenchError(f"{label} is not a regular file: {path}")
        relative = self.relative(path, label)
        if relative not in self.files:
            self.files[relative] = (path.resolve(), file_hash(path))
        return relative

    def add_bundle(self, model: Path, label: str) -> str:
        """Copy the model's whole directory, which its identity hash covers."""
        directory = model.resolve().parent
        if directory == self.root:
            raise InteractionBenchError(
                f"{label} lies directly in the setup folder; its model identity would cover "
                "every file there, including outputs. Move the model into its own folder."
            )
        relative = self.relative(directory, f"{label} folder")
        if self.runs.is_relative_to(directory):
            raise InteractionBenchError(f"{label} folder contains the setup's runs folder")
        for path in sorted(directory.rglob("*")):
            if path.is_symlink():
                raise InteractionBenchError(f"Model bundle contains a symlink: {path}")
            if path.is_file():
                self.add_file(path, f"{label} bundle file")
        self.bundles.add(relative)
        return relative

    def inside_bundle(self, relative: str) -> str | None:
        """The copied bundle that contains `relative`, if any."""
        for bundle in sorted(self.bundles):
            if relative == bundle or relative.startswith(f"{bundle}/"):
                return bundle
        return None


def model_files(engine: Any, model_xml: Path) -> set[Path]:
    """Every file a MuJoCo MJCF reads: itself, included and attached MJCF files, and the
    mesh, heightfield, skin and texture files it names."""
    seen: set[Path] = set()

    def visit(main: Path) -> None:
        main = main.resolve()
        if main in seen:
            return
        seen.add(main)
        directory = main.parent
        pending = [main]
        while pending:
            current = pending.pop()
            try:
                tree = ET.parse(current)
            except (OSError, ET.ParseError) as error:
                raise InteractionBenchError(f"Cannot read MJCF {current}: {error}") from error
            for element in tree.iter():
                name = element.get("file")
                if not name or element.tag not in ("include", "model"):
                    continue
                path = (directory / name).resolve()
                if element.tag == "model":
                    visit(path)
                elif path not in seen:
                    seen.add(path)
                    pending.append(path)
        try:
            spec = engine.MjSpec.from_file(str(main))
        except ValueError as error:
            raise InteractionBenchError(f"Cannot parse MJCF {main}: {error}") from error
        meshdir = directory / spec.compiler.meshdir
        texturedir = directory / spec.compiler.texturedir
        for collection in ("meshes", "hfields", "skins"):
            for item in getattr(spec, collection, ()):
                if getattr(item, "file", ""):
                    seen.add((meshdir / item.file).resolve())
        for texture in getattr(spec, "textures", ()):
            for name in (texture.file, *getattr(texture, "cubefiles", ())):
                if name:
                    seen.add((texturedir / name).resolve())

    visit(model_xml)
    return seen


def _setting_file(root: Path, value: Any, label: str) -> Path:
    path = asset_path(root, value, label)
    if not path.is_file():
        raise InteractionBenchError(f"{label} does not exist: {path}")
    return path


def input_plan(engine: Any, document: dict[str, Any], root: Path) -> InputPlan:
    """The explicit list of source files a human-partner setup needs.

    Actor model bundles (all but the partner, whose model is replaced) and any model
    files they read outside their bundle; the source motion, if any; the CoDance
    controller's checkpoint with its external tensor data and its compliance track; the
    partner replay and every spring pose track; and the documents and assets of a
    static scene from any installed provider, materialized from its resolved data.
    The prepared reference is rewritten, not copied.
    """
    plan = InputPlan(root, asset_path(root, document.get("runs", "runs"), "runs"))
    actors = document["actors"]
    if not isinstance(actors, dict) or "partner" not in actors:
        raise InteractionBenchError("The source setup needs a partner actor")
    for name, actor in actors.items():
        if name == "partner":
            continue
        spec = fields(actor, f"actors.{name}", required=("model",), optional=("translation",))
        model = _setting_file(root, spec["model"], f"actors.{name}.model")
        bundle = plan.add_bundle(model, f"The {name} model")
        for dependency in sorted(model_files(engine, model)):
            relative = plan.relative(dependency, f"A file read by the {name} model")
            if plan.inside_bundle(relative) != bundle:
                plan.add_file(dependency, f"A file read by the {name} model")
    if "source" in document:
        plan.add_file(_setting_file(root, document["source"], "source"), "source")

    controller = fields(
        document["controller"], "controller", required=("name",), optional=("settings",)
    )
    settings = controller.get("settings", {})
    if controller["name"] == "codance":
        from interactionbench.onnx_capture import capture_onnx

        fields(
            settings,
            "CoDance controller settings",
            required=("checkpoint", "compliance"),
            optional=("robot", "partner", "reference_offset_s"),
        )
        checkpoint = _setting_file(root, settings["checkpoint"], "controller checkpoint")
        plan.add_file(checkpoint, "controller checkpoint")
        for location in capture_onnx(checkpoint).identity["external_data"]:
            plan.add_file(checkpoint.parent / location, "checkpoint external data")
        compliance = _setting_file(root, settings["compliance"], "controller compliance")
        plan.add_file(compliance, "controller compliance")
    elif settings:
        raise InteractionBenchError(
            f"Cannot tell which files the {controller['name']!r} controller reads from its "
            "settings; derive supports the codance controller and controllers without settings"
        )

    simulation = document["simulation"].get("settings", {})
    replay = _setting_file(root, simulation.get("partner_replay"), "partner_replay")
    plan.add_file(replay, "partner_replay")
    springs = simulation.get("spring_effects", [])
    if not isinstance(springs, list):
        raise InteractionBenchError("CoDance spring_effects must be a list")
    for index, spring in enumerate(springs):
        label = f"spring_effects[{index}]"
        try:
            tracks = (
                spring["target_pose_track"]["data"],
                spring["capture_frame"]["reference_pose_track"]["data"],
            )
        except (KeyError, TypeError) as error:
            raise InteractionBenchError(f"{label} lacks its pose track data: {error}") from error
        for track in tracks:
            plan.add_file(_setting_file(root, track, f"{label} pose track"), f"{label} track")

    if "scene" in document:
        # Provider outputs contain complete static data and verified asset sources.
        plan.frozen_scene = resolve_scene(scene_selection(document["scene"]), plan.root)
    return plan


def _write_scene(plan: InputPlan, staging: Path, document: dict[str, Any]) -> None:
    scene = plan.frozen_scene
    if scene is None:
        return
    folder = staging / "static-scene"
    folder.mkdir()
    persist_scene(scene, folder)
    selection: dict[str, Any] = {}
    if scene.physical is not None:
        target = folder / "physical.json"
        write_json(target, scene.physical.document())
        selection["physical"] = {
            "name": "file",
            "settings": {"file": target.relative_to(staging).as_posix()},
        }
    if scene.visual is not None:
        target = folder / "scene" / "assets" / "visual.json"
        write_json(target, scene.visual.document())
        selection["visual"] = {
            "name": "file",
            "settings": {"file": target.relative_to(staging).as_posix()},
        }
    document["scene"] = selection


def _copy_inputs(plan: InputPlan, destination: Path) -> None:
    for relative, (source, digest) in sorted(plan.files.items()):
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        if file_hash(target) != digest:
            raise InteractionBenchError(f"{relative} changed while it was being copied")


# ---------------------------------------------------------------------------
# Setup derivation
# ---------------------------------------------------------------------------


def _validate_derived(setup_file: Path, source_root: Path, plan: InputPlan) -> None:
    """Load the derived setup as a trial would and check every copied input."""
    import mujoco

    from interactionbench.reference import parse_reference
    from interactionbench.setup import load_setup

    from .model import partner_model, robot_model
    from .simulation import CoDanceSimulation

    root = setup_file.parent
    for relative, (_, digest) in sorted(plan.files.items()):
        if file_hash(root / relative) != digest:
            raise InteractionBenchError(f"The derived setup's copy of {relative} differs")
    setup = load_setup(setup_file)
    models = {
        name: (partner_model if name == "partner" else robot_model)(mujoco, actor.model)[1]
        for name, actor in setup.actors.items()
    }
    if setup.reference is None:
        raise InteractionBenchError("The derived setup lost its reference")
    parse_reference(read_json(setup.reference), models)
    if setup.controller.name == "codance":
        from interactionbench.onnx_capture import capture_onnx

        from .tracks import read_track

        settings = setup.controller.settings
        copied = capture_onnx(asset_path(root, settings["checkpoint"], "checkpoint"))
        original = capture_onnx(asset_path(source_root, settings["checkpoint"], "checkpoint"))
        if copied.identity["inference"] != original.identity["inference"]:
            raise InteractionBenchError("The derived checkpoint differs from the source policy")
        read_track(asset_path(root, settings["compliance"], "compliance"), "times_s", stiffness=4)
    scene = resolve_scene(setup.scene, root)
    if plan.frozen_scene is not None and (
        scene is None or scene.identity() != plan.frozen_scene.identity()
    ):
        raise InteractionBenchError("The derived setup resolves a different static scene")
    simulation = CoDanceSimulation(
        setup.actors,
        setup.timestep_ns,
        setup.seed,
        setup.simulation.settings,
        root,
        physical_scene=scene.physical if scene is not None else None,
    )
    simulation.close()


def derive(source_setup: Path, destination: Path, avatar: Path | None = None) -> Path:
    """Write a new setup like a staged CoDance waltz whose partner has a human body.

    Only the files the setup declares are copied, following `input_plan`: other actors'
    model bundles (whole, so their identities are unchanged, including a bundle the
    partner shares), the controller, simulation, source and scene inputs. Old outcomes,
    exported meshes, replays and any other files in the source folder are left behind.
    Static scenes from any installed provider are materialized as file providers with
    identical physical/visual data hashes and verified assets. Their original provider
    records are retained in reference provenance. `runs` and all control settings keep
    their meaning; only the partner model and scene file locations change.
    The reference is copied with only the
    partner's model hash changed and an embodiment-swap provenance added.
    `partner-geometry.json` lets the viewer draw the human shapes. With `avatar`, the GLB
    is copied beside a rig file so the viewer can draw a skinned human.

    The setup is built in a staging folder, loaded and checked like a trial would load it,
    and only then renamed to `destination`. On any failure the staging folder is removed.
    """
    import mujoco

    source_setup = source_setup.resolve()
    root = source_setup.parent
    destination = destination.resolve()
    if destination.exists():
        raise InteractionBenchError(f"Output already exists: {destination}")
    if destination.is_relative_to(root) and destination != root:
        raise InteractionBenchError("Place the human-partner setup outside the source setup")
    document = read_json(source_setup)
    if not isinstance(document, dict):
        raise InteractionBenchError("The source setup must be a JSON object")
    if document["simulation"].get("name") != "codance-mujoco":
        raise InteractionBenchError("The source setup must use the codance-mujoco simulation")
    if "reference" not in document:
        raise InteractionBenchError("The source setup must name a prepared reference")
    partner_xml = _setting_file(root, document["actors"]["partner"]["model"], "partner model")
    reference_file = _setting_file(root, document["reference"], "reference")
    reference_bytes = reference_file.read_bytes()
    try:
        reference = parse_json(reference_bytes.decode("utf-8"), "source reference")
    except UnicodeError as error:
        raise InteractionBenchError("The source reference must be UTF-8 JSON") from error
    original_hash = reference["actors"]["partner"]["model_sha256"]
    if original_hash != directory_hash(partner_xml):
        raise InteractionBenchError("The source reference does not match its partner model")

    plan = input_plan(mujoco, document, root)
    reference_name = plan.relative(reference_file, "reference")
    human_name = next(
        (name for name in _HUMAN_DIRECTORIES if plan.inside_bundle(name) is None), None
    )
    if human_name is None:
        raise InteractionBenchError("No place for the human model outside the copied bundles")
    avatar_name = f"{Path(human_name).parent.as_posix()}/partner-avatar.glb".lstrip("./")
    generated = [source_setup.name, reference_name, "partner-geometry.json", human_name]
    if avatar is not None:
        generated += [avatar_name, "partner-avatar.json"]
    if plan.frozen_scene is not None:
        generated.append("static-scene")
    for name in generated:
        bundle = plan.inside_bundle(name)
        clash = [path for path in plan.files if path == name or path.startswith(f"{name}/")]
        if bundle is not None or clash:
            raise InteractionBenchError(
                f"The derived setup would write {name} over a copied input "
                f"({bundle or clash[0]}); move that input or output"
            )

    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = destination.parent / f".{destination.name}.{secrets.token_hex(6)}.partial"
    staging.mkdir()
    try:
        _copy_inputs(plan, staging)
        human_xml = build_human_partner(partner_xml, staging / human_name)
        reference["actors"]["partner"]["model_sha256"] = directory_hash(human_xml)
        previous = reference.get("provenance")
        reference["provenance"] = {
            "schema": PROVENANCE_SCHEMA,
            "kind": "embodiment_swap",
            "converter": {
                "name": "interactionbench_codance.human_partner",
                "identity": code_identity("interactionbench_codance.human_partner"),
                "change": "partner G1 link geometry replaced by human-proportioned shapes",
                "unchanged": [
                    "partner skeleton and joint layout",
                    "partner configurations and velocities",
                    "partner contact parameters on colliding bodies",
                    "robot reference",
                    "time axis",
                ],
                "source_scene": plan.frozen_scene.document() if plan.frozen_scene else None,
                "copied_inputs": {
                    relative: digest for relative, (_, digest) in sorted(plan.files.items())
                },
            },
            "source": {
                "path": reference_name,
                "sha256": hashlib.sha256(reference_bytes).hexdigest(),
                "partner_model_sha256": original_hash,
            },
            "targets": {
                "robot": reference["actors"]["robot"]["model_sha256"],
                "partner": reference["actors"]["partner"]["model_sha256"],
            },
            "previous_provenance": previous,
        }
        write_json(staging / reference_name, reference)
        document["actors"]["partner"]["model"] = human_xml.relative_to(staging).as_posix()
        _write_scene(plan, staging, document)
        write_json(staging / source_setup.name, document)
        write_json(staging / "partner-geometry.json", viewer_geometry(human_xml))
        if avatar is not None:
            target = staging / avatar_name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(avatar, target)
            write_json(staging / "partner-avatar.json", avatar_rig(human_xml, avatar_name))
        _validate_derived(staging / source_setup.name, root, plan)
        if destination.exists():
            raise InteractionBenchError(f"Output already exists: {destination}")
        publish_directory(staging, destination)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return destination / source_setup.name


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("setup", type=Path, help="staged CoDance waltz setup.json")
    parser.add_argument("output", type=Path, help="new setup directory")
    parser.add_argument("--avatar", type=Path, help="Biped-rigged human GLB for the viewer")
    args = parser.parse_args()
    try:
        print(derive(args.setup, args.output, args.avatar))
    except (InteractionBenchError, OSError, KeyError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
