"""Docker/PyBullet simulation for the native salsa interaction-graph scene.

Launches ``bullet_scene.py`` (bundled alongside this module) inside the
interaction-graph Docker image and communicates over line-delimited JSON on
stdin/stdout. Protocol lines from the scene are prefixed with ``IB ``; all
other stdout is ignored; stderr is captured to a per-trial log file.

One simulation serves exactly one construction and one reset. Call ``close()``
when finished (or use as a context manager). ``get_state()`` returns the state
of the latest reset or step from memory; it never sends a request to the worker.

A selected physical scene (`interactionbench.scenes.PhysicalScene`) is validated
here, sent to the worker as the first stdin line, and realized in the authors'
PyBullet world before its reset (see ``bullet_scene.py``). Without one the
worker command, its input, and the world are exactly as before.
"""

from __future__ import annotations

import json
import math
import queue
import re
import shutil
import subprocess
import threading
import time
import uuid
import weakref
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from typing import IO, Any

import numpy as np

from interactionbench.api import (
    ActorState,
    Commands,
    Contact,
    ExternalEffect,
    InteractionBenchError,
    Joint,
    JointOrientation,
    Model,
    Point,
    Pose,
    SceneState,
    SimulationOutput,
    Step,
    Target,
    Termination,
)
from interactionbench.files import asset_path, fields, file_hash, json_text
from interactionbench.files import git_revision as _git_revision
from interactionbench.scenes import SHAPE_KINDS, PhysicalScene
from interactionbench.setup import Actor

from .contract import (
    ACTORS,
    GRASP_CONSTRAINTS,
    OBSERVATION_SIZE,
    SENSORS,
    TIMESTEP_NS,
    UPSTREAM_COMMIT,
    check_actor_model,
)

FPS_SIM = 480
FPS_CON = 30
SEED = 0
CAPABILITIES = {
    "effort_receipts": "none",
    "contact_observation": "interval_endpoint",
    "external_effects": "per_tick",
}
EFFECT_KINDS = ("prescribed_wrench", "fixed_constraint")

# URDF paths relative to the upstream directory (must match the scene spec).
URDFS = {
    "player1": "data/character/cmu_salsa_male_box.urdf",
    "player2": "data/character/cmu_salsa_female_box.urdf",
}

# Upstream files whose sha256 is recorded in the outcome manifest for provenance.
UPSTREAM_FILES = (
    "data/spec/IG/salsa_grasp_scaled_exp01.yaml",
    "data/motion/cmu/interactions/salsa/Hard_05_male_30fps_short.bvh",
    "data/motion/cmu/interactions/salsa/Hard_05_female_30fps_short.bvh",
    "data/motion/cmu/cmu_salsa_male_hierarchy.bvh",
    "data/motion/cmu/cmu_salsa_female_hierarchy.bvh",
)

DEFAULT_IMAGE = "interactiongraph-local:setup"
PYBULLET_VERSION = "3.0.8"

# bullet_scene.py is bundled in the same package directory.
_SCENE_SCRIPT = Path(__file__).with_name("bullet_scene.py")

CONTAINER_UPSTREAM = "/upstream"
CONTAINER_SCENE = "/opt/interactionbench/bullet_scene.py"
CONTAINER_ENV = {
    "PYOPENGL_PLATFORM": "osmesa",
    "PYTHONPATH": CONTAINER_UPSTREAM,
    "PYTHONDONTWRITEBYTECODE": "1",
    "PYTHONUNBUFFERED": "1",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
}

READY_TIMEOUT_S = 600.0
STEP_TIMEOUT_S = 60.0
EXIT_TIMEOUT_S = 10.0

# Physical scene wire contract; bullet_scene.py carries identical copies.
SCENE_FLAG = "--physical-scene"
STATIC_PREFIX = "scene:"
FLOOR = "floor"
MATERIAL_TOLERANCE = 1e-6
MATERIAL_RULE = (
    "the upstream ground takes the floor material and each static object is a fixed Bullet "
    "body with its material; Bullet combines the coefficients of the two touching bodies "
    "(by default the product of their lateral frictions), so effective friction also "
    "depends on each actor link's own coefficient, reported in actor_link_sliding_friction"
)

_PREFIX = b"IB "
_IMAGE_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/:@-]*")


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _vector(value: Any, label: str, length: int) -> tuple[float, ...]:
    if (
        not isinstance(value, list)
        or len(value) != length
        or any(type(v) not in (int, float) or not math.isfinite(v) for v in value)
    ):
        raise InteractionBenchError(f"{label} must be {length} finite numbers")
    return tuple(float(v) for v in value)


def _names(value: Any, label: str) -> tuple[str, ...]:
    if (
        not isinstance(value, list)
        or not value
        or any(not isinstance(v, str) or not v for v in value)
        or len(set(value)) != len(value)
    ):
        raise InteractionBenchError(f"{label} must be a nonempty list of unique names")
    return tuple(value)


def _reject_constant(value: str) -> None:
    raise ValueError(f"{value} is not a JSON number")


def _finite(value: Any, label: str) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise InteractionBenchError(f"{label} must be a finite number")
    return float(value)


def _material_report(value: Any, label: str) -> dict[str, float]:
    spec = fields(
        value, label, required=("sliding_friction", "torsional_friction", "rolling_friction")
    )
    return {key: _finite(spec[key], f"{label} {key}") for key in sorted(spec)}


def _same_material(reported: dict[str, float], requested: Mapping[str, Any]) -> bool:
    return all(
        abs(reported[key] - float(value)) <= MATERIAL_TOLERANCE * max(1.0, abs(float(value)))
        for key, value in requested.items()
    )


def scene_report(data: Any, physical: PhysicalScene) -> dict[str, Any]:
    """Check the worker's report of the realized physical scene against the request.

    The ground must carry the floor material, and the static bodies must be exactly the
    requested objects, in order, each with its shape kind, its material, and an
    axis-aligned bounding box around its requested position.
    """
    report = fields(
        data,
        "physical scene report",
        required=("floor_contact_body", "ground", "static_bodies", "actor_link_sliding_friction"),
    )
    floor_name = report["floor_contact_body"]
    if floor_name != FLOOR:
        raise InteractionBenchError(f"The worker names floor contacts {floor_name!r}")
    ground = fields(
        report["ground"],
        "ground report",
        required=("plane_probes", "gravity", "bullet_body", "upstream_material", "material"),
    )
    _material_report(ground["upstream_material"], "upstream ground material")
    floor = physical.materials[physical.floor_material].document()
    if not _same_material(_material_report(ground["material"], "ground material"), floor):
        raise InteractionBenchError(f"The ground did not take the floor material {floor}")
    bodies = report["static_bodies"]
    expected = [f"{STATIC_PREFIX}{item.id}" for item in physical.objects]
    if not isinstance(bodies, list):
        raise InteractionBenchError("static_bodies must be a list")
    names = [body.get("name") for body in bodies if isinstance(body, dict)]
    if len(names) != len(bodies) or names != expected:
        raise InteractionBenchError(f"The worker did not realize exactly {expected}")
    for item, body in zip(physical.objects, bodies, strict=True):
        name = f"{STATIC_PREFIX}{item.id}"
        spec = fields(body, name, required=("name", "bullet_body", "kind", "material", "aabb"))
        if spec["kind"] != item.shape.kind:
            raise InteractionBenchError(f"{name} was realized as a {spec['kind']!r}")
        material = physical.materials[item.material].document()
        if not _same_material(_material_report(spec["material"], f"{name} material"), material):
            raise InteractionBenchError(f"{name} does not carry its material {material}")
        if not isinstance(spec["aabb"], list) or len(spec["aabb"]) != 2:
            raise InteractionBenchError(f"{name} aabb must be two corners")
        lower, upper = (_vector(corner, f"{name} aabb", 3) for corner in spec["aabb"])
        if not all(lo <= p <= hi for lo, p, hi in zip(lower, item.position, upper, strict=True)):
            raise InteractionBenchError(f"{name} bounding box does not contain its position")
    friction = fields(report["actor_link_sliding_friction"], "actor friction", required=ACTORS)
    for actor in ACTORS:
        span = fields(friction[actor], f"{actor} friction", required=("min", "max"))
        _finite(span["min"], f"{actor} friction min")
        _finite(span["max"], f"{actor} friction max")
    return dict(report)


def _pose(values: tuple[float, ...]) -> Pose:
    return (values[0], values[1], values[2], values[3], values[4], values[5], values[6])


def _point(values: tuple[float, ...]) -> Point:
    return (values[0], values[1], values[2])


def _pump(stream: IO[bytes], inbox: queue.Queue[bytes | None]) -> None:
    """Forward prefixed scene lines; put None when the stream ends."""
    try:
        for line in stream:
            if line.startswith(_PREFIX):
                inbox.put(line[len(_PREFIX) :])
    except (OSError, ValueError):
        pass
    finally:
        inbox.put(None)


def _docker(docker: str, *args: str) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            [docker, *args], capture_output=True, text=True, timeout=60, check=False
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise InteractionBenchError(f"Cannot query Docker: {error}") from error


def _image_identity(docker: str, image: str) -> dict[str, Any]:
    """Resolve a mutable image tag to the immutable image ID and any repository digests.

    The tag is resolved with `docker image ls`, because Docker Desktop on ARM hosts
    rejects `docker image inspect TAG` for linux/amd64 images while accepting the ID.
    """
    listed = _docker(docker, "image", "ls", "--no-trunc", "--format", "{{.ID}}", image)
    ids = sorted({line.strip() for line in listed.stdout.splitlines() if line.strip()})
    if listed.returncode != 0 or len(ids) != 1:
        detail = listed.stderr.strip() or f"{len(ids)} matching images"
        raise InteractionBenchError(f"Docker image {image} is not available locally: {detail}")
    (image_id,) = ids
    inspected = _docker(docker, "image", "inspect", "--format", "{{json .RepoDigests}}", image_id)
    if inspected.returncode != 0:
        raise InteractionBenchError(
            f"Cannot inspect Docker image {image_id}: {inspected.stderr.strip()}"
        )
    try:
        repo_digests = json.loads(inspected.stdout.strip() or "[]")
    except ValueError as error:
        raise InteractionBenchError(f"Unreadable digests for Docker image {image_id}") from error
    return {"image_id": image_id, "image_repo_digests": repo_digests}


def _shutdown(process: subprocess.Popen[bytes], docker: str, container: str) -> None:
    """Close stdin, wait briefly, then force-remove only this trial's container."""
    try:
        if process.stdin is not None:
            process.stdin.close()
    except OSError:
        pass
    try:
        process.wait(timeout=EXIT_TIMEOUT_S)
        return
    except subprocess.TimeoutExpired:
        pass
    try:  # noqa: SIM105
        subprocess.run(
            [docker, "rm", "--force", container],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        pass
    try:
        process.wait(timeout=EXIT_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------


class NativeSalsaSimulation:
    """Two salsa characters in the upstream PyBullet scene, stepped at 30 Hz.

    `physical_scene`, when given, sets the upstream ground's material and adds static
    collision bodies (all four contract shapes) before the reset.
    """

    physical_scene_shapes = SHAPE_KINDS
    # The worker log goes to the setup's resolved runs folder, given by preparation.
    accepts_simulation_output = True

    def __init__(
        self,
        actors: Mapping[str, Actor],
        timestep_ns: int,
        seed: int,
        settings: dict[str, Any],
        root: Path,
        *,
        physical_scene: PhysicalScene | None = None,
        simulation_output: SimulationOutput | None = None,
    ) -> None:
        self._finalizer: weakref.finalize[Any, Any] | None = None
        self._closed = False
        self._state: SceneState | None = None
        self._static_scene: dict[str, Any] | None = None
        self._static_names: frozenset[str] = frozenset()

        if physical_scene is not None:
            if not isinstance(physical_scene, PhysicalScene):
                raise InteractionBenchError("physical_scene must be a PhysicalScene")
            self._static_names = frozenset(
                f"{STATIC_PREFIX}{item.id}" for item in physical_scene.objects
            )

        if timestep_ns != TIMESTEP_NS:
            raise InteractionBenchError(f"native salsa requires timestep_ns={TIMESTEP_NS}")
        if set(actors) != set(ACTORS):
            raise InteractionBenchError(f"native salsa requires exactly the actors {ACTORS}")
        fields(settings, "native salsa settings", required=("upstream",), optional=("image",))
        if type(seed) is not int or seed != SEED:
            raise InteractionBenchError(f"native salsa requires seed={SEED}, the service seed")

        upstream = asset_path(root, settings["upstream"], "upstream")
        if not upstream.is_dir():
            raise InteractionBenchError(f"Missing upstream directory: {upstream}")

        sources: dict[str, Path] = {}
        for name in UPSTREAM_FILES:
            path = upstream / name
            if not path.is_file():
                raise InteractionBenchError(f"Missing upstream file: {path}")
            sources[name] = path

        image = settings.get("image", DEFAULT_IMAGE)
        if not isinstance(image, str) or _IMAGE_RE.fullmatch(image) is None:
            raise InteractionBenchError("image must be a Docker image reference")

        for actor in ACTORS:
            spec = actors[actor]
            if tuple(spec.translation) != (0.0, 0.0, 0.0):
                raise InteractionBenchError(f"{actor} translation is not supported")
            if spec.model.resolve() != (upstream / URDFS[actor]).resolve():
                raise InteractionBenchError(f"{actor} model must be {upstream / URDFS[actor]}")

        scene_script = _SCENE_SCRIPT
        if not scene_script.is_file():
            raise InteractionBenchError(f"Missing bundled scene script: {scene_script}")

        for path in (upstream, scene_script):
            if "," in str(path) or '"' in str(path):
                raise InteractionBenchError(f"Cannot bind-mount path with ',' or '\"': {path}")

        docker = shutil.which("docker")
        if docker is None:
            raise InteractionBenchError("native salsa requires the docker CLI")

        verified_revision = _git_revision(upstream)
        if verified_revision is not None and verified_revision != UPSTREAM_COMMIT:
            raise InteractionBenchError(
                f"upstream is at revision {verified_revision}, expected {UPSTREAM_COMMIT}"
            )

        self.timestep_ns = timestep_ns
        self._hashes = {
            **{URDFS[actor]: file_hash(actors[actor].model) for actor in ACTORS},
            **{name: file_hash(path) for name, path in sources.items()},
            scene_script.name: file_hash(scene_script),
        }
        self._identity: dict[str, Any] = {
            "image": image,
            "seed": seed,
            **_image_identity(docker, image),
            "upstream": {
                "repository": "https://github.com/DragonMyth/InteractionGraphS23",
                "expected_revision": UPSTREAM_COMMIT,
                "verified_revision": verified_revision,
                "revision_check": "git" if verified_revision is not None else "unavailable",
            },
        }
        self._container = f"ib-salsa-{uuid.uuid4().hex}"
        self._tick = 0
        self._reset_done = False
        self._last_effects: tuple[ExternalEffect, ...] = ()

        command = [
            docker, "run", "--rm", "--interactive", "--init",
            "--pull", "never", "--platform", "linux/amd64", "--network", "none",
            "--shm-size", "1g", "--cpus", "4",
            "--name", self._container,
            "--mount", f"type=bind,source={upstream},target={CONTAINER_UPSTREAM},readonly",
            "--mount", f"type=bind,source={scene_script},target={CONTAINER_SCENE},readonly",
            *(arg for key, val in CONTAINER_ENV.items() for arg in ("--env", f"{key}={val}")),
            "--workdir", "/tmp",
            image, "python", CONTAINER_SCENE,
        ]  # fmt: skip
        if physical_scene is not None:
            command.append(SCENE_FLAG)

        # Without an output context (direct construction) the setup default `runs` is used.
        if simulation_output is None:
            resolved_root = Path(root).resolve()
            simulation_output = SimulationOutput(resolved_root, resolved_root / "runs")
        elif not isinstance(simulation_output, SimulationOutput):
            raise InteractionBenchError("simulation_output must be a SimulationOutput")
        self._log = simulation_output.runs / "logs" / f"{self._container}.log"
        self._log_relative = simulation_output.relative(self._log)
        try:
            self._log.parent.mkdir(parents=True, exist_ok=True)
            with self._log.open("xb") as log_file:
                self._process = subprocess.Popen(
                    command,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=log_file,
                    start_new_session=True,
                )
        except OSError as error:
            raise InteractionBenchError(
                f"Cannot launch scene worker{self._log_note}: {error}"
            ) from error

        self._finalizer = weakref.finalize(self, _shutdown, self._process, docker, self._container)
        self._inbox: queue.Queue[bytes | None] = queue.Queue()
        assert self._process.stdout is not None
        threading.Thread(
            target=_pump, args=(self._process.stdout, self._inbox), daemon=True
        ).start()

        try:
            if physical_scene is not None:
                self._send({"physical_scene": physical_scene.document()})
            ready = self._receive("ready", READY_TIMEOUT_S)
            fields(
                ready,
                "ready reply",
                required=("type", "models", "state", "engine_version"),
                optional=("physical_scene",) if physical_scene is not None else (),
            )
            if physical_scene is not None:
                if "physical_scene" not in ready:
                    raise InteractionBenchError(
                        "The scene worker did not report the physical scene; it is older than "
                        "this simulation. Reinstall interactionbench-salsa."
                    )
                self._static_scene = {
                    **scene_report(ready["physical_scene"], physical_scene),
                    "static_contact_prefix": STATIC_PREFIX,
                    "material_rule": MATERIAL_RULE,
                }
            version = ready["engine_version"]
            if not isinstance(version, str) or version != PYBULLET_VERSION:
                raise InteractionBenchError(
                    f"native salsa is verified with pybullet {PYBULLET_VERSION}, "
                    f"scene reported {version!r}"
                )
            self._identity["version"] = version
            self.models: Mapping[str, Model] = MappingProxyType(
                self._models(ready["models"], actors)
            )
            self._initial, termination = self._parse_state(ready["state"], 0)
            if termination is not None:
                raise InteractionBenchError("Scene reported termination before the first step")
        except InteractionBenchError as error:
            self.close()
            raise InteractionBenchError(f"{error}{self._log_note}") from error
        except BaseException:
            self.close()
            raise

    @property
    def _log_note(self) -> str:
        return f" (worker log: {self._log})"

    @property
    def metadata(self) -> dict[str, Any]:
        data = self._metadata()
        if self._static_scene is not None:
            data["static_scene"] = self._static_scene
        return data

    def _metadata(self) -> dict[str, Any]:
        return {
            "engine": "pybullet",
            "host": "docker",
            "fps_sim": FPS_SIM,
            "fps_con": FPS_CON,
            "substeps_per_tick": FPS_SIM // FPS_CON,
            "timestep_ns": self.timestep_ns,
            "capabilities": dict(CAPABILITIES),
            "contact_observation_note": (
                "contacts are read once after the last of 16 substeps; a contact that "
                "starts and ends inside one control interval is not reported"
            ),
            "grasp_constraints": GRASP_CONSTRAINTS,
            "container": self._container,
            "worker_log": self._log_relative,
            "sha256": dict(self._hashes),
            **self._identity,
        }

    def _receive(self, kind: str, timeout: float) -> dict[str, Any]:
        deadline = time.monotonic() + timeout
        while True:
            try:
                line = self._inbox.get(timeout=max(0.0, deadline - time.monotonic()))
            except queue.Empty:
                self.close()
                raise InteractionBenchError(  # noqa: B904
                    f"Scene did not send {kind!r} within {timeout:g} s"
                )
            if line is None:
                self.close()
                code = self._process.returncode
                raise InteractionBenchError(f"Scene closed its output (exit status {code})")
            try:
                message = json.loads(line, parse_constant=_reject_constant)
            except ValueError as error:
                self.close()
                raise InteractionBenchError(f"Malformed scene reply: {error}") from error
            if not isinstance(message, dict):
                self.close()
                raise InteractionBenchError("Scene replies must be JSON objects")
            if message.get("type") == "error":
                self.close()
                raise InteractionBenchError(f"Scene error: {message.get('message')}")
            if message.get("type") != kind:
                self.close()
                raise InteractionBenchError(f"Expected {kind!r} reply, got {message.get('type')!r}")
            return message

    def _send(self, payload: dict[str, Any]) -> None:
        stdin = self._process.stdin
        assert stdin is not None
        try:
            stdin.write(json.dumps(payload, allow_nan=False, separators=(",", ":")).encode())
            stdin.write(b"\n")
            stdin.flush()
        except (OSError, ValueError) as error:
            self.close()
            raise InteractionBenchError(f"Cannot write to scene: {error}") from error

    def _models(self, data: Any, actors: Mapping[str, Actor]) -> dict[str, Model]:
        fields(data, "ready models", required=ACTORS)
        models = {}
        for actor in ACTORS:
            spec = fields(data[actor], f"{actor} model", required=("joints", "bodies", "qpos"))
            joints = _names(spec["joints"], f"{actor} joints")
            bodies = _names(spec["bodies"], f"{actor} bodies")
            count = len(joints)
            model = Model(
                path=actors[actor].model,
                fingerprint=self._hashes[URDFS[actor]],
                nq=7 + 4 * count,
                nv=6 + 3 * count,
                joints=tuple(
                    Joint(name, 7 + 4 * i, 6 + 3 * i, None) for i, name in enumerate(joints)
                ),
                bodies=bodies,
                default_configuration=_vector(spec["qpos"], f"{actor} qpos", 7 + 4 * count),
                quaternion_indices=(3, *(7 + 4 * i for i in range(count))),
            )
            check_actor_model(actor, model)
            models[actor] = model
        return models

    def _parse_state(self, data: Any, tick: int) -> tuple[SceneState, Termination | None]:
        spec = fields(
            data,
            "scene state",
            required=("tick", "actors", "contacts"),
            optional=("termination", "effects"),
        )
        if type(spec["tick"]) is not int or spec["tick"] != tick:
            raise InteractionBenchError(f"Scene returned tick {spec['tick']!r}, expected {tick}")
        fields(spec["actors"], "scene actors", required=ACTORS)
        states = {}
        for actor, model in self.models.items():
            item = fields(
                spec["actors"][actor], actor, required=("qpos", "qvel", "poses", "sensors")
            )
            poses = fields(item["poses"], f"{actor} poses", required=model.bodies)
            sensors = fields(item["sensors"], f"{actor} sensors", required=SENSORS)
            sizes = {
                "policy_observation": OBSERVATION_SIZE,
                "reference_orientation": 4 * len(model.joints),
            }
            states[actor] = ActorState(
                qpos=_vector(item["qpos"], f"{actor} qpos", model.nq),
                qvel=_vector(item["qvel"], f"{actor} qvel", model.nv),
                poses=MappingProxyType(
                    {b: _pose(_vector(poses[b], f"{actor} pose {b}", 7)) for b in model.bodies}
                ),
                sensors=MappingProxyType(
                    {k: _vector(sensors[k], f"{actor} {k}", sizes[k]) for k in SENSORS}
                ),
            )
        if not isinstance(spec["contacts"], list):
            raise InteractionBenchError("contacts must be a list")
        contacts = []
        for row in spec["contacts"]:
            row = fields(  # noqa: E501
                row, "contact", required=("body_a", "body_b", "point", "normal", "force_on_b")
            )
            if not isinstance(row["body_a"], str) or not isinstance(row["body_b"], str):
                raise InteractionBenchError("contact bodies must be names")
            for name in (row["body_a"], row["body_b"]):
                if name.startswith(STATIC_PREFIX) and name not in self._static_names:
                    raise InteractionBenchError(f"contact names unknown static body {name!r}")
            point, normal, force = (
                _point(_vector(row[k], f"contact {k}", 3))
                for k in ("point", "normal", "force_on_b")
            )
            contacts.append(Contact(row["body_a"], row["body_b"], point, normal, force))
        termination = None
        if spec.get("termination") is not None:
            end = fields(spec["termination"], "termination", required=("success", "reason"))
            if type(end["success"]) is not bool or not isinstance(end["reason"], str):
                raise InteractionBenchError(
                    "termination needs a boolean success and a string reason"
                )
            termination = Termination(end["success"], end["reason"])
        state = SceneState(tick, tick * self.timestep_ns, MappingProxyType(states), tuple(contacts))
        self._last_effects = self._effects(spec.get("effects", []))
        return state, termination

    def _effects(self, data: Any) -> tuple[ExternalEffect, ...]:
        if not isinstance(data, list):
            raise InteractionBenchError("effects must be a list")
        effects = []
        for row in data:
            spec = fields(
                row,
                "effect",
                required=("effect_id", "kind", "actor", "body", "active"),
                optional=("force", "torque", "point", "detail"),
            )
            if not isinstance(spec["effect_id"], str) or spec["kind"] not in EFFECT_KINDS:
                raise InteractionBenchError("effect needs a string id and a supported kind")
            actor, body = spec["actor"], spec["body"]
            if actor is not None and actor not in self.models:
                raise InteractionBenchError(f"effect names unknown actor {actor!r}")
            if body is not None and (
                actor is None or not isinstance(body, str) or body not in self.models[actor].bodies
            ):
                raise InteractionBenchError(f"effect names unknown body {body!r}")
            if type(spec["active"]) is not bool:
                raise InteractionBenchError("effect active must be a boolean")
            vectors = {}
            for key in ("force", "torque", "point"):
                value = spec.get(key)
                vectors[key] = None if value is None else _point(_vector(value, f"effect {key}", 3))
            detail = spec.get("detail", {})
            if not isinstance(detail, dict):
                raise InteractionBenchError("effect detail must be an object")
            try:
                json_text(detail)
            except (TypeError, ValueError) as error:
                raise InteractionBenchError(f"effect detail must be JSON data: {error}") from error
            effects.append(
                ExternalEffect(
                    spec["effect_id"],
                    spec["kind"],
                    actor,
                    body,
                    spec["active"],
                    force=vectors["force"],
                    torque=vectors["torque"],
                    point=vectors["point"],
                    detail=MappingProxyType(detail),
                )
            )
        return tuple(effects)

    def reset(self, targets: Mapping[str, Target]) -> SceneState:
        if self._closed or self._reset_done:
            raise InteractionBenchError("A native salsa simulation serves exactly one trial")
        if targets:
            raise InteractionBenchError("native salsa resets from the upstream reference motion")
        self._reset_done = True
        self._state = self._initial
        return self._state

    def get_state(self) -> SceneState:
        """The state of the latest reset or step, read from memory without the worker."""
        if self._closed:
            raise InteractionBenchError("The native salsa simulation is closed")
        if self._state is None:
            raise InteractionBenchError("Reset the native salsa simulation before reading state")
        return self._state

    def advance(self, commands: Commands) -> Step:
        if self._closed or not self._reset_done:
            raise InteractionBenchError("Advance requires an open simulation after reset")
        if set(commands) != set(ACTORS):
            raise InteractionBenchError(f"A simulation step needs commands for {ACTORS}")
        targets: dict[str, dict[str, list[float]]] = {}
        for actor, model in self.models.items():
            channels = commands[actor]
            if set(channels) != {joint.name for joint in model.joints}:
                raise InteractionBenchError(f"{actor} command must cover its joints exactly")
            targets[actor] = {}
            for joint in model.joints:
                command = channels[joint.name]
                if not isinstance(command, JointOrientation):
                    raise InteractionBenchError(f"{actor}/{joint.name} needs a JointOrientation")
                q = np.asarray(command.orientation, dtype=np.float64)
                if q.shape != (4,) or not np.isfinite(q).all() or np.linalg.norm(q) < 1e-6:
                    raise InteractionBenchError(f"Invalid orientation for {actor}/{joint.name}")
                targets[actor][joint.name] = [float(v) for v in q / np.linalg.norm(q)]
        try:
            self._send({"targets": targets})
            reply = self._receive("state", STEP_TIMEOUT_S)
            fields(reply, "state reply", required=("type", "state"))
            state, termination = self._parse_state(reply["state"], self._tick + 1)
        except InteractionBenchError as error:
            self.close()
            raise InteractionBenchError(f"{error}{self._log_note}") from error
        self._tick += 1
        self._state = state
        return Step(state=state, efforts={}, termination=termination, effects=self._last_effects)

    def close(self) -> None:
        self._closed = True
        self._state = None
        if self._finalizer is not None:
            self._finalizer()

    def __enter__(self) -> NativeSalsaSimulation:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
