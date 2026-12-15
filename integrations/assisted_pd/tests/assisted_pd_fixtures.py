"""Engine fixtures for the assisted MuJoCo tests: floating models, references, commands.

Every model is generated here; no motion data or model asset is downloaded.
"""

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from interactionbench.api import Effort, ExternalEffect, Impedance, Target
from interactionbench.files import directory_hash, write_json
from interactionbench.reference import REFERENCE_SCHEMA, read_reference
from interactionbench.setup import Actor

TIMESTEP_NS = 2_000_000
DT = TIMESTEP_NS / 1e9
IDENTITY = (1.0, 0.0, 0.0, 0.0)

# A floating pelvis whose centre of mass is off its origin, a massless marker that moves
# with it, and one actuated thigh. Layout: qpos [x y z qw qx qy qz hip], qvel [v w hip].
WALKER_XML = """
<mujoco>
  <worldbody>
    <body name="pelvis" pos="0 0 1">
      <freejoint name="root"/>
      <geom name="pelvis" type="box" size="0.1 0.15 0.08" pos="0.02 0 0" mass="10"/>
      <body name="marker" pos="0 0 0.2"/>
      <body name="thigh" pos="0 0 -0.1">
        <joint name="hip" axis="0 1 0" damping="1"/>
        <geom name="thigh" type="capsule" fromto="0 0 0 0 0 -0.4" size="0.05" mass="3"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="hip" joint="hip" forcelimited="true" forcerange="-50 50"/>
  </actuator>
</mujoco>
"""

# Another embodiment with other root body, root joint, and joint names, and other masses.
CRATE_XML = """
<mujoco>
  <worldbody>
    <body name="hips" pos="0 0 1">
      <freejoint name="base"/>
      <geom name="hips" type="sphere" size="0.12" mass="6"/>
      <body name="arm" pos="0.12 0 0">
        <joint name="shoulder" axis="0 0 1" damping="0.5"/>
        <geom name="arm" type="box" size="0.15 0.03 0.03" pos="0.15 0 0" mass="1.5"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="shoulder" joint="shoulder" forcelimited="true" forcerange="-20 20"/>
  </actuator>
</mujoco>
"""

# Unsupported arrangements.
FIXED_BASE_XML = """
<mujoco>
  <worldbody>
    <body name="link" pos="0 0 0.5">
      <joint name="hinge" axis="0 0 1"/>
      <geom type="box" size="0.1 0.1 0.1" mass="1"/>
    </body>
  </worldbody>
  <actuator><motor name="hinge" joint="hinge"/></actuator>
</mujoco>
"""

TWO_ROOTS_XML = """
<mujoco>
  <worldbody>
    <body name="one" pos="0 0 1">
      <freejoint name="one"/>
      <geom type="sphere" size="0.1" mass="1"/>
      <body name="tab" pos="0 0 0.2">
        <joint name="tab" axis="0 0 1"/>
        <geom type="sphere" size="0.02" mass="0.1"/>
      </body>
    </body>
    <body name="two" pos="1 0 1">
      <freejoint name="two"/>
      <geom type="sphere" size="0.1" mass="1"/>
    </body>
  </worldbody>
  <actuator><motor name="tab" joint="tab"/></actuator>
</mujoco>
"""

DETACHED_BODY_XML = """
<mujoco>
  <worldbody>
    <body name="pelvis" pos="0 0 1">
      <freejoint name="root"/>
      <geom type="sphere" size="0.1" mass="5"/>
      <body name="tab" pos="0 0 0.2">
        <joint name="tab" axis="0 0 1"/>
        <geom type="sphere" size="0.02" mass="0.1"/>
      </body>
    </body>
    <body name="post" pos="2 0 0.5">
      <geom type="box" size="0.05 0.05 0.5" mass="3"/>
    </body>
  </worldbody>
  <actuator><motor name="tab" joint="tab"/></actuator>
</mujoco>
"""

NESTED_ROOT_XML = """
<mujoco>
  <worldbody>
    <body name="stand" pos="0 0 1">
      <geom type="box" size="0.1 0.1 0.1" mass="5"/>
      <body name="pelvis" pos="0 0 0.5">
        <freejoint name="root"/>
        <geom type="sphere" size="0.1" mass="5"/>
        <body name="tab" pos="0 0 0.2">
          <joint name="tab" axis="0 0 1"/>
          <geom type="sphere" size="0.02" mass="0.1"/>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator><motor name="tab" joint="tab"/></actuator>
</mujoco>
"""


def write_model(root: Path, name: str, xml: str) -> Path:
    path = root / name / f"{name}.xml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(xml, encoding="utf-8")
    return path


def axis_angle(axis: Sequence[float], angle: float) -> tuple[float, float, float, float]:
    """Unit WXYZ quaternion rotating by `angle` radians about `axis`."""
    x, y, z = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    sine = math.sin(angle / 2)
    return (math.cos(angle / 2), float(sine * x), float(sine * y), float(sine * z))


def multiply(a: Sequence[float], b: Sequence[float]) -> tuple[float, float, float, float]:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


def pose(
    position: Sequence[float],
    orientation: Sequence[float] = IDENTITY,
    joint: float = 0.0,
) -> list[float]:
    """A configuration of either fixture model: root position, orientation, one joint."""
    return [*map(float, position), *map(float, orientation), float(joint)]


def still(
    linear: Sequence[float] = (0.0, 0.0, 0.0),
    angular: Sequence[float] = (0.0, 0.0, 0.0),
    joint: float = 0.0,
) -> list[float]:
    """A velocity of either fixture model; `angular` is in root body axes, as in MuJoCo."""
    return [*map(float, linear), *map(float, angular), float(joint)]


def write_reference(
    path: Path,
    times_ns: Sequence[int],
    tracks: Mapping[str, tuple[Path, Sequence[list[float]], Sequence[list[float]]]],
) -> Path:
    """A saved `interactionbench.reference.v1` file bound to each actor's model file."""
    write_json(
        path,
        {
            "schema": REFERENCE_SCHEMA,
            "times_ns": list(times_ns),
            "actors": {
                actor: {
                    "model_sha256": directory_hash(model),
                    "qpos": [list(row) for row in qpos],
                    "qvel": [list(row) for row in qvel],
                }
                for actor, (model, qpos, qvel) in tracks.items()
            },
        },
    )
    return path


def build(
    root: Path,
    actors: Mapping[str, Actor],
    reference: str = "reference.json",
    **settings: Any,
) -> Any:
    """An `AssistedMujocoSimulation` from the factory, called as preparation calls it."""
    from interactionbench_assisted_pd import assisted_mujoco

    options = {"reference": reference, **settings}
    return assisted_mujoco(dict(actors), TIMESTEP_NS, 0, options, root)


def disabled() -> dict[str, float]:
    """Settings that turn every assistance term off."""
    return {
        "root_translation_kp": 0,
        "root_translation_kd": 0,
        "root_rotation_kp": 0,
        "root_rotation_kd": 0,
        "gravity_compensation_fraction": 0,
    }


def start(simulation: Any, path: Path) -> Mapping[str, Target]:
    """Reset targets exactly as the Environment derives them from the setup reference."""
    return read_reference(path, simulation.models).at(0, simulation.models)


def zero_effort(simulation: Any) -> dict[str, dict[str, Effort]]:
    return {
        actor: {joint.name: Effort(0.0) for joint in model.joints}
        for actor, model in simulation.models.items()
    }


def holding(simulation: Any, tick: int) -> dict[str, dict[str, Any]]:
    """Joint impedance toward the joint's rest angle, with a command that varies by tick."""
    return {
        actor: {
            joint.name: Impedance(0.0, 0.0, 30.0, 2.0, 0.5 * math.sin(0.05 * tick))
            for joint in model.joints
        }
        for actor, model in simulation.models.items()
    }


def buffer(simulation: Any, effects: Sequence[ExternalEffect]) -> np.ndarray:
    """The `xfrc_applied` array the reported effects add up to, in reporting order."""
    model = simulation._model
    total = np.zeros((model.nbody, 6))
    for effect in effects:
        body = model.body(f"{effect.actor}/{effect.body}").id
        total[body, :3] += effect.force
        total[body, 3:] += effect.torque
    return total


def by_id(effects: Sequence[ExternalEffect]) -> dict[str, ExternalEffect]:
    return {effect.effect_id: effect for effect in effects}
