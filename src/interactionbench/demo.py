"""Generate a small paired experiment from analytic motion."""

from pathlib import Path

from .config import EXPERIMENT_SCHEMA
from .files import directory_hash, write_json
from .reference import REFERENCE_SCHEMA

_ROBOT = """<mujoco model="bench-arm">
  <worldbody>
    <body name="pedestal" pos="0 0 0.45">
      <geom name="stand" type="cylinder" size="0.12 0.45" rgba="0.25 0.31 0.42 1"/>
      <body name="arm" pos="0 0 0.43">
        <joint name="shoulder" type="hinge" axis="0 1 0" damping="0.2"/>
        <geom name="bar" type="capsule" fromto="0 0 0 0 0 0.54"
              size="0.055" mass="0.7" rgba="0.15 0.53 0.79 1"/>
        <body name="tip" pos="0 0 0.54">
          <geom name="end" type="sphere" size="0.075" mass="0.15"
                rgba="0.96 0.65 0.24 1"/>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="drive" joint="shoulder" ctrllimited="true" ctrlrange="-10 10"/>
  </actuator>
</mujoco>
"""


def make_demo(path: Path) -> Path:
    path = path.resolve()
    path.mkdir(parents=True)
    robot = path / "robot" / "arm.xml"
    robot.parent.mkdir()
    robot.write_text(_ROBOT, encoding="utf-8")
    fingerprint = directory_hash(robot)
    targets = {
        "left": [[0.0], [0.65], [0.0], [-0.35], [0.0]],
        "right": [[0.0], [-0.65], [0.0], [0.35], [0.0]],
    }
    write_json(
        path / "reference.json",
        {
            "schema": REFERENCE_SCHEMA,
            "times_ns": [0, 500_000_000, 1_000_000_000, 1_500_000_000, 2_000_000_000],
            "actors": {
                actor: {
                    "model_sha256": fingerprint,
                    "qpos": poses,
                    "qvel": [[0.0] for _ in poses],
                }
                for actor, poses in targets.items()
            },
        },
    )
    experiment = {
        "schema": EXPERIMENT_SCHEMA,
        "actors": {
            "left": {"model": "robot/arm.xml", "translation": [-0.72, 0, 0]},
            "right": {"model": "robot/arm.xml", "translation": [0.72, 0, 0]},
        },
        "reference": "reference.json",
        "controller": {"name": "pd", "settings": {"kp": 27, "kd": 3, "period_ticks": 3}},
        "simulation": {"timestep_ns": 2_000_000, "ticks": 1_000, "sample_every": 10},
    }
    write_json(path / "track.json", experiment)
    experiment["controller"] = {"name": "zero"}
    write_json(path / "zero.json", experiment)
    return path / "track.json"
