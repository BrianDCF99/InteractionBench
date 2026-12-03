"""Shared helpers for core tests: a one-joint model and scripted fake plugins."""

from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from interactionbench.api import ActorState, Joint, Model, SceneState
from interactionbench.files import write_json
from interactionbench.setup import SETUP_SCHEMA

HINGE_XML = """
<mujoco>
  <worldbody>
    <body name="link" pos="0 0 0.3">
      <joint name="hinge" axis="0 0 1" damping="0.2"/>
      <geom type="box" size="0.15 0.08 0.04" mass="0.4"/>
    </body>
  </worldbody>
  <actuator>
    <motor name="motor" joint="hinge" forcelimited="true" forcerange="-10 10"/>
  </actuator>
</mujoco>
"""

FAKE_CAPABILITIES = {
    "effort_receipts": "none",
    "contact_observation": "solver_step",
    "external_effects": "none",
}


def fake_model(path: Path, nq: int = 1) -> Model:
    return Model(path, "fake-model", nq, nq, (Joint("motor", 0, 0, None),), (), (0.0,) * nq)


def scene(tick: int, timestep_ns: int = 1000, actors: tuple[str, ...] = ("solo",)) -> SceneState:
    return SceneState(
        tick,
        tick * timestep_ns,
        {actor: ActorState((float(tick),), (0.0,), {}) for actor in actors},
        (),
    )


def fake_setup(
    root: Path, *, ticks: int = 10, sample_every: int = 2, actors: int = 1, **simulation: Any
) -> Path:
    """A setup selecting the `fake` simulation plugin and the `probe` controller."""
    (root / "robot.xml").write_text("<fake/>")
    names = ("solo",) if actors == 1 else tuple(f"actor{index}" for index in range(actors))
    path = root / "setup.json"
    write_json(
        path,
        {
            "schema": SETUP_SCHEMA,
            "actors": {name: {"model": "robot.xml"} for name in names},
            "controller": {"name": "probe"},
            "simulation": {
                "timestep_ns": 1000,
                "ticks": ticks,
                "sample_every": sample_every,
                "name": "fake",
                "settings": {},
                **simulation,
            },
        },
    )
    return path


def scripted_controller(
    command: Callable[[Any], Any], *, reset: Callable[[Any], None] | None = None
) -> Callable[[Any, Any], Any]:
    """A controller factory producing one-actor commands from the observation."""

    def factory(context: Any, settings: Any) -> Any:
        actor = context.actor_ids[0]
        return SimpleNamespace(
            period_ticks=1,
            step=lambda observation: {actor: {"motor": command(observation)}},
            reset=reset or (lambda state: None),
        )

    return factory


def install_fakes(
    monkeypatch: pytest.MonkeyPatch, simulation: Callable[..., Any], controller: Callable[..., Any]
) -> None:
    monkeypatch.setattr("interactionbench.execution.simulation_factory", lambda plugin: simulation)
    monkeypatch.setattr(
        "interactionbench.environment.controller_factory", lambda plugin: controller
    )
    monkeypatch.setattr(
        "interactionbench.execution.plugin_identity",
        lambda group, name: {"name": name, "builtin": False, "mocked": True},
    )
