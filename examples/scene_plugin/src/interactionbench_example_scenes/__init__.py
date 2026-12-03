"""Two independent static scene plugins for a rectangular dance room.

Install with `python -m pip install ./examples/scene_plugin`. The distribution registers:

* physical scene `walled-room`: a floor material and four box walls around a
  `width_m` x `depth_m` room centred on the origin, plus optional cylindrical columns.
  Every wall and column is a collision proxy.
* visual scene `dance-studio`: background, a key light and two ceiling lights, a floor
  color, and the same walls drawn as visual-only boxes. It draws nothing that collides
  and hides the physical proxies by default because its own walls cover them.

The two never call each other. Select them separately in a setup's `scene` block and
combine either with any other provider, for example `walled-room` with the core visual
`file` provider for a community room GLB, or the core `flat-floor` with `dance-studio`.
"""

import math
from typing import Any

from interactionbench.api import InteractionBenchError, Point
from interactionbench.files import fields
from interactionbench.scenes import (
    Light,
    Material,
    PhysicalScene,
    Shape,
    StaticObject,
    VisualFloor,
    VisualScene,
    VisualShape,
)

ROOM_FIELDS = ("width_m", "depth_m", "wall_height_m", "wall_thickness_m")
ROOM_DEFAULTS = {"width_m": 8.0, "depth_m": 8.0, "wall_height_m": 3.0, "wall_thickness_m": 0.2}


def _positive(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise InteractionBenchError(f"{label} must be a finite number")
    if value <= 0:
        raise InteractionBenchError(f"{label} must be positive")
    return float(value)


def _room(settings: dict[str, Any]) -> dict[str, float]:
    return {name: _positive(settings.get(name, ROOM_DEFAULTS[name]), name) for name in ROOM_FIELDS}


def walls(room: dict[str, float]) -> list[tuple[str, Point, Point]]:
    """Wall ID, centre, and half extents of the four walls outside the room's floor area."""
    half_w, half_d = room["width_m"] / 2, room["depth_m"] / 2
    half_h, half_t = room["wall_height_m"] / 2, room["wall_thickness_m"] / 2
    return [
        ("wall_north", (0.0, half_d + half_t, half_h), (half_w + 2 * half_t, half_t, half_h)),
        ("wall_south", (0.0, -half_d - half_t, half_h), (half_w + 2 * half_t, half_t, half_h)),
        ("wall_east", (half_w + half_t, 0.0, half_h), (half_t, half_d, half_h)),
        ("wall_west", (-half_w - half_t, 0.0, half_h), (half_t, half_d, half_h)),
    ]


def _column(data: Any, index: int, wall_height: float) -> StaticObject:
    label = f"columns[{index}]"
    spec = fields(data, label, required=("id", "x_m", "y_m", "radius_m"), optional=("height_m",))
    height = _positive(spec.get("height_m", wall_height), f"{label}.height_m")
    position = (spec["x_m"], spec["y_m"], height / 2)
    shape = Shape("cylinder", radius=spec["radius_m"], half_length=height / 2)
    return StaticObject(spec["id"], shape, "wall", position)


def walled_room(settings: dict[str, Any], directory: Any) -> PhysicalScene:
    """`walled-room` settings: room size (`width_m`, `depth_m`, `wall_height_m`,
    `wall_thickness_m`), `floor_friction` (default 0.8), `wall_friction` (default 0.5),
    and `columns`, a list of `{id, x_m, y_m, radius_m, height_m}` cylinders.
    """
    fields(
        settings,
        "walled-room settings",
        required=(),
        optional=(*ROOM_FIELDS, "floor_friction", "wall_friction", "columns"),
    )
    room = _room(settings)
    materials = {
        "floor": Material(settings.get("floor_friction", 0.8)),
        "wall": Material(settings.get("wall_friction", 0.5)),
    }
    objects = [
        StaticObject(name, Shape("box", half_extents=size), "wall", centre)
        for name, centre, size in walls(room)
    ]
    columns = settings.get("columns", [])
    if not isinstance(columns, list):
        raise InteractionBenchError("columns must be a list")
    for index, item in enumerate(columns):
        objects.append(_column(item, index, room["wall_height_m"]))
    return PhysicalScene(materials, "floor", tuple(objects))


def dance_studio(settings: dict[str, Any], directory: Any) -> VisualScene:
    """`dance-studio` settings: the room size fields of `walled-room`, `floor_color`,
    `wall_color`, `background_color`, `light_energy`, and `show_physical_proxies`.
    """
    fields(
        settings,
        "dance-studio settings",
        required=(),
        optional=(
            *ROOM_FIELDS,
            "floor_color",
            "wall_color",
            "background_color",
            "light_energy",
            "show_physical_proxies",
        ),
    )
    room = _room(settings)
    show = settings.get("show_physical_proxies", False)
    if type(show) is not bool:
        raise InteractionBenchError("show_physical_proxies must be true or false")
    energy = settings.get("light_energy", 1.0)
    wall_color = settings.get("wall_color", "#d8cbb8")
    ceiling = room["wall_height_m"] - 0.2
    warm = "#ffe8c8"
    lights = (
        Light("key", "directional", energy=energy, direction=(-0.4, 0.6, -0.7), shadows=True),
        Light("ceiling_a", "omni", warm, energy, position=(-1.5, 0.0, ceiling), range_m=8.0),
        Light("ceiling_b", "omni", warm, energy, position=(1.5, 0.0, ceiling), range_m=8.0),
    )
    shapes = tuple(
        VisualShape(name, Shape("box", half_extents=size), wall_color, centre)
        for name, centre, size in walls(room)
    )
    return VisualScene(
        background_color=settings.get("background_color", "#20242c"),
        ambient_color="#fff4e6",
        ambient_energy=0.5,
        lights=lights,
        floor=VisualFloor(color=settings.get("floor_color", "#9c6b3f"), size_m=(60.0, 60.0)),
        physical_proxies="shown" if show else "hidden",
        shapes=shapes,
    )
