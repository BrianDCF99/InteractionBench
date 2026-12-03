"""Static world assembly shared by every MuJoCo simulation.

`StaticWorld` adds the floor and a physical scene's static collision proxies to an
`MjSpec` before actors are attached. Without a physical scene it adds exactly the
historical floor (an infinite plane named `floor` with MuJoCo's default contact
parameters), so setups without `scene.physical` keep their numerical results.

With a physical scene:

* the floor plane at z = 0 takes the floor material;
* each static object becomes a jointless body `scene:<id>` welded to the world, holding
  one geom of the requested shape at the requested pose; contacts with it name that body,
  and floor contacts keep naming `world`;
* friction is `[sliding, torsional, rolling]` and the contact dimension is 3, 4, or 6
  depending on which coefficients are nonzero;
* every scene geom gets a priority above all actor geoms. MuJoCo then takes friction and
  contact dimension from the scene surface instead of the elementwise maximum, so the
  configured material defines every contact with the floor and static objects. Contact
  softness (`solref`, `solimp`) uses MuJoCo defaults.
"""

from collections.abc import Iterable
from typing import Any

from .scenes import Material, PhysicalScene, Shape

FLOOR = "floor"
STATIC_PREFIX = "scene:"


def _condim(material: Material) -> int:
    if material.rolling_friction > 0:
        return 6
    return 4 if material.torsional_friction > 0 else 3


def _contact(material: Material) -> dict[str, Any]:
    return {
        "friction": [
            material.sliding_friction,
            material.torsional_friction,
            material.rolling_friction,
        ],
        "condim": _condim(material),
    }


def _geometry(engine: Any, shape: Shape) -> dict[str, Any]:
    kinds = engine.mjtGeom
    if shape.kind == "box":
        assert shape.half_extents is not None
        return {"type": kinds.mjGEOM_BOX, "size": list(shape.half_extents)}
    if shape.kind == "sphere":
        return {"type": kinds.mjGEOM_SPHERE, "size": [shape.radius, 0.0, 0.0]}
    kind = kinds.mjGEOM_CAPSULE if shape.kind == "capsule" else kinds.mjGEOM_CYLINDER
    return {"type": kind, "size": [shape.radius, shape.half_length, 0.0]}


class StaticWorld:
    """The floor and the static collision proxies of one MuJoCo world.

    Create it on the scene spec before attaching actors, call `outrank()` with the
    compiled actor models before compiling the scene, and report `metadata()`.
    """

    def __init__(self, engine: Any, spec: Any, physical: PhysicalScene | None) -> None:
        self.physical = physical
        self._geoms: list[Any] = []
        self._priority: int | None = None
        plane = engine.mjtGeom.mjGEOM_PLANE
        if physical is None:
            spec.worldbody.add_geom(name=FLOOR, type=plane, size=[0, 0, 0.05])
            return
        floor = physical.materials[physical.floor_material]
        self._geoms.append(
            spec.worldbody.add_geom(name=FLOOR, type=plane, size=[0, 0, 0.05], **_contact(floor))
        )
        for item in physical.objects:
            name = f"{STATIC_PREFIX}{item.id}"
            body = spec.worldbody.add_body(
                name=name, pos=list(item.position), quat=list(item.orientation)
            )
            material = physical.materials[item.material]
            geom = body.add_geom(name=name, **_geometry(engine, item.shape), **_contact(material))
            self._geoms.append(geom)

    def outrank(self, actor_models: Iterable[Any]) -> None:
        """Give scene geoms priority over every geom of the compiled actor models."""
        if not self._geoms:
            return
        highest = max(
            (int(model.geom_priority.max()) for model in actor_models if model.ngeom > 0),
            default=0,
        )
        self._priority = highest + 1
        for geom in self._geoms:
            geom.priority = self._priority

    def metadata(self) -> dict[str, Any] | None:
        """How the physical scene was realized, or None for the historical floor."""
        if self.physical is None:
            return None
        return {
            "floor_geom": FLOOR,
            "floor_contact_body": "world",
            "static_bodies": [f"{STATIC_PREFIX}{item.id}" for item in self.physical.objects],
            "geom_priority": self._priority,
            "material_rule": "scene geoms outrank actor geoms; friction and condim from scene",
        }
