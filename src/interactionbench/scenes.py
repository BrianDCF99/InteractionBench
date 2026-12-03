"""Static scenes: an independently selected physical part and visual part.

A static scene is the world around the actors that never moves during a trial. Its two
parts are selected, resolved, validated, hashed, and persisted independently:

* `PhysicalScene` (`interactionbench.physical_scene.v1`): the contact material of the
  floor and static collision geometry. Every object in it is a collision proxy. Only a
  simulation whose factory declares `physical_scene_shapes` receives it.
* `VisualScene` (`interactionbench.visual_scene.v1`): what a viewer draws: background,
  lights, floor appearance, visual-only primitives, and GLB or self-contained glTF room
  assets with license and attribution. Nothing in it collides, and no simulation sees it.

Coordinates are metres in one right-handed Z-up world frame, orientations are unit WXYZ
quaternions, and the floor is the plane z = 0 with normal +Z. Providers are installed
callables `provider(settings, directory)` registered under the entry-point groups
`interactionbench.physical_scenes` and `interactionbench.visual_scenes`. `directory` is
the setup's folder for a scene selected in the setup, or the bundle's folder for a scene
bundle selected at run time.

A scene bundle (`interactionbench.scene_bundle.v1`) is a folder of scene data with a
small manifest naming one provider per part. `choose_scene()` turns a setup and an
optional run-time choice (a bundle, `none`, or nothing) into the trial's effective
selection without changing the setup.

This module needs only the standard library; parsing, inspection, and export of saved
scenes never load a simulation engine or a viewer.
"""

import copy
import hashlib
import json
import math
import os
import re
import shutil
import ssl
import struct
import tempfile
import urllib.parse
import urllib.request
import zipfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Any

from .api import InteractionBenchError, Point, Quaternion
from .files import asset_path, fields, file_hash, json_text, read_json, write_json
from .setup import Plugin, SceneSelection, Setup, identifier, plugin_spec

PHYSICAL_SCENE_SCHEMA = "interactionbench.physical_scene.v1"
VISUAL_SCENE_SCHEMA = "interactionbench.visual_scene.v1"
SCENE_SCHEMA = "interactionbench.scene.v1"
BUNDLE_SCHEMA = "interactionbench.scene_bundle.v1"
# The manifest read when a bundle is given as a folder.
BUNDLE_FILE = "bundle.json"
# The run-time choice that selects no scene at all, whatever the setup selects.
NO_SCENE = "none"
# Pinned assets of selected bundles are fetched to <setup runs>/.scene-assets/<sha256>.
# Run IDs cannot start with a dot, so the cache never collides with an outcome.
ASSET_CACHE = ".scene-assets"
COORDINATES = "right_handed_z_up_metres"
SHAPE_KINDS = ("box", "sphere", "capsule", "cylinder")
LIGHT_KINDS = ("directional", "omni")
UP_AXES = ("y", "z")
PROXY_POLICIES = ("shown", "hidden")
ASSET_FORMATS = {".glb": "glb", ".gltf": "gltf"}
# Inside an outcome: scene/scene.json and scene/assets/<logical file>.
SCENE_DIRECTORY = "scene"
SCENE_FILE = "scene.json"
ASSET_DIRECTORY = "assets"
MAX_COORDINATE_M = 10_000.0
MAX_SIZE_M = 1_000.0
UNIT_TOLERANCE = 1e-6

_COLOR = re.compile(r"#[0-9a-fA-F]{6}")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_GLB_JSON_CHUNK = 0x4E4F534A
_ORIGIN = (0.0, 0.0, 0.0)
_IDENTITY = (1.0, 0.0, 0.0, 0.0)


# ---------------------------------------------------------------------------
# Field checks
# ---------------------------------------------------------------------------


def _number(
    value: Any,
    label: str,
    *,
    low: float | None = None,
    high: float | None = None,
    positive: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise InteractionBenchError(f"{label} must be a finite number")
    number = float(value)
    if positive and number <= 0:
        raise InteractionBenchError(f"{label} must be positive")
    if low is not None and number < low:
        raise InteractionBenchError(f"{label} must be at least {low:g}")
    if high is not None and number > high:
        raise InteractionBenchError(f"{label} must be at most {high:g}")
    return number


def _numbers(value: Any, width: int, label: str, **limits: Any) -> tuple[float, ...]:
    if not isinstance(value, list | tuple) or len(value) != width:
        raise InteractionBenchError(f"{label} must have {width} numbers")
    return tuple(_number(item, label, **limits) for item in value)


def _point(value: Any, label: str) -> Point:
    x, y, z = _numbers(value, 3, label, low=-MAX_COORDINATE_M, high=MAX_COORDINATE_M)
    return (x, y, z)


def _size(value: Any, label: str) -> Point:
    x, y, z = _numbers(value, 3, label, positive=True, high=MAX_SIZE_M)
    return (x, y, z)


def _orientation(value: Any, label: str) -> Quaternion:
    w, x, y, z = _numbers(value, 4, label)
    if abs(math.hypot(w, x, y, z) - 1.0) > UNIT_TOLERANCE:
        raise InteractionBenchError(f"{label} must be a unit WXYZ quaternion")
    return (w, x, y, z)


def _color(value: Any, label: str) -> str:
    if not isinstance(value, str) or _COLOR.fullmatch(value) is None:
        raise InteractionBenchError(f"{label} must be a #RRGGBB color")
    return value.lower()


def _text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > 4000:
        raise InteractionBenchError(f"{label} must be a nonempty string")
    return value


def _flag(value: Any, label: str) -> bool:
    if type(value) is not bool:
        raise InteractionBenchError(f"{label} must be true or false")
    return value


def _role(spec: Mapping[str, Any], label: str, collides: bool) -> None:
    """Physical items are collision proxies and visual items never collide; say so."""
    if "collision" in spec and spec["collision"] is not collides:
        kind = "a collision proxy" if collides else "visual only"
        expected = "true" if collides else "false"
        raise InteractionBenchError(f"{label}.collision must be {expected}: it is {kind}")


def _logical_file(value: Any, label: str) -> str:
    """A portable relative POSIX path of a scene asset, independent of any machine."""
    if not isinstance(value, str) or not value or len(value) > 240 or "\\" in value:
        raise InteractionBenchError(f"{label} must be a relative POSIX path")
    parts = value.split("/")
    if PurePosixPath(value).is_absolute() or any(part in ("", ".", "..") for part in parts):
        raise InteractionBenchError(f"{label} must stay inside the scene folder without '..'")
    if PurePosixPath(value).suffix.lower() not in ASSET_FORMATS:
        raise InteractionBenchError(f"{label} must be a .glb or .gltf file")
    return value


def _document_hash(document: Mapping[str, Any]) -> str:
    return hashlib.sha256(json_text(document).encode()).hexdigest()


def _list(value: Any, label: str) -> list[Any]:
    if not isinstance(value, list):
        raise InteractionBenchError(f"{label} must be a list")
    return value


# ---------------------------------------------------------------------------
# Shared geometry
# ---------------------------------------------------------------------------

_SHAPE_SIZES = {
    "box": ("half_extents",),
    "sphere": ("radius",),
    "capsule": ("radius", "half_length"),
    "cylinder": ("radius", "half_length"),
}


@dataclass(frozen=True)
class Shape:
    """A primitive in its own frame, centred on the origin.

    `box` takes three `half_extents`. `sphere` takes a `radius`. `capsule` and `cylinder`
    take a `radius` and a `half_length` along local +Z (a capsule's caps extend beyond it).
    """

    kind: str
    half_extents: Point | None = None
    radius: float | None = None
    half_length: float | None = None

    def __post_init__(self) -> None:
        if self.kind not in SHAPE_KINDS:
            raise InteractionBenchError(
                f"Shape kind must be one of {SHAPE_KINDS}, not {self.kind!r}"
            )
        needed = _SHAPE_SIZES[self.kind]
        for name in ("half_extents", "radius", "half_length"):
            present = getattr(self, name) is not None
            if present != (name in needed):
                verb = "needs" if name in needed else "does not take"
                raise InteractionBenchError(f"A {self.kind} shape {verb} {name}")
        if self.half_extents is not None:
            object.__setattr__(self, "half_extents", _size(self.half_extents, "half_extents"))
        for name in ("radius", "half_length"):
            value = getattr(self, name)
            if value is not None:
                checked = _number(value, f"{self.kind} {name}", positive=True, high=MAX_SIZE_M)
                object.__setattr__(self, name, checked)

    def document(self) -> dict[str, Any]:
        document: dict[str, Any] = {"kind": self.kind}
        if self.half_extents is not None:
            document["half_extents"] = list(self.half_extents)
        if self.radius is not None:
            document["radius"] = self.radius
        if self.half_length is not None:
            document["half_length"] = self.half_length
        return document


def parse_shape(data: Any, label: str) -> Shape:
    spec = fields(
        data, label, required=("kind",), optional=("half_extents", "radius", "half_length")
    )
    try:
        return Shape(
            spec["kind"], spec.get("half_extents"), spec.get("radius"), spec.get("half_length")
        )
    except InteractionBenchError as error:
        raise InteractionBenchError(f"{label}: {error}") from error


# ---------------------------------------------------------------------------
# Physical scene
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Material:
    """Contact material of a static surface.

    `sliding_friction` is the dimensionless Coulomb coefficient. `torsional_friction` and
    `rolling_friction` resist spinning and rolling (metres, as in MuJoCo); zero disables
    them.
    """

    sliding_friction: float
    torsional_friction: float = 0.0
    rolling_friction: float = 0.0

    def __post_init__(self) -> None:
        for name in ("sliding_friction", "torsional_friction", "rolling_friction"):
            value = _number(getattr(self, name), name, low=0.0, high=100.0)
            object.__setattr__(self, name, value)

    def document(self) -> dict[str, Any]:
        return {
            "sliding_friction": self.sliding_friction,
            "torsional_friction": self.torsional_friction,
            "rolling_friction": self.rolling_friction,
        }


@dataclass(frozen=True)
class StaticObject:
    """A static collision proxy: a shape placed in the world with a named material."""

    id: str
    shape: Shape
    material: str
    position: Point = _ORIGIN
    orientation: Quaternion = _IDENTITY

    def __post_init__(self) -> None:
        identifier(self.id, "static object ID")
        label = f"static object {self.id}"
        if not isinstance(self.shape, Shape):
            raise InteractionBenchError(f"{label} needs a Shape")
        identifier(self.material, f"{label} material")
        object.__setattr__(self, "position", _point(self.position, f"{label} position"))
        orientation = _orientation(self.orientation, f"{label} orientation")
        object.__setattr__(self, "orientation", orientation)

    def document(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "shape": self.shape.document(),
            "material": self.material,
            "position": list(self.position),
            "orientation": list(self.orientation),
            "collision": True,
        }


@dataclass(frozen=True)
class PhysicalScene:
    """Floor material and static collision geometry, in metres, right-handed and Z-up.

    The floor is the plane z = 0 with normal +Z and the material named `floor_material`.
    Every `objects` entry is a collision proxy realized by the simulation.
    """

    materials: Mapping[str, Material]
    floor_material: str
    objects: tuple[StaticObject, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.materials, Mapping) or not self.materials:
            raise InteractionBenchError("A physical scene needs at least one material")
        for name, material in self.materials.items():
            identifier(name, "material ID")
            if not isinstance(material, Material):
                raise InteractionBenchError(f"Material {name} must be a Material")
        object.__setattr__(self, "materials", MappingProxyType(dict(self.materials)))
        if self.floor_material not in self.materials:
            raise InteractionBenchError(f"Unknown floor material {self.floor_material!r}")
        objects = tuple(self.objects)
        seen: set[str] = set()
        for item in objects:
            if not isinstance(item, StaticObject):
                raise InteractionBenchError("Physical scene objects must be StaticObject")
            if item.id in seen:
                raise InteractionBenchError(f"Duplicate static object ID {item.id!r}")
            seen.add(item.id)
            if item.material not in self.materials:
                raise InteractionBenchError(
                    f"Static object {item.id} uses unknown material {item.material!r}"
                )
        object.__setattr__(self, "objects", objects)

    @property
    def shape_kinds(self) -> frozenset[str]:
        return frozenset(item.shape.kind for item in self.objects)

    def document(self) -> dict[str, Any]:
        materials = {name: self.materials[name].document() for name in sorted(self.materials)}
        return {
            "schema": PHYSICAL_SCENE_SCHEMA,
            "coordinates": COORDINATES,
            "materials": materials,
            "floor": {"material": self.floor_material, "collision": True},
            "objects": [item.document() for item in self.objects],
        }


def _material(data: Any, label: str) -> Material:
    spec = fields(
        data,
        label,
        required=("sliding_friction",),
        optional=("torsional_friction", "rolling_friction"),
    )
    try:
        return Material(
            spec["sliding_friction"],
            spec.get("torsional_friction", 0.0),
            spec.get("rolling_friction", 0.0),
        )
    except InteractionBenchError as error:
        raise InteractionBenchError(f"{label}: {error}") from error


def parse_physical_scene(document: Any) -> PhysicalScene:
    """Parse and validate an `interactionbench.physical_scene.v1` document."""
    spec = fields(
        document,
        "physical scene",
        required=("schema", "materials", "floor"),
        optional=("coordinates", "objects"),
    )
    if spec["schema"] != PHYSICAL_SCENE_SCHEMA:
        raise InteractionBenchError(f"Expected physical scene schema {PHYSICAL_SCENE_SCHEMA}")
    if spec.get("coordinates", COORDINATES) != COORDINATES:
        raise InteractionBenchError(f"Physical scene coordinates must be {COORDINATES}")
    if not isinstance(spec["materials"], dict):
        raise InteractionBenchError("materials must map material IDs to friction values")
    materials = {
        name: _material(value, f"materials.{name}") for name, value in spec["materials"].items()
    }
    floor = fields(spec["floor"], "floor", required=("material",), optional=("collision",))
    _role(floor, "floor", True)
    objects = []
    for index, item in enumerate(_list(spec.get("objects", []), "objects")):
        label = f"objects[{index}]"
        entry = fields(
            item,
            label,
            required=("id", "shape", "material"),
            optional=("position", "orientation", "collision"),
        )
        _role(entry, label, True)
        objects.append(
            StaticObject(
                entry["id"],
                parse_shape(entry["shape"], f"{label}.shape"),
                entry["material"],
                entry.get("position", _ORIGIN),
                entry.get("orientation", _IDENTITY),
            )
        )
    return PhysicalScene(materials, floor["material"], tuple(objects))


# ---------------------------------------------------------------------------
# Visual scene
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Light:
    """A `directional` light shining along `direction`, or an `omni` light at `position`."""

    id: str
    kind: str
    color: str = "#ffffff"
    energy: float = 1.0
    direction: Point | None = None
    position: Point | None = None
    range_m: float | None = None
    shadows: bool = False

    def __post_init__(self) -> None:
        identifier(self.id, "light ID")
        label = f"light {self.id}"
        if self.kind not in LIGHT_KINDS:
            raise InteractionBenchError(f"{label} kind must be one of {LIGHT_KINDS}")
        object.__setattr__(self, "color", _color(self.color, f"{label} color"))
        energy = _number(self.energy, f"{label} energy", low=0, high=100)
        object.__setattr__(self, "energy", energy)
        _flag(self.shadows, f"{label} shadows")
        if self.kind == "directional":
            if self.direction is None or self.position is not None or self.range_m is not None:
                raise InteractionBenchError(f"{label}: a directional light takes a direction only")
            direction = _point(self.direction, f"{label} direction")
            if math.hypot(*direction) < 1e-9:
                raise InteractionBenchError(f"{label} direction must be nonzero")
            object.__setattr__(self, "direction", direction)
        else:
            if self.position is None or self.range_m is None or self.direction is not None:
                raise InteractionBenchError(f"{label}: an omni light takes position and range_m")
            object.__setattr__(self, "position", _point(self.position, f"{label} position"))
            reach = _number(self.range_m, f"{label} range_m", positive=True, high=MAX_SIZE_M)
            object.__setattr__(self, "range_m", reach)

    def document(self) -> dict[str, Any]:
        document: dict[str, Any] = {
            "id": self.id,
            "kind": self.kind,
            "color": self.color,
            "energy": self.energy,
            "shadows": self.shadows,
        }
        if self.direction is not None:
            document["direction"] = list(self.direction)
        if self.position is not None:
            document["position"] = list(self.position)
            document["range_m"] = self.range_m
        return document


# The Godot viewer's built-in sun expressed in the Z-up world frame.
DEFAULT_SUN = Light("sun", "directional", direction=(-0.351, 0.513, -0.783))


@dataclass(frozen=True)
class VisualFloor:
    """Appearance of the floor plane z = 0. It is drawn only; collision is physical."""

    visible: bool = True
    color: str = "#344054"
    size_m: tuple[float, float] = (50.0, 50.0)

    def __post_init__(self) -> None:
        _flag(self.visible, "floor visible")
        object.__setattr__(self, "color", _color(self.color, "floor color"))
        width, depth = _numbers(self.size_m, 2, "floor size_m", positive=True, high=1e4)
        object.__setattr__(self, "size_m", (width, depth))

    def document(self) -> dict[str, Any]:
        return {
            "visible": self.visible,
            "color": self.color,
            "size_m": list(self.size_m),
            "collision": False,
        }


@dataclass(frozen=True)
class VisualShape:
    """A visual-only primitive, such as a painted wall or a column without a collider."""

    id: str
    shape: Shape
    color: str
    position: Point = _ORIGIN
    orientation: Quaternion = _IDENTITY

    def __post_init__(self) -> None:
        identifier(self.id, "visual shape ID")
        label = f"visual shape {self.id}"
        if not isinstance(self.shape, Shape):
            raise InteractionBenchError(f"{label} needs a Shape")
        object.__setattr__(self, "color", _color(self.color, f"{label} color"))
        object.__setattr__(self, "position", _point(self.position, f"{label} position"))
        orientation = _orientation(self.orientation, f"{label} orientation")
        object.__setattr__(self, "orientation", orientation)

    def document(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "shape": self.shape.document(),
            "color": self.color,
            "position": list(self.position),
            "orientation": list(self.orientation),
            "collision": False,
        }


@dataclass(frozen=True)
class VisualAsset:
    """A visual-only GLB or self-contained glTF placed in the Z-up world.

    `file` is the portable relative path the asset keeps inside saved outcomes and replay
    exports. `source` is the local file read during resolution; it is never recorded.
    `up_axis` names the asset's native up axis: `y` for standard glTF, `z` for assets
    authored Z-up. `position`, `orientation`, and `scale` place the asset's origin in the
    world after converting its native axes. `sha256` pins the exact bytes; `source_url`,
    `archive_sha256`, and `archive_member` describe a reproducible download.
    """

    id: str
    file: str
    source: Path
    license: str
    attribution: str
    up_axis: str = "y"
    position: Point = _ORIGIN
    orientation: Quaternion = _IDENTITY
    scale: Point = (1.0, 1.0, 1.0)
    sha256: str | None = None
    source_url: str | None = None
    archive_sha256: str | None = None
    archive_member: str | None = None

    def __post_init__(self) -> None:
        identifier(self.id, "visual asset ID")
        label = f"visual asset {self.id}"
        _logical_file(self.file, f"{label} file")
        if not isinstance(self.source, Path):
            raise InteractionBenchError(f"{label} source must be a Path")
        _text(self.license, f"{label} license")
        _text(self.attribution, f"{label} attribution")
        if self.up_axis not in UP_AXES:
            raise InteractionBenchError(f"{label} up_axis must be one of {UP_AXES}")
        object.__setattr__(self, "position", _point(self.position, f"{label} position"))
        orientation = _orientation(self.orientation, f"{label} orientation")
        object.__setattr__(self, "orientation", orientation)
        object.__setattr__(self, "scale", _size(self.scale, f"{label} scale"))
        for name in ("sha256", "archive_sha256"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not _SHA256.fullmatch(value)):
                raise InteractionBenchError(f"{label} {name} must be 64 lowercase hex digits")
        url = self.source_url
        if url is not None and (not isinstance(url, str) or not url.startswith("https://")):
            raise InteractionBenchError(f"{label} source_url must be an https:// URL")
        if self.archive_member is not None:
            _text(self.archive_member, f"{label} archive_member")
            if url is None or self.archive_sha256 is None:
                raise InteractionBenchError(
                    f"{label} archive_member needs a source_url and a pinned archive_sha256"
                )
        elif self.archive_sha256 is not None:
            raise InteractionBenchError(f"{label} archive_sha256 needs an archive_member")

    @property
    def format(self) -> str:
        return ASSET_FORMATS[PurePosixPath(self.file).suffix.lower()]

    def document(self) -> dict[str, Any]:
        if self.sha256 is None:
            raise InteractionBenchError(f"Visual asset {self.id} has not been hashed")
        document: dict[str, Any] = {
            "id": self.id,
            "file": self.file,
            "format": self.format,
            "sha256": self.sha256,
            "up_axis": self.up_axis,
            "position": list(self.position),
            "orientation": list(self.orientation),
            "scale": list(self.scale),
            "license": self.license,
            "attribution": self.attribution,
            "collision": False,
        }
        for name in ("source_url", "archive_sha256", "archive_member"):
            if getattr(self, name) is not None:
                document[name] = getattr(self, name)
        return document


@dataclass(frozen=True)
class VisualScene:
    """Background, lights, floor appearance, visual-only shapes, and room assets.

    `physical_proxies` tells a viewer whether to draw the selected physical scene's
    collision proxies (`shown`) or to rely on this scene's own geometry (`hidden`).
    Defaults match the Godot viewer's built-in world.
    """

    background_color: str = "#192234"
    ambient_color: str = "#c1d5f2"
    ambient_energy: float = 0.7
    lights: tuple[Light, ...] = (DEFAULT_SUN,)
    floor: VisualFloor = VisualFloor()
    physical_proxies: str = "shown"
    shapes: tuple[VisualShape, ...] = ()
    assets: tuple[VisualAsset, ...] = ()

    def __post_init__(self) -> None:
        background = _color(self.background_color, "background color")
        object.__setattr__(self, "background_color", background)
        object.__setattr__(self, "ambient_color", _color(self.ambient_color, "ambient color"))
        energy = _number(self.ambient_energy, "ambient energy", low=0, high=16)
        object.__setattr__(self, "ambient_energy", energy)
        if not isinstance(self.floor, VisualFloor):
            raise InteractionBenchError("The visual floor must be a VisualFloor")
        if self.physical_proxies not in PROXY_POLICIES:
            raise InteractionBenchError(f"physical_proxies must be one of {PROXY_POLICIES}")
        lights, shapes, assets = tuple(self.lights), tuple(self.shapes), tuple(self.assets)
        if any(not isinstance(item, Light) for item in lights):
            raise InteractionBenchError("Visual scene lights must be Light")
        if any(not isinstance(item, VisualShape) for item in shapes):
            raise InteractionBenchError("Visual scene shapes must be VisualShape")
        if any(not isinstance(item, VisualAsset) for item in assets):
            raise InteractionBenchError("Visual scene assets must be VisualAsset")
        item_ids = [shape.id for shape in shapes] + [asset.id for asset in assets]
        for kind, ids in (
            ("light", [item.id for item in lights]),
            ("visual item", item_ids),
            ("asset file", [item.file.casefold() for item in assets]),
        ):
            duplicates = sorted({value for value in ids if ids.count(value) > 1})
            if duplicates:
                raise InteractionBenchError(f"Duplicate {kind} {duplicates}")
        object.__setattr__(self, "lights", lights)
        object.__setattr__(self, "shapes", shapes)
        object.__setattr__(self, "assets", assets)

    def document(self) -> dict[str, Any]:
        return {
            "schema": VISUAL_SCENE_SCHEMA,
            "coordinates": COORDINATES,
            "background": {"color": self.background_color},
            "ambient_light": {"color": self.ambient_color, "energy": self.ambient_energy},
            "lights": [item.document() for item in self.lights],
            "floor": self.floor.document(),
            "physical_proxies": self.physical_proxies,
            "shapes": [item.document() for item in self.shapes],
            "assets": [item.document() for item in self.assets],
        }


_LIGHT_FIELDS = ("color", "energy", "direction", "position", "range_m", "shadows")
_ASSET_FIELDS = (
    "format",
    "sha256",
    "up_axis",
    "position",
    "orientation",
    "scale",
    "source_url",
    "archive_sha256",
    "archive_member",
    "collision",
)


def _light(item: Any, label: str) -> Light:
    return Light(**fields(item, label, required=("id", "kind"), optional=_LIGHT_FIELDS))


def _visual_asset(item: Any, label: str, root: Path) -> VisualAsset:
    entry = fields(
        item,
        label,
        required=("id", "file", "license", "attribution"),
        optional=_ASSET_FIELDS,
    )
    _role(entry, label, False)
    logical = _logical_file(entry["file"], f"{label}.file")
    expected = ASSET_FORMATS[PurePosixPath(logical).suffix.lower()]
    if entry.get("format", expected) != expected:
        raise InteractionBenchError(f"{label}.format must be {expected} for {logical}")
    return VisualAsset(
        entry["id"],
        logical,
        root / PurePosixPath(logical),
        entry["license"],
        entry["attribution"],
        entry.get("up_axis", "y"),
        entry.get("position", _ORIGIN),
        entry.get("orientation", _IDENTITY),
        entry.get("scale", (1.0, 1.0, 1.0)),
        entry.get("sha256"),
        entry.get("source_url"),
        entry.get("archive_sha256"),
        entry.get("archive_member"),
    )


def parse_visual_scene(document: Any, root: Path) -> VisualScene:
    """Parse an `interactionbench.visual_scene.v1` document whose asset files live in root.

    Asset files are located but not opened; resolution checks and hashes them.
    """
    spec = fields(
        document,
        "visual scene",
        required=("schema",),
        optional=(
            "coordinates",
            "background",
            "ambient_light",
            "lights",
            "floor",
            "physical_proxies",
            "shapes",
            "assets",
        ),
    )
    if spec["schema"] != VISUAL_SCENE_SCHEMA:
        raise InteractionBenchError(f"Expected visual scene schema {VISUAL_SCENE_SCHEMA}")
    if spec.get("coordinates", COORDINATES) != COORDINATES:
        raise InteractionBenchError(f"Visual scene coordinates must be {COORDINATES}")
    defaults = VisualScene()
    background = fields(spec.get("background", {}), "background", required=(), optional=("color",))
    ambient = fields(
        spec.get("ambient_light", {}), "ambient_light", required=(), optional=("color", "energy")
    )
    lights = defaults.lights
    if "lights" in spec:
        lights = tuple(
            _light(item, f"lights[{index}]")
            for index, item in enumerate(_list(spec["lights"], "lights"))
        )
    floor_spec = fields(
        spec.get("floor", {}),
        "floor",
        required=(),
        optional=("visible", "color", "size_m", "collision"),
    )
    _role(floor_spec, "floor", False)
    floor = VisualFloor(
        floor_spec.get("visible", True),
        floor_spec.get("color", defaults.floor.color),
        floor_spec.get("size_m", defaults.floor.size_m),
    )
    shapes = []
    for index, item in enumerate(_list(spec.get("shapes", []), "shapes")):
        label = f"shapes[{index}]"
        entry = fields(
            item,
            label,
            required=("id", "shape", "color"),
            optional=("position", "orientation", "collision"),
        )
        _role(entry, label, False)
        shapes.append(
            VisualShape(
                entry["id"],
                parse_shape(entry["shape"], f"{label}.shape"),
                entry["color"],
                entry.get("position", _ORIGIN),
                entry.get("orientation", _IDENTITY),
            )
        )
    assets = [
        _visual_asset(item, f"assets[{index}]", root)
        for index, item in enumerate(_list(spec.get("assets", []), "assets"))
    ]
    return VisualScene(
        background.get("color", defaults.background_color),
        ambient.get("color", defaults.ambient_color),
        ambient.get("energy", defaults.ambient_energy),
        lights,
        floor,
        spec.get("physical_proxies", defaults.physical_proxies),
        tuple(shapes),
        tuple(assets),
    )


# ---------------------------------------------------------------------------
# Asset files
# ---------------------------------------------------------------------------


def _container_json(path: Path, container: str) -> Any:
    with path.open("rb") as stream:
        if container == "gltf":
            return json.loads(stream.read())
        header = stream.read(20)
        if len(header) < 20:
            raise ValueError("truncated GLB header")
        magic, version, length, chunk_length, chunk_type = struct.unpack("<4sIIII", header)
        if magic != b"glTF" or version != 2:
            raise ValueError("not a glTF 2.0 binary container")
        if length != path.stat().st_size:
            raise ValueError(f"header length {length} differs from the file size")
        if chunk_type != _GLB_JSON_CHUNK or chunk_length > length - 20:
            raise ValueError("the first chunk is not JSON")
        return json.loads(stream.read(chunk_length))


def check_asset_container(path: Path, container: str) -> None:
    """Reject files that are not glTF 2.0 data or that reference files outside themselves.

    Only data is accepted: glTF carries no scripts, and every buffer and image must be
    embedded so that the hashed file is everything a viewer reads.
    """
    try:
        gltf = _container_json(path, container)
    except (OSError, ValueError, struct.error) as error:
        raise InteractionBenchError(
            f"Scene asset {path.name} is not a valid {container.upper()} file: {error}"
        ) from error
    asset = gltf.get("asset") if isinstance(gltf, dict) else None
    if not isinstance(asset, dict) or not str(asset.get("version", "")).startswith("2"):
        raise InteractionBenchError(f"Scene asset {path.name} is not glTF 2.0 data")
    for kind in ("buffers", "images"):
        items = gltf.get(kind, [])
        for item in items if isinstance(items, list) else []:
            uri = item.get("uri") if isinstance(item, dict) else None
            if uri is not None and not (isinstance(uri, str) and uri.startswith("data:")):
                raise InteractionBenchError(
                    f"Scene asset {path.name} references the external file {uri!r}; "
                    "package the room as one self-contained GLB"
                )


def _verify_source(asset: VisualAsset) -> str:
    source = asset.source
    label = f"Scene asset {asset.id} ({asset.file})"
    if not source.is_absolute():
        raise InteractionBenchError(f"{label}: providers must give an absolute source path")
    if source.is_symlink():
        raise InteractionBenchError(f"{label} is a symlink at {source}; copy the file instead")
    if not source.is_file():
        hint = (
            "Select its scene bundle with `--scene`, which fetches pinned assets "
            "automatically, or download it with `interactionbench fetch-scene-assets` on "
            "the visual scene file."
            if asset.source_url is not None
            else "Place the file there or correct the visual scene settings."
        )
        raise InteractionBenchError(f"{label} is missing: {source}. {hint}")
    digest = file_hash(source)
    if asset.sha256 is not None and digest != asset.sha256:
        raise InteractionBenchError(
            f"{label} at {source} has sha256 {digest}, but the scene pins {asset.sha256}: "
            "the file is corrupt or a different version. Remove it and fetch it again."
        )
    check_asset_container(source, asset.format)
    return digest


def _copy_verified(source: Path, target: Path, sha256: str) -> None:
    """Copy one file without overwriting, failing unless the copied bytes have `sha256`."""
    target.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    partial: Path | None = None
    try:
        with (
            source.open("rb") as stream,
            tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as pending,
        ):
            partial = Path(pending.name)
            for chunk in iter(lambda: stream.read(1 << 20), b""):
                digest.update(chunk)
                pending.write(chunk)
        if digest.hexdigest() != sha256:
            raise InteractionBenchError(
                f"Scene asset {source} no longer matches sha256 {sha256}; it changed after "
                "the scene was resolved"
            )
        try:
            os.link(partial, target)
        except FileExistsError as error:
            raise InteractionBenchError(f"Refusing to overwrite {target}") from error
    finally:
        if partial is not None:
            partial.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Resolution
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ScenePart:
    """One resolved part: its provider, its path-free canonical data, and their hash."""

    provider: Plugin
    distribution: Mapping[str, str] | None
    document: Mapping[str, Any]
    sha256: str

    def record(self) -> dict[str, Any]:
        return {
            "provider": {
                "name": self.provider.name,
                "settings": self.provider.settings,
                "distribution": dict(self.distribution) if self.distribution else None,
            },
            "sha256": self.sha256,
            "scene": dict(self.document),
        }


_NO_ORIGINS: Mapping[str, str] = MappingProxyType({})


@dataclass(frozen=True)
class ResolvedScene:
    """A setup's scene after discovery, validation, and hashing; resolved once per trial.

    `physical` and `visual` are the typed data (None keeps the default for that part).
    `assets` maps each asset's logical file to its verified local source and sha256.
    `asset_origins` says where each asset's bytes were read: `local` (beside its scene
    document), `cache` (an earlier verified download), or `fetched` (downloaded now).
    """

    physical: PhysicalScene | None
    visual: VisualScene | None
    physical_part: ScenePart | None
    visual_part: ScenePart | None
    assets: Mapping[str, tuple[Path, str]]
    asset_origins: Mapping[str, str] = field(default_factory=lambda: _NO_ORIGINS)

    def document(self) -> dict[str, Any]:
        return {
            "schema": SCENE_SCHEMA,
            "coordinates": COORDINATES,
            "physical": self.physical_part.record() if self.physical_part else None,
            "visual": self.visual_part.record() if self.visual_part else None,
        }

    def identity(self) -> dict[str, str | None]:
        """Logical identity: one hash per part, independent of paths and providers."""
        return {
            "physical_sha256": self.physical_part.sha256 if self.physical_part else None,
            "visual_sha256": self.visual_part.sha256 if self.visual_part else None,
        }


def _provide(part: str, plugin: Plugin, directory: Path) -> Any:
    from .plugins import scene_provider

    provider = scene_provider(part, plugin)
    settings = copy.deepcopy(plugin.settings)
    try:
        return provider(settings, directory)
    except InteractionBenchError as error:
        raise InteractionBenchError(f"{part} scene {plugin.name!r}: {error}") from error
    except (OSError, ValueError, TypeError, KeyError) as error:
        raise InteractionBenchError(
            f"{part} scene provider {plugin.name!r} failed: {type(error).__name__}: {error}"
        ) from error


@dataclass(frozen=True)
class AssetFetch:
    """Where missing pinned assets are downloaded during resolution, and with what.

    `cache` holds verified files named by their sha256. `opener(request, timeout)`
    defaults to `https_open`, which verifies TLS with the system trust store.
    """

    cache: Path
    opener: Callable[..., Any] | None = None


def _locate(asset: VisualAsset, fetch: AssetFetch | None) -> tuple[VisualAsset, str]:
    """The asset to verify and where its bytes come from: `local`, `cache`, or `fetched`.

    A file beside the scene document always wins and is verified as it is: a corrupt
    local file is refused, never replaced by a download. Only a missing asset with a
    pinned https source is looked up in, or downloaded to, the cache.
    """
    source = asset.source
    if fetch is None or asset.source_url is None or source.exists() or source.is_symlink():
        return asset, "local"
    if asset.sha256 is None:
        raise InteractionBenchError(
            f"Scene asset {asset.id} ({asset.file}) is missing and has a source_url but no "
            "pinned sha256, so it cannot be fetched automatically"
        )
    suffix = PurePosixPath(asset.file).suffix.lower()
    cached = replace(asset, source=fetch.cache.absolute() / f"{asset.sha256}{suffix}")
    if cached.source.exists() or cached.source.is_symlink():
        # Re-verified by the caller; a corrupt cache entry is refused, not overwritten.
        return cached, "cache"
    opener = fetch.opener if fetch.opener is not None else https_open
    try:
        _download(cached, cached.source, opener)
    except FileExistsError:
        # Another trial finished the same download first; its file is verified next.
        return cached, "cache"
    return cached, "fetched"


def resolve_scene(
    selection: SceneSelection | None,
    directory: Path,
    *,
    fetch: AssetFetch | None = None,
    check_physical: Callable[[PhysicalScene | None], None] | None = None,
) -> ResolvedScene | None:
    """Discover, call, validate, and hash the selected scene parts. None keeps defaults.

    Providers receive `directory`. Every asset is checked and hashed here, before any
    simulation is built, so a missing or corrupt file fails preparation with an
    actionable message. With `fetch`, a missing asset that pins its https source and
    sha256 is taken from, or downloaded into, `fetch.cache`; its logical `file`, and so
    the scene's identity, stays the same. `check_physical` receives the physical part
    (or None) before the visual part is resolved, so an unsupported physical scene fails
    before any asset is downloaded.
    """
    if selection is None:
        return None
    from .plugins import SCENE_GROUPS, plugin_distribution

    physical: PhysicalScene | None = None
    visual: VisualScene | None = None
    physical_part: ScenePart | None = None
    visual_part: ScenePart | None = None
    assets: dict[str, tuple[Path, str]] = {}
    origins: dict[str, str] = {}
    if selection.physical is not None:
        plugin = selection.physical
        provided = _provide("physical", plugin, directory)
        if not isinstance(provided, PhysicalScene):
            raise InteractionBenchError(
                f"Physical scene provider {plugin.name!r} must return a PhysicalScene"
            )
        physical = provided
        document = physical.document()
        distribution = plugin_distribution(SCENE_GROUPS["physical"], plugin.name)
        physical_part = ScenePart(plugin, distribution, document, _document_hash(document))
    if check_physical is not None:
        check_physical(physical)
    if selection.visual is not None:
        plugin = selection.visual
        provided = _provide("visual", plugin, directory)
        if not isinstance(provided, VisualScene):
            raise InteractionBenchError(
                f"Visual scene provider {plugin.name!r} must return a VisualScene"
            )
        hashed = []
        for asset in provided.assets:
            located, origin = _locate(asset, fetch)
            digest = _verify_source(located)
            assets[asset.file] = (located.source, digest)
            origins[asset.file] = origin
            hashed.append(replace(asset, sha256=digest))
        visual = replace(provided, assets=tuple(hashed))
        document = visual.document()
        distribution = plugin_distribution(SCENE_GROUPS["visual"], plugin.name)
        visual_part = ScenePart(plugin, distribution, document, _document_hash(document))
    return ResolvedScene(
        physical,
        visual,
        physical_part,
        visual_part,
        MappingProxyType(assets),
        MappingProxyType(origins),
    )


# ---------------------------------------------------------------------------
# Scene bundles and the run-time choice
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SceneBundle:
    """A folder of scene data and its manifest, which names one provider per part.

    Providers are called with the bundle's folder, so the core `file` providers read
    documents and assets inside it. A bundle names no controller, retargeter, model,
    motion, or simulation. `sha256` is the hash of the manifest's canonical JSON.
    """

    manifest: Path
    name: str
    document: Mapping[str, Any]
    sha256: str
    selection: SceneSelection

    @property
    def root(self) -> Path:
        return self.manifest.parent

    def record(self) -> dict[str, Any]:
        """The path-free description saved with a trial."""
        return {
            "schema": BUNDLE_SCHEMA,
            "name": self.name,
            "manifest_sha256": self.sha256,
            "manifest": copy.deepcopy(dict(self.document)),
        }


def load_scene_bundle(path: Path) -> SceneBundle:
    """Read a bundle given as its folder (holding `bundle.json`) or as a manifest file."""
    path = Path(path)
    if path.is_dir():
        manifest = path / BUNDLE_FILE
        if not manifest.is_file():
            raise InteractionBenchError(
                f"{path} is not a scene bundle: it has no {BUNDLE_FILE} manifest"
            )
    elif path.is_file():
        manifest = path
    else:
        raise InteractionBenchError(f"Scene bundle does not exist: {path}")
    manifest = manifest.resolve()
    data = read_json(manifest)
    if not isinstance(data, dict) or data.get("schema") != BUNDLE_SCHEMA:
        raise InteractionBenchError(
            f"{manifest} is not a scene bundle manifest; expected schema {BUNDLE_SCHEMA}"
        )
    spec = fields(
        data,
        "scene bundle",
        required=("schema", "name"),
        optional=("description", "physical", "visual"),
    )
    name = identifier(spec["name"], "scene bundle name")
    if "description" in spec:
        _text(spec["description"], "scene bundle description")
    if "physical" not in spec and "visual" not in spec:
        raise InteractionBenchError(
            f"Scene bundle {name} must select a physical part, a visual part, or both; "
            f"use --scene {NO_SCENE} to run without a scene"
        )
    selection = SceneSelection(
        plugin_spec(spec["physical"], "bundle physical") if "physical" in spec else None,
        plugin_spec(spec["visual"], "bundle visual") if "visual" in spec else None,
    )
    document = copy.deepcopy(spec)
    return SceneBundle(manifest, name, document, _document_hash(document), selection)


# A run-time scene choice: None keeps the setup's own selection, NO_SCENE ("none")
# selects no scene, and any path selects a scene bundle.
type SceneOverride = str | os.PathLike[str] | None


@dataclass(frozen=True)
class SceneChoice:
    """The scene selection a trial actually uses, and where it came from.

    `origin` is `setup` (the setup's own `scene` block, or none), `none` (no scene by
    run-time choice), or `bundle` (a run-time bundle that replaces the setup's whole
    `scene` block). `root` is the folder providers receive. The setup is never changed:
    actor, input, and plugin paths still resolve against the setup's folder.
    """

    origin: str
    selection: SceneSelection | None
    root: Path
    setup_scene: Any = None
    bundle: SceneBundle | None = None
    fetch: AssetFetch | None = None

    def resolve(
        self, check_physical: Callable[[PhysicalScene | None], None] | None = None
    ) -> ResolvedScene | None:
        """Resolve the chosen parts from `root`, fetching a bundle's pinned assets."""
        return resolve_scene(
            self.selection, self.root, fetch=self.fetch, check_physical=check_physical
        )

    def record(self) -> dict[str, Any] | None:
        """The path-free override record for the manifest; None for the setup's own."""
        if self.origin == "setup":
            return None
        return {
            "origin": self.origin,
            "setup_scene": copy.deepcopy(self.setup_scene),
            "bundle": self.bundle.record() if self.bundle is not None else None,
        }

    def receipt(self, scene: ResolvedScene | None) -> dict[str, Any] | None:
        """What was selected and used, for the local attempt receipt."""
        if self.origin == "setup":
            return None
        receipt: dict[str, Any] = {"origin": self.origin}
        if self.bundle is not None:
            receipt.update(
                path=str(self.bundle.manifest),
                name=self.bundle.name,
                manifest_sha256=self.bundle.sha256,
            )
        if scene is not None:
            receipt.update(scene.identity())
            receipt["assets"] = {
                logical: {"sha256": digest, "origin": scene.asset_origins.get(logical, "local")}
                for logical, (_, digest) in sorted(scene.assets.items())
            }
        return receipt


def requested_scene(scene: SceneOverride) -> dict[str, Any] | None:
    """The run-time choice as given, recorded before it is read or validated."""
    if scene is None:
        return None
    if isinstance(scene, str) and scene == NO_SCENE:
        return {"origin": NO_SCENE}
    return {"origin": "bundle", "path": str(Path(scene).absolute())}


def choose_scene(setup: Setup, scene: SceneOverride = None) -> SceneChoice:
    """The effective scene selection of a trial of `setup`.

    * None: the setup's own `scene` block exactly as before (None when it has none).
    * "none": no scene, even if the setup selects one.
    * a path (a folder with `bundle.json`, or a manifest file): that scene bundle, which
      replaces the setup's whole `scene` block. Missing assets that pin an https source
      and sha256 are fetched into `<setup runs>/.scene-assets/`; the bundle folder is
      only read.
    """
    raw = copy.deepcopy(setup.raw.get("scene"))
    if scene is None:
        return SceneChoice("setup", setup.scene, setup.file.parent, raw)
    if isinstance(scene, str) and scene == NO_SCENE:
        return SceneChoice(NO_SCENE, None, setup.file.parent, raw)
    bundle = load_scene_bundle(Path(scene))
    fetch = AssetFetch(setup.runs / ASSET_CACHE)
    return SceneChoice("bundle", bundle.selection, bundle.root, raw, bundle, fetch)


def require_physical_support(factory: Any, simulation: str, physical: PhysicalScene | None) -> None:
    """Fail before construction unless the simulation realizes every static shape.

    A factory opts in with `physical_scene_shapes`, the shape kinds it turns into
    collision geometry. Collisions are never dropped silently.
    """
    if physical is None:
        return
    declared = getattr(factory, "physical_scene_shapes", None)
    if declared is None:
        raise InteractionBenchError(
            f"Simulation {simulation!r} does not realize physical scenes. Remove "
            "scene.physical to keep its own floor, or select a simulation that declares "
            "physical_scene_shapes, such as the built-in mujoco, codance-mujoco, or "
            "interaction-graph-salsa."
        )
    valid = isinstance(declared, tuple | list | set | frozenset)
    if not valid or not set(declared) <= set(SHAPE_KINDS):
        raise InteractionBenchError(
            f"Simulation {simulation!r} declares invalid physical_scene_shapes {declared!r}"
        )
    unsupported = [item.id for item in physical.objects if item.shape.kind not in declared]
    if unsupported:
        kinds = sorted(physical.shape_kinds - set(declared))
        raise InteractionBenchError(
            f"Simulation {simulation!r} cannot realize static {', '.join(kinds)} shapes "
            f"(it supports {', '.join(sorted(declared))}); objects {unsupported} would lose "
            "their collisions. Change those shapes or select another simulation."
        )


# ---------------------------------------------------------------------------
# Persistence in outcomes and replay exports
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SavedScene:
    """A verified scene document and the folder holding its asset files, if any."""

    document: Mapping[str, Any]
    assets: Path | None

    def identity(self) -> dict[str, str | None]:
        result: dict[str, str | None] = {}
        for part in ("physical", "visual"):
            record = self.document[part]
            result[f"{part}_sha256"] = record["sha256"] if record is not None else None
        return result

    def asset_files(self) -> list[tuple[str, str]]:
        visual = self.document["visual"]
        if visual is None:
            return []
        return [(item["file"], item["sha256"]) for item in visual["scene"]["assets"]]


def persist_scene(scene: ResolvedScene, directory: Path) -> dict[str, Any]:
    """Copy the resolved scene into an outcome directory; return its manifest record.

    Writes `scene/scene.json` and `scene/assets/<file>` for every visual asset. Copies
    are verified against the hashes taken at resolution; source files are only read.
    """
    root = directory / SCENE_DIRECTORY
    root.mkdir()
    for logical, (source, digest) in sorted(scene.assets.items()):
        _copy_verified(source, root / ASSET_DIRECTORY / PurePosixPath(logical), digest)
    write_json(root / SCENE_FILE, scene.document())
    return {
        "schema": SCENE_SCHEMA,
        "path": f"{SCENE_DIRECTORY}/{SCENE_FILE}",
        "document_sha256": file_hash(root / SCENE_FILE),
        **scene.identity(),
        "assets": {logical: digest for logical, (_, digest) in sorted(scene.assets.items())},
    }


def check_scene_document(document: Any, assets: Path) -> SavedScene:
    """Validate a saved scene document and every asset file it names below `assets`.

    Each part's data is parsed again with the rules used at resolution and must reproduce
    its recorded hash; every asset file must exist with its recorded sha256.
    """
    spec = fields(
        document, "scene document", required=("schema", "coordinates", "physical", "visual")
    )
    if spec["schema"] != SCENE_SCHEMA or spec["coordinates"] != COORDINATES:
        raise InteractionBenchError(f"Unsupported scene document; expected {SCENE_SCHEMA}")
    for part in ("physical", "visual"):
        record = spec[part]
        if record is None:
            continue
        entry = fields(record, f"scene {part}", required=("provider", "sha256", "scene"))
        provider = ("name", "settings", "distribution")
        fields(entry["provider"], f"scene {part} provider", required=provider)
        data = entry["scene"]
        canonical = (
            parse_physical_scene(data).document()
            if part == "physical"
            else parse_visual_scene(data, assets).document()
        )
        if json_text(canonical) != json_text(data) or _document_hash(canonical) != entry["sha256"]:
            raise InteractionBenchError(f"The saved {part} scene does not match its recorded hash")
    saved = SavedScene(spec, None)
    files = saved.asset_files()
    for logical, digest in files:
        path = assets / PurePosixPath(logical)
        if not path.is_file() or path.is_symlink():
            raise InteractionBenchError(f"Scene asset file is missing: {path}")
        if file_hash(path) != digest:
            raise InteractionBenchError(f"Scene asset file is corrupt (sha256 mismatch): {path}")
    return SavedScene(spec, assets if files else None)


def read_saved_scene(directory: Path, manifest: Mapping[str, Any]) -> SavedScene | None:
    """The verified scene saved with an outcome, or None for an outcome without one."""
    entry = manifest.get("scene")
    if entry is None:
        return None
    if not isinstance(entry, Mapping) or entry.get("schema") != SCENE_SCHEMA:
        raise InteractionBenchError("Unsupported scene record in the outcome manifest")
    path = directory / SCENE_DIRECTORY / SCENE_FILE
    if not path.is_file():
        raise InteractionBenchError(f"The outcome's scene file is missing: {path}")
    if file_hash(path) != entry.get("document_sha256"):
        raise InteractionBenchError(f"The outcome's scene file was modified: {path}")
    saved = check_scene_document(read_json(path), path.parent / ASSET_DIRECTORY)
    recorded = {key: entry.get(key) for key in ("physical_sha256", "visual_sha256")}
    if saved.identity() != recorded:
        raise InteractionBenchError("The outcome's scene file differs from its manifest identity")
    return saved


def export_scene_assets(saved: SavedScene, destination: Path) -> None:
    """Copy a saved scene's verified assets into a new directory."""
    if saved.assets is None:
        raise InteractionBenchError("This scene has no asset files to export")
    destination.mkdir(parents=True)
    for logical, digest in saved.asset_files():
        source = saved.assets / PurePosixPath(logical)
        _copy_verified(source, destination / PurePosixPath(logical), digest)


# ---------------------------------------------------------------------------
# Pinned downloads
# ---------------------------------------------------------------------------


def https_context() -> ssl.SSLContext:
    """A TLS client context that verifies servers with the operating system's trust store.

    Python's default context reads OpenSSL's CA file, which a python.org macOS install
    leaves empty, so downloads fail there although the system trusts the server. The
    `truststore` package verifies certificates with the platform verifier instead (the
    Security framework on macOS, CryptoAPI on Windows, the system CA bundle on Linux).
    Hostname checking and certificate verification are always required.
    """
    try:
        import truststore
    except ImportError as error:
        raise InteractionBenchError(
            "Downloading scene assets needs the truststore package; reinstall interactionbench"
        ) from error
    context: ssl.SSLContext = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    if context.verify_mode != ssl.CERT_REQUIRED or not context.check_hostname:
        raise InteractionBenchError("The TLS context does not verify servers; refusing to fetch")
    return context


def https_open(request: urllib.request.Request, timeout: float) -> Any:
    """Open an https request, verifying the server with `https_context()`."""
    url = request.full_url
    if urllib.parse.urlsplit(url).scheme != "https":
        raise InteractionBenchError(f"Scene assets are fetched over https only: {url}")
    return urllib.request.urlopen(request, timeout=timeout, context=https_context())


def fetch_scene_assets(scene_file: Path, *, opener: Callable[..., Any] = https_open) -> list[Path]:
    """Download the missing assets of a visual scene file from their pinned sources.

    Each asset with a `source_url` needs a pinned `sha256` (and `archive_sha256` with an
    `archive_member` for a ZIP download). A file is written next to the scene file only
    after its hash matches; an existing file is checked, never overwritten. `opener`
    receives `(request, timeout)`; the default verifies TLS with the system trust store.
    """
    scene_file = scene_file.resolve()
    scene = parse_visual_scene(read_json(scene_file), scene_file.parent)
    fetched = []
    for asset in scene.assets:
        if fetch_asset(asset, opener):
            fetched.append(asset.source)
    return fetched


def fetch_asset(asset: VisualAsset, opener: Callable[..., Any] = https_open) -> bool:
    """Download one pinned asset to its `source` path if it is missing.

    Returns False when the asset has no `source_url` or the pinned file is already there.
    """
    if asset.source_url is None:
        return False
    if asset.sha256 is None:
        raise InteractionBenchError(f"Asset {asset.id} needs a pinned sha256 to be fetched")
    target = asset.source
    if target.exists() or target.is_symlink():
        if target.is_symlink() or file_hash(target) != asset.sha256:
            raise InteractionBenchError(
                f"{target} exists with different content than asset {asset.id} pins; "
                "move it away to download the pinned version"
            )
        return False
    _download(asset, target, opener)
    return True


def _extract(archive_file: Path, member: str, output: Path) -> None:
    with (
        zipfile.ZipFile(archive_file) as archive,
        archive.open(member) as stream,
        output.open("wb") as target,
    ):
        shutil.copyfileobj(stream, target)


def _download(asset: VisualAsset, target: Path, opener: Callable[..., Any]) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".fetch-") as staging:
        download = Path(staging) / "download"
        request = urllib.request.Request(
            str(asset.source_url), headers={"User-Agent": "interactionbench-scene-fetch"}
        )
        try:
            with opener(request, timeout=300) as response, download.open("wb") as output:
                shutil.copyfileobj(response, output)
        except OSError as error:
            raise InteractionBenchError(f"Cannot download {asset.source_url}: {error}") from error
        payload = download
        if asset.archive_member is not None:
            digest = file_hash(download)
            if digest != asset.archive_sha256:
                raise InteractionBenchError(
                    f"Archive for asset {asset.id} has sha256 {digest}, "
                    f"expected {asset.archive_sha256}"
                )
            payload = Path(staging) / "member"
            try:
                _extract(download, asset.archive_member, payload)
            except (KeyError, zipfile.BadZipFile) as error:
                raise InteractionBenchError(
                    f"Cannot extract {asset.archive_member} for asset {asset.id}: {error}"
                ) from error
        digest = file_hash(payload)
        if digest != asset.sha256:
            raise InteractionBenchError(
                f"Downloaded asset {asset.id} has sha256 {digest}, expected {asset.sha256}"
            )
        check_asset_container(payload, asset.format)
        os.link(payload, target)


# ---------------------------------------------------------------------------
# Built-in providers (registered as entry points by the core distribution)
# ---------------------------------------------------------------------------


def flat_floor(settings: dict[str, Any], directory: Path) -> PhysicalScene:
    """`flat-floor`: only the floor material; no static objects.

    Settings: `sliding_friction` (default 1.0), `torsional_friction` and
    `rolling_friction` (default 0.0).
    """
    fields(
        settings,
        "flat-floor settings",
        required=(),
        optional=("sliding_friction", "torsional_friction", "rolling_friction"),
    )
    material = Material(
        settings.get("sliding_friction", 1.0),
        settings.get("torsional_friction", 0.0),
        settings.get("rolling_friction", 0.0),
    )
    return PhysicalScene({"floor": material}, "floor")


def physical_file(settings: dict[str, Any], directory: Path) -> PhysicalScene:
    """`file`: a physical scene document. Settings: `file`, relative to the setup's folder,
    or to the bundle's folder for a scene bundle."""
    fields(settings, "physical file settings", required=("file",))
    return parse_physical_scene(read_json(asset_path(directory, settings["file"], "file")))


def visual_file(settings: dict[str, Any], directory: Path) -> VisualScene:
    """`file`: a visual scene document; its asset paths are relative to that document."""
    fields(settings, "visual file settings", required=("file",))
    path = asset_path(directory, settings["file"], "file")
    return parse_visual_scene(read_json(path), path.parent)
