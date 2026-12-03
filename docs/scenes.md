# Static scenes

A static scene is the world around the actors that never moves during a trial: the floor, walls and other fixed collision geometry, and what a viewer draws around them. It has two parts that are selected, configured, resolved, hashed, and saved independently:

| Part | Schema | Entry-point group | Who uses it |
| --- | --- | --- | --- |
| Physical | `interactionbench.physical_scene.v1` | `interactionbench.physical_scenes` | Simulations that declare support (built-in MuJoCo, CoDance MuJoCo, Salsa PyBullet) |
| Visual | `interactionbench.visual_scene.v1` | `interactionbench.visual_scenes` | Viewers (the Godot project), for live streams and replays |

The physical part holds the floor's contact material and static collision proxies. Every object in it collides. The visual part holds the background, lights, floor appearance, visual-only shapes, and room assets. Nothing in it collides, and no simulation receives it, so swapping the visual part leaves every simulated number unchanged. A physical floor can be held constant while the visual room changes, and the reverse.

Scenes are independent of controllers and retargeters. Controller and retargeter plugins receive nothing about the scene, and a scene never changes actor models, source data, references, or the controller selection. Scene *effects* such as springs, grasps, imposed forces, or replay mechanics are not part of a static scene; they stay with the simulation that owns them.

## Select a scene in a setup

Add an optional `scene` block to a [setup](setups.md). Either part can be omitted:

```json
"scene": {
  "physical": {"name": "walled-room", "settings": {"width_m": 8, "depth_m": 6, "floor_friction": 0.7}},
  "visual": {"name": "file", "settings": {"file": "rooms/ballroom/visual.json"}}
}
```

| Selection | Simulation | Viewer |
| --- | --- | --- |
| No `scene` block | Its own historical floor, unchanged | The built-in world, unchanged |
| `physical` only | The selected floor material and collision proxies | The built-in world plus the collision proxies |
| `visual` only | Its own historical floor, unchanged | The selected visual scene |
| Both | The selected physical scene | The selected visual scene; proxies are drawn unless it hides them |

A setup without a `scene` block produces the same manifest, intervals, timing, replay file, and viewer world as before scenes existed.

## Run any setup in a scene bundle

To try a setup in another scene, choose the scene when you run it. The setup file is not edited, copied, or rebased:

```sh
interactionbench run SETUP --scene examples/industrial_outpost
interactionbench run SETUP --scene examples/industrial_outpost/visual-only.bundle.json
interactionbench run SETUP --scene none
```

| `--scene` | Scene of the trial |
| --- | --- |
| Omitted | The setup's own `scene` block, or none, exactly as before |
| `none` | No scene: the simulation's own floor and the viewer's built-in world, even if the setup selects a scene |
| A folder | The bundle described by its `bundle.json` |
| A `.json` file | The bundle described by that manifest, for variants kept beside `bundle.json` |

A bundle replaces the setup's whole `scene` block for that trial; a part the bundle omits keeps its default, not the setup's selection. Write `./none` for a bundle folder that is literally named `none`.

A scene bundle is a folder of scene data with a small manifest that names one provider per part:

```json
{
  "schema": "interactionbench.scene_bundle.v1",
  "name": "industrial_outpost",
  "description": "Optional text",
  "physical": {"name": "file", "settings": {"file": "building-proxy.json"}},
  "visual": {"name": "file", "settings": {"file": "visual.json"}}
}
```

`name` is a short identifier used in records. At least one of `physical` and `visual` is required. Any installed provider can be named, for example `{"name": "flat-floor", "settings": {"sliding_friction": 0.8}}`. Providers receive the bundle's folder, so `file` settings and visual asset files resolve inside the bundle. A bundle names no controller, retargeter, model, motion, or simulation, and choosing one changes none of them: actors, source, reference, plugin settings, and the outcome folder still resolve against the setup's folder.

Visual assets that are missing from the bundle but pin an https `source_url` and `sha256` are downloaded automatically, as described in [download pinned assets](#download-pinned-assets), into `<setup runs folder>/.scene-assets/<sha256>.glb` (or `.gltf`). Later runs of any setup with the same runs folder reuse the cached file after checking its hash again. The bundle folder itself is only read, so it can be read-only or installed with a package. A file present in the bundle is always used as it is; a file with the wrong hash, in the bundle or the cache, fails preparation and is never overwritten. Where the bytes came from does not change the scene's identity.

`interactionbench check-scene SETUP [--scene BUNDLE|none]` chooses and resolves the scene exactly as `run` would, fetching a bundle's missing assets into the same cache, checks that the setup's simulation can realize the physical part, and prints the origin, the bundle record, the identity, and the resolved document without starting a simulation. From Python, `prepare(setup, scene=...)` and `run_attempt(setup, run_id, scene=...)` take the same choice: None, the string `"none"`, or a path.

The [Great Drawing Room](../examples/great_drawing_room/README.md) and the [Industrial Outpost](../examples/industrial_outpost/README.md) are complete bundles.

## Units and frames

All scene data uses one convention: metres, a right-handed world frame with +Z up, and unit WXYZ quaternions, the same frame as saved body poses. The floor is the plane z = 0 with normal +Z. A placed item's `position` is its centre (or, for an asset, its origin) and its `orientation` rotates its own axes into the world.

Shapes are centred on their own origin:

| `kind` | Size fields | Notes |
| --- | --- | --- |
| `box` | `half_extents`: three positive numbers | Half the side lengths along local X, Y, Z |
| `sphere` | `radius` | |
| `capsule` | `radius`, `half_length` | Axis along local +Z; the caps extend `radius` beyond `half_length` |
| `cylinder` | `radius`, `half_length` | Axis along local +Z |

Validation rejects non-finite or boolean numbers, non-positive sizes, sizes above 1,000 m, coordinates beyond 10,000 m, non-unit quaternions, duplicate IDs, unknown material references, unknown fields, unknown shape kinds, and documents with another coordinate convention. IDs are short identifiers (`[A-Za-z0-9][A-Za-z0-9_-]*`, at most 64 characters).

## Physical scene document

```json
{
  "schema": "interactionbench.physical_scene.v1",
  "materials": {
    "parquet": {"sliding_friction": 0.7},
    "plaster": {"sliding_friction": 0.5, "torsional_friction": 0.0, "rolling_friction": 0.0}
  },
  "floor": {"material": "parquet"},
  "objects": [
    {"id": "wall_north", "shape": {"kind": "box", "half_extents": [4.2, 0.1, 1.5]},
     "material": "plaster", "position": [0, 3.1, 1.5], "orientation": [1, 0, 0, 0]}
  ]
}
```

`sliding_friction` is the dimensionless Coulomb coefficient. `torsional_friction` and `rolling_friction` resist spinning and rolling (metres, as in MuJoCo); zero disables them. Every object is a collision proxy; the resolved document marks each one `"collision": true`. A visually detailed room is represented physically by the simple proxies you list here, so an ornate mesh never implies a collider.

## Visual scene document

```json
{
  "schema": "interactionbench.visual_scene.v1",
  "background": {"color": "#20242c"},
  "ambient_light": {"color": "#fff4e6", "energy": 0.5},
  "lights": [
    {"id": "key", "kind": "directional", "direction": [-0.4, 0.6, -0.7], "energy": 1.0, "shadows": true},
    {"id": "lamp", "kind": "omni", "position": [0, 0, 2.8], "range_m": 8, "color": "#ffe8c8"}
  ],
  "floor": {"visible": true, "color": "#9c6b3f", "size_m": [40, 40]},
  "physical_proxies": "hidden",
  "shapes": [
    {"id": "rail", "shape": {"kind": "cylinder", "radius": 0.03, "half_length": 2},
     "color": "#c0c0c0", "position": [0, 2.9, 1], "orientation": [0.7071068, 0.7071068, 0, 0]}
  ],
  "assets": [
    {"id": "room", "file": "ballroom.glb", "sha256": "<64 hex digits>", "up_axis": "y",
     "position": [0, 0, 0], "orientation": [1, 0, 0, 0], "scale": [1, 1, 1],
     "license": "<SPDX identifier or license name>", "attribution": "<author, title, source>",
     "source_url": "https://...", "archive_sha256": "<64 hex digits>", "archive_member": "pack/ballroom.glb"}
  ]
}
```

Every section is optional. Omitted sections take the Godot viewer's built-in values (background `#192234`, ambient `#c1d5f2` at 0.7, one sun, a 50 m floor `#344054`, proxies shown). A directional light's `direction` is the world direction its light travels.

`physical_proxies` decides whether a viewer draws the selected physical scene's collision proxies (`shown`, the default) or relies on this scene's own geometry (`hidden`).

Assets are visual-only data:

- `file` is a portable relative POSIX path below the visual scene document, ending in `.glb` or `.gltf`. It may not contain `..`, a backslash, or a drive.
- Only glTF 2.0 data is accepted: a GLB, or a `.gltf` whose buffers and images are embedded `data:` URIs. A file that references other files is rejected; package the room as one GLB. glTF carries no scripts, and the viewer loads it with `GLTFDocument` without running any project code from the asset. Godot scenes, scripts, and other formats are rejected.
- `sha256` pins the bytes. When present, a different file fails resolution; when absent, the hash taken at resolution is recorded.
- `license` and `attribution` are required. Record the real license and author of the asset; the core does not invent or verify them.
- `up_axis` is the asset's native up axis: `y` for standard glTF (the default), `z` for files authored Z-up. The asset's origin is then placed with `position`, `orientation`, and per-axis `scale` in the Z-up world.
- `source_url` (https only) with `sha256`, and optionally `archive_sha256` and `archive_member` for a ZIP, describe a reproducible download.

## Download pinned assets

Large third-party rooms stay out of the repository. Write a visual scene document whose assets name their `source_url` and pinned hashes. A run that selects its bundle with `--scene` downloads missing assets into the setup's runs folder by itself (see [above](#run-any-setup-in-a-scene-bundle)). Each download checks the archive hash, extracts the named member, checks the asset hash and the glTF container, and only then publishes the file without replacing an existing one. Ship the asset's license text with the scene document.

A scene selected in a setup's own `scene` block is resolved exactly as written and nothing is downloaded implicitly; a missing asset fails `prepare` with the path it expected. To place such assets next to their document, run:

```sh
interactionbench fetch-scene-assets rooms/ballroom/visual.json
```

An existing file with the pinned hash is kept; one with different content is reported and never overwritten.

Downloads use https only and verify the server certificate and host name against the operating system's certificate store through the [truststore](https://pypi.org/project/truststore/) package, a dependency of the core distribution: the Security framework on macOS, the certificate store on Windows, and the system CA bundle on Linux. This also works on a python.org macOS installation whose OpenSSL has no CA file of its own. Verification is never disabled. From Python, `fetch_scene_assets(path, opener=...)` and `resolve_scene(..., fetch=AssetFetch(cache, opener))` accept another opener with the signature `opener(request, timeout)` for testing or for a proxy.

The [Great Drawing Room](../examples/great_drawing_room/README.md) is a complete example: a CC BY 4.0 room GLB pinned by URL and SHA-256, its attribution, a visual document, a separate physical document with conservative wall proxies, and bundle manifests. The [Industrial Outpost](../examples/industrial_outpost/README.md) is a second, independent bundle made the same way: a CC0 outdoor diorama with its own placement, lighting, and building proxy. Adding it took only data files, with no code change.

## Providers

A provider is any callable `provider(settings, directory)` registered under one of the two entry-point groups. `directory` is the setup's folder for a setup's `scene` block and the bundle's folder for a scene bundle. It validates its `settings` (reject unknown keys) and returns a `PhysicalScene` or a `VisualScene` from `interactionbench.scenes`. The typed records validate their values on construction:

```python
from interactionbench.scenes import (
    Material,
    PhysicalScene,
    Shape,
    StaticObject,  # physical part
    Light,
    VisualAsset,
    VisualFloor,
    VisualScene,
    VisualShape,  # visual part
)
```

- `PhysicalScene(materials, floor_material, objects)` with `Material(sliding_friction, torsional_friction=0, rolling_friction=0)` and `StaticObject(id, Shape(...), material, position, orientation)`.
- `VisualScene(background_color, ambient_color, ambient_energy, lights, floor, physical_proxies, shapes, assets)` with `Light`, `VisualFloor`, `VisualShape`, and `VisualAsset(id, file, source, license, attribution, up_axis, position, orientation, scale, sha256, source_url, archive_sha256, archive_member)`. `source` is the absolute local file to read; it is never recorded.

Register providers in your distribution's `pyproject.toml`:

```toml
[project.entry-points."interactionbench.physical_scenes"]
my-hall = "my_package.scenes:hall_physics"

[project.entry-points."interactionbench.visual_scenes"]
my-hall = "my_package.scenes:hall_look"
```

The core distribution registers these providers through the same mechanism:

| Group | Name | Settings |
| --- | --- | --- |
| `physical_scenes` | `flat-floor` | `sliding_friction` (1.0), `torsional_friction` (0), `rolling_friction` (0); no objects |
| `physical_scenes` | `file` | `file`: a physical scene document relative to the setup's or bundle's folder |
| `visual_scenes` | `file` | `file`: a visual scene document relative to the setup's or bundle's folder; its assets are relative to that document |

The [example scene plugin](../examples/scene_plugin/README.md) registers an independent physical provider (`walled-room`) and visual provider (`dance-studio`). Any physical provider combines with any visual provider.

## Simulation support

A simulation factory opts in by declaring `physical_scene_shapes`, the shape kinds it turns into collision geometry, and by accepting the keyword `physical_scene`:

```python
class MySimulation:
    physical_scene_shapes = ("box", "sphere")

    def __init__(self, actors, timestep_ns, seed, settings, root, *, physical_scene=None): ...
```

The keyword is passed only when the trial uses a physical part, so simulations written before scenes keep working for setups without one. Preparation fails before the factory runs, and before any visual asset is downloaded, when the simulation declares no support, or when the scene contains a shape kind the simulation does not list; collisions are never dropped silently.

| Simulation | Physical scene | Realization |
| --- | --- | --- |
| Built-in `mujoco` | All four shapes | `interactionbench.mujoco_scene.StaticWorld` |
| `codance-mujoco` | All four shapes | The same `StaticWorld` |
| `interaction-graph-salsa` | All four shapes | Inside the Docker worker (`bullet_scene.py`): the authors' ground takes the floor material and each object becomes a fixed Bullet body |

`StaticWorld` is the single MuJoCo world assembly. Without a physical scene it adds exactly the historical floor. With one, the floor plane takes the floor material, and each object becomes a jointless body `scene:<id>` holding one geom at its pose. Contacts with an object name that body; floor contacts keep naming `world`. The simulation metadata adds a `static_scene` record. A kinematic (mocap) actor is never pushed by static objects.

The Salsa worker receives the physical scene document as its first input line, validates it again, and realizes it after the authors' environment is built and before its reset. It first proves with vertical ray tests that the authors' ground is the plane z = 0 with normal +Z, and fails otherwise. Each object becomes a fixed (mass 0) Bullet body `scene:<id>` with the requested shape, pose, and material; floor contacts keep naming `floor`. Capsules and cylinders lie along local +Z in both engines. Poses and materials are read back from Bullet after construction and after the reset. The host checks the worker's report and saves it as `static_scene` in the simulation metadata, including the ground's original material and the dancers' own link friction. Without a physical scene the worker command, its input, and its world are unchanged. See the [Salsa guide](../integrations/interaction_graph/README.md#static-scenes).

### Engine material rules

A material's coefficients mean the same thing to every engine, but engines combine the coefficients of two touching surfaces differently. The same physical scene therefore does not produce numerically identical friction in MuJoCo and in PyBullet, and results from the two engines are not interchangeable.

| Engine | Effective sliding friction between an actor and the scene | Torsional and rolling | Contact softness |
| --- | --- | --- | --- |
| MuJoCo (`StaticWorld`) | The scene material's coefficient: scene geoms get a priority above every actor geom, so MuJoCo takes friction and contact dimension from them instead of the larger of the two coefficients | Used when nonzero; contact dimension 3, 4, or 6 | MuJoCo defaults (`solref`, `solimp`) |
| PyBullet (Salsa) | Bullet's combination of both bodies' coefficients, by default the product of the scene coefficient and the actor link's own lateral friction (reported in `actor_link_sliding_friction`) | `spinningFriction` and `rollingFriction`, combined by Bullet with the other body's coefficients | The authors' and Bullet's defaults |

Neither engine is perfectly rigid. A body pressed against a wall or obstacle can penetrate it by a small, solver-dependent distance before the contact force stops it, so a collision check should compare positions with a tolerance and look at contact rows and forces.

## Resolution, identity, and persistence

`prepare()` chooses and resolves the scene once, before building the simulation: it reads the bundle manifest if one was chosen, discovers each provider, calls it, validates the returned data, checks simulation support for the physical part, fetches and checks and hashes every asset, and builds the simulation only after all of that succeeds. Failures, including a missing or invalid bundle, leave the usual preparation receipt and diagnostics; no engine is started and no database is opened.

For a run-time choice, the attempt receipt (`attempt.json`) records `scene_selection` as soon as the outcome folder is reserved: the requested origin (`bundle` or `none`) and the bundle path as given. After resolution it adds the manifest path, bundle name, manifest hash, part hashes, and for every asset its hash and whether it was read from the bundle (`local`), reused from the cache (`cache`), or downloaded now (`fetched`). The receipt describes this machine and is not exported.

Each part's identity is the SHA-256 of its canonical, path-free data: `physical_sha256` and `visual_sha256`. Asset hashes are part of the visual data, while local paths, provider packages, and installation locations are not. The same room copied to another machine has the same identity.

During initialization, `execute()` writes `scene/scene.json` (`interactionbench.scene.v1`: each part's provider name, settings, and distribution, its hash, and its data) and copies every asset to `scene/assets/<file>`, verifying each copy against the hash taken at resolution. Source files are only read. An asset that changes between resolution and execution fails initialization. The manifest records `scene` (identity, document hash, asset hashes) and the identities of the providers actually used as `plugins.physical_scene` and `plugins.visual_scene`. The manifest's `setup` is always the setup document as written. A run-time choice adds `scene_selection`, which is absent when `--scene` is omitted:

```json
"scene_selection": {
  "origin": "bundle",
  "setup_scene": null,
  "bundle": {"schema": "interactionbench.scene_bundle.v1", "name": "industrial_outpost",
             "manifest_sha256": "<64 hex digits>", "manifest": {"schema": "...", "...": "..."}}
}
```

`origin` is `bundle` or `none`, `setup_scene` is the setup's own `scene` block (or null) that the choice replaced, and `bundle` is the path-free manifest and its canonical JSON hash (null for `none`). `inspect` reports whether the saved scene still verifies.

`interactionbench export` writes `interactionbench.replay.v2` for an outcome with a scene: the replay embeds the scene document, and its assets are copied into the new folder `<replay name>.assets` beside it, named by `scene_assets`. The replay and that folder can move anywhere together, and viewers draw the stored scene without the bundle, the cache, or `--scene`. An outcome without a scene exports `interactionbench.replay.v1` as before.

## Live viewers

The live stream (`interactionbench.live.v2`) sends a `scene` message before the first frame to every connection, including viewers that connect late or reconnect. Its `scene` is the saved document, or null for the built-in world, and `scene_assets` is the absolute folder of the outcome's verified copies on this machine. The CLI binds the stream and launches the viewer before preparing; a connected viewer simply waits for the scene while `--scene` is resolved and its assets are fetched. When preparation fails, viewers receive only the terminal message.

The Godot viewer loads the same document for live streams and replays, verifies every asset's hash before loading it, and converts Z-up data to its Y-up frame with C: (x, y, z) → (x, z, -y): poses and shapes use C·T·C⁻¹, Y-up assets use C·T·C⁻¹, and Z-up assets use C·T. If a requested scene cannot be built (malformed document, missing or corrupt asset, failed glTF load), the viewer clears the world, draws no frames, and shows `SCENE ERROR`; it never substitutes the built-in world.
