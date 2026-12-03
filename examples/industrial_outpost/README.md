# ModKit Industrial Outpost

A second third-party environment for any setup: "ModKit Industrial Outpost" by JaronKBragg7337, an assembled outdoor diorama (a building on a ground slab with an open yard). The model is dedicated to the public domain under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/); see [ATTRIBUTION.md](ATTRIBUTION.md).

Like the [Great Drawing Room](../great_drawing_room/README.md), this folder is a [scene bundle](../../docs/scenes.md#run-any-setup-in-a-scene-bundle): data for the core `file` providers plus small manifests that name them. It uses no new code, plugin, or viewer option. The 1.7 MB GLB is not committed. It is downloaded automatically from a pinned revision of its source repository and checked against its SHA-256 the first time a run selects this bundle.

| File | Part | Contents |
| --- | --- | --- |
| `bundle.json` | Manifest | The default selection: `building-proxy.json` as the physical part and `visual.json` as the visual part. |
| `visual-only.bundle.json` | Manifest | Only `visual.json`; the simulation keeps its own floor. |
| `proxies-shown.bundle.json` | Manifest | `building-proxy.json` with `visual-proxies-shown.json`, to compare the proxy with the mesh. |
| `visual.json` | Visual | The outpost GLB, placed so its ground slab's top lies on z = 0 with the open yard around the origin. Two directional lights. The built-in floor plane and the collision proxies are hidden. |
| `visual-proxies-shown.json` | Visual | The same scene, but drawing the selected physical scene's collision proxies so you can compare them with the mesh. |
| `building-proxy.json` | Physical | A ground floor material and one box proxy covering the building's approximate footprint. |
| `ATTRIBUTION.md` | | Author, license, source, pinned revision and hash, and modifications. |

## Run a setup in the outpost

Pass the folder to `run`. The setup file is only read; nothing is copied into its folder and no other setup is written:

```sh
interactionbench run runs/codance-waltz/setup.json --scene examples/industrial_outpost \
  --viewer codance --registry integrations/godot/viewers.toml
```

The folder selects `bundle.json`. Give a manifest file to select another variant:

```sh
# Visual only: the physical scene and every simulated number stay as without a scene.
interactionbench run runs/codance-waltz/setup.json \
  --scene examples/industrial_outpost/visual-only.bundle.json
```

A bundle replaces the setup's whole `scene` block for that run. Actors, models, source, reference, controller, retargeter, simulation settings, seed, grouping, and the outcome folder still come from the setup and resolve against its folder; the scene files resolve against this folder. The first run downloads the GLB into `<setup runs folder>/.scene-assets/`, and later runs reuse that verified copy. This folder is never written, so it can be read-only. `interactionbench check-scene SETUP --scene examples/industrial_outpost` resolves the same selection and checks simulation support without starting a simulation. Replays exported from the outcome carry the scene themselves.

### Effort for this or another asset

This second environment needed no change to InteractionBench code, controllers, retargeters, models, references, or simulations. The work was data only:

1. Record the asset's pinned `source_url`, `sha256`, `license`, and `attribution` in a visual scene document.
2. Find its native up axis, units, and floor height, then choose `position` (and `scale` if it is not in metres) to put the walkable floor on z = 0.
3. Choose lighting, and decide whether the built-in floor plane is drawn.
4. Decide collision explicitly: no physical part, `flat-floor`, or proxies like `building-proxy.json`, and name the choice in a `bundle.json` manifest.

InteractionBench does not import arbitrary files as scenes automatically. Every new asset needs these steps: a descriptor, scale and floor placement, and a collision choice. Only self-contained glTF 2.0 data (one GLB, or a `.gltf` with embedded buffers and images) is accepted.

## Placement

The GLB is standard glTF: Y-up, in metres, with no textures. Its ground slab is about 0.2 m thick, and its top surface is at native height 0. In the Z-up world, before placement, the model spans roughly x ∈ [−4, 20] m, y ∈ [−4, 16] m, and z ∈ [−0.2, 4.65] m. The building occupies roughly x ∈ [0, 12] m, y ∈ [0, 8] m. Open yard extends east of it to x = 20 m.

`visual.json` places the model's origin at (−16, −4, 0) m in the Z-up world, with identity orientation and unit scale. This leaves the slab top at z = 0 and puts the point (16, 4) of the open yard at the world origin, where the demo actors start. After placement:

- The ground slab covers x ∈ [−20, 4] m and y ∈ [−8, 12] m.
- The building covers roughly x ∈ [−16, −4] m and y ∈ [−4, 4] m.
- The actors therefore start 4 m east of the building's east face, and 4 m west of the slab's east edge.

The upstream project documents the axes, the units, and the slab top at height 0. The building and yard extents are approximate layout figures, not a fitted survey of the mesh. If you move the model, edit `position` in a copy of this folder. The scene's identity changes with it.

The built-in floor plane is hidden (`"floor": {"visible": false}`), because a plane at z = 0 would z-fight with the slab top. The visible ground therefore ends at the slab edges. A physical floor still extends past them in every simulation, so an actor that walks past the slab edge appears to stand over the background colour. The lighting is a warm key sun that casts shadows plus a weak cool fill without shadows. These are appearance choices only.

## Collision

The outpost mesh is visual only. No mesh triangle collides in any simulation, and no building wall, door, stair, pipe, container, crate, or other prop has its own collider. The manifest decides the physical part:

| Manifest | What collides |
| --- | --- |
| `visual-only.bundle.json` | The simulation's own historical floor, unchanged |
| `bundle.json`, `proxies-shown.bundle.json` | A ground floor (sliding friction 1.0) and one box `proxy_building_footprint` (sliding friction 0.7): x ∈ [−16, −4] m, y ∈ [−4, 4] m, z ∈ [0, 3] m |

A different physical part, such as `{"name": "flat-floor", "settings": {"sliding_friction": 1.0}}`, is another manifest in a copy of this folder.

`building-proxy.json` is a conservative recipe, not a fitted model. Its box fills the building's approximate footprint, so the building interior and any doorways are solid. Props in the yard, overhangs, and anything outside the footprint have no collider. Nothing stops an actor at the slab edges. The 3 m proxy height is a modelling choice, not the building's height. The friction values are modelling choices too, not measurements. Select `proxies-shown.bundle.json` to see the proxy in the scene.

Adding the proxy changes the physical scene, so a trial with it is a different trial from one without it. It works with every simulation that realizes physical scenes (built-in MuJoCo, CoDance MuJoCo, Salsa PyBullet), and each engine combines friction by its own rule (see [engine material rules](../../docs/scenes.md#engine-material-rules)).

## Disk use

The download cache under the setup's runs folder keeps one copy per SHA-256. Every outcome also saves its own verified copy of the 1.7 MB GLB, and `interactionbench export` copies it beside the replay. A replay therefore still opens after this folder or the cache is deleted.
