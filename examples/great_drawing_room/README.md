# The Great Drawing Room

A third-party room for any setup: "The Great Drawing Room" by The Hallwyl Museum (Hallwylska museet), a 3D model of a room that was used for entertaining, music, and dancing. The model is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); see [ATTRIBUTION.md](ATTRIBUTION.md).

This folder is a [scene bundle](../../docs/scenes.md#run-any-setup-in-a-scene-bundle): scene documents for the core `file` providers plus small manifests that name them. The visual part works with every setup displayed by the Godot viewer. The physical part requires a simulation with a physical-scene adapter, as described below. Both parts are independent of controllers and retargeters. The 53.7 MB GLB is not committed; it is downloaded automatically from a pinned mirror and checked against its SHA-256 the first time a run selects this bundle.

| File | Part | Contents |
| --- | --- | --- |
| `bundle.json` | Manifest | The default selection: `walls.json` as the physical part and `visual.json` as the visual part. |
| `visual-only.bundle.json` | Manifest | Only `visual.json`; the simulation keeps its own floor. |
| `proxies-shown.bundle.json` | Manifest | `walls.json` with `visual-proxies-shown.json`, to compare proxies and walls. |
| `visual.json` | Visual | The room GLB, placed so its visible floor lies on z = 0. The built-in floor plane and the collision proxies are hidden. |
| `visual-proxies-shown.json` | Visual | The same room with the selected physical scene's collision proxies drawn, to compare proxies and walls. |
| `walls.json` | Physical | A parquet floor material and four box walls bounding the room's measured floor rectangle. |
| `ATTRIBUTION.md` | | Author, license, source, mirror, pinned hash, and modifications. |

## Run a setup in the room

Pass the folder, or one of its manifests, to `run`. The setup, its models, references, and source data are only read; nothing is copied into the setup's folder and no other setup is written:

```sh
interactionbench run runs/codance-waltz/setup.json --scene examples/great_drawing_room \
  --run-id drawing-room --viewer codance --registry integrations/godot/viewers.toml
```

The same command works for any setup, for example `runs/interaction-graph/salsa.json` with `--viewer salsa`. With `--scene examples/great_drawing_room/visual-only.bundle.json` the simulation keeps its own floor and every simulated number is unchanged; the room changes only what Godot draws, live and in replays.

The first run downloads the GLB into `<setup runs folder>/.scene-assets/`, named by its SHA-256, and later runs reuse that copy after checking its hash again. Downloads verify TLS against the operating system's certificate store and keep the file only after its SHA-256 matches. A corrupt copy, in the cache or in this folder, is reported and never overwritten. This folder is never written, so it can be read-only. A GLB with the pinned hash placed in this folder is used instead of a download.

The cache keeps one copy per SHA-256. Every outcome also saves its own verified copy of the GLB, and `interactionbench export` copies it beside the replay, so each saved trial and each export uses another 53.7 MB of disk space. In return, a replay still opens after this folder or the cache is deleted.

## Placement

The GLB is standard glTF: Y-up, in metres. Its lowest surface (native y ≈ 0.155 m) is the underside of the model. The visible floor is the large upward-facing surface at native y ≈ 0.475 m, and the ceiling is near y ≈ 5.875 m. `visual.json` places the model's origin at (0.95, −1.01, −0.475) m in the Z-up world with identity orientation and unit scale. This puts the visible floor at z = 0 and centres the room near the origin, where the demo dancers move. The values come from measuring the mesh's horizontal surfaces and were checked by rendering in the Godot viewer. The surface heights were measured in 2.5 cm bins, so the floor alignment is approximate at that scale. If you move the room, edit `position` in a copy of this folder; the scene identity changes accordingly.

## Collision

The room mesh is visual only. No mesh triangle collides in any simulation, and no furniture, door, window bay, ornament, or ceiling has a collider. The manifest decides the physical part:

| Manifest | What collides |
| --- | --- |
| `visual-only.bundle.json` | The simulation's own historical floor, unchanged |
| `bundle.json`, `proxies-shown.bundle.json` | A parquet floor (sliding friction 1.0) and four box walls (sliding friction 0.6), 0.2 m thick and 3 m high |

A different physical part, such as `{"name": "flat-floor", "settings": {"sliding_friction": 1.0}}`, is another manifest in a copy of this folder.

`walls.json` is a conservative recipe, not a fitted model. With the placement above, the visible floor's bounding rectangle is x ∈ [−5.42, 6.18] m and y ∈ [−6.01, 5.17] m, and the inner faces of the four proxies lie exactly on that rectangle. The visible floor covers only about 61 m² of the 130 m² rectangle. Parts of the visible walls, doorways, and all furniture therefore stand inside the proxies without colliders, and an actor can pass through them visually before it reaches a proxy. The friction values are modeling choices, not measurements of the real room. Select `proxies-shown.bundle.json` to see the proxies in the room.

Adding the walls changes the physical scene, so it is a different trial from the setup without them. It works with every simulation that realizes physical scenes (built-in MuJoCo, CoDance MuJoCo, Salsa PyBullet), and each engine combines friction by its own rule (see [engine material rules](../../docs/scenes.md#engine-material-rules)).
