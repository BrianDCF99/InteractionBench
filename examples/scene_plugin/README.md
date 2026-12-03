# Example scene plugins

One installable distribution, `interactionbench-example-scenes`, with two independent static scene providers. Use it as the template for your own room; the [scene guide](../../docs/scenes.md) defines the contracts.

| Group | Name | What it returns |
| --- | --- | --- |
| `interactionbench.physical_scenes` | `walled-room` | A floor material and four box walls (collision proxies) around a `width_m` by `depth_m` room centred on the origin, plus optional cylindrical `columns` |
| `interactionbench.visual_scenes` | `dance-studio` | Background, a key light and two ceiling lights, a wooden floor color, and the same walls as visual-only boxes; physical proxies hidden by default |

`walled-room` settings: `width_m` (8), `depth_m` (8), `wall_height_m` (3), `wall_thickness_m` (0.2), `floor_friction` (0.8), `wall_friction` (0.5), and `columns`, a list of `{"id", "x_m", "y_m", "radius_m", "height_m"}`.

`dance-studio` settings: the same four room size fields, `floor_color`, `wall_color`, `background_color`, `light_energy` (1.0), and `show_physical_proxies` (false).

The two providers never call each other. Combine either one with any other provider, in a setup's `scene` block or in a [scene bundle](../../docs/scenes.md#run-any-setup-in-a-scene-bundle) manifest:

```json
"scene": {
  "physical": {"name": "walled-room", "settings": {"width_m": 6, "depth_m": 6}},
  "visual": {"name": "file", "settings": {"file": "rooms/ballroom/visual.json"}}
}
```

The folder [`studio/`](studio/bundle.json) selects both providers for a 3 m room.
Run the CoDance humanoid waltz in it from the repository root, without editing its setup:

```sh
python -m pip install . './integrations/codance[demo]' ./examples/scene_plugin
python -m interactionbench_codance.demo --scene examples/scene_plugin/studio
```

The scene providers contain no third-party downloads. The CoDance demo obtains its
pinned policy and motion inputs automatically on first use. Select another compatible
scene bundle with the same `--scene` option, or `--scene none` for the normal world.
