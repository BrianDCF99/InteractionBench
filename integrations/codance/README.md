# CoDance waltz

The released forward waltz `ml_human_fwd_s3` uses the `decoupled` policy to drive one G1 at 50 Hz. MuJoCo runs at 200 Hz, replays the prescribed partner, and applies the released wrist springs.

## Quick start

First follow the [Godot download and setup steps](../../docs/platforms.md#install-godot).
Then, from the InteractionBench repository root with Python 3.12 or 3.13 and the virtual
environment active:

```sh
python -m pip install . './integrations/codance[demo]'
python -m interactionbench_codance.demo --run-id waltz
```

This runs the real released policy and humanoid models in MuJoCo, with both G1s drawn
live in Godot. The command opens the viewer automatically; no editor project import
or Play button is needed. Models and meshes are bundled in the installed package; five public
policy/motion inputs (6.3 MB total) download automatically at pinned revisions and hashes.
There is no manual upstream export, training environment, dedicated GPU or Docker requirement.
Godot 4 must be installed; `GODOT`, `godot`/`godot4` on `PATH`, and the standard macOS
application locations are detected. `--headless` runs the same simulation without Godot.

The setup is written to `runs/codance-waltz`, with the cached source inputs under
`runs/.cache/codance-waltz`. Verified inputs and an unchanged setup are reused offline.
Omit `--run-id` to get a unique ID each time, use `--output` for another setup directory,
and use `--prepare-only` to prepare without running. If you edit prepared inputs, run
that setup directly with `interactionbench run` or choose a new demo output directory.

For a room, install `./examples/scene_plugin` and add
`--scene examples/scene_plugin/studio`; `--scene none` selects the default world.
The scene does not alter the controller, reference or retargeter selection.

```sh
interactionbench inspect runs/codance-waltz/runs/waltz
interactionbench export runs/codance-waltz/runs/waltz runs/codance-waltz/waltz-replay.json
interactionbench view runs/codance-waltz/waltz-replay.json \
  --viewer codance --registry integrations/godot/viewers.toml
```

The demo and replay commands use the same Godot discovery, including `GODOT` on Windows.
The command saves all 1,940 simulation intervals (9.7 s); a completed result establishes
execution completion, not matched upstream parity or success on other choreography.

Bundled model notices and input identities are in
[`demo_assets/`](src/interactionbench_codance/demo_assets/NOTICE). Model conversion uses
the preserved original v2 model export and records its historically unrecorded exporter
identity explicitly. The demo additionally verifies every model, policy and motion file
against its pinned bundle manifest before conversion; it does not invent export-time
lineage. A new full upstream export is available through the advanced workflow below.

## Advanced: export from upstream

Use Git, Python 3.12 or 3.13, and [uv](https://docs.astral.sh/uv/getting-started/installation/). Live visualization uses the same [Godot discovery](../../docs/platforms.md#install-godot) as the quick start. Start in the InteractionBench repository root with its Python environment active.

This block fetches the pinned upstream checkout, downloads the four release files needed for the waltz, and builds an export. Allow a few gigabytes of disk space for the separate upstream Python environment. [CoDance source and asset release](https://github.com/generalroboticslab/codance/tree/77877549204b9199824978f89e9d10bf30aedc22)

```sh
IB_REPO="$PWD"
IB_PYTHON="$(command -v python)"
mkdir -p runs/upstream
git clone --filter=blob:none --no-checkout \
  https://github.com/generalroboticslab/codance.git runs/upstream/codance
git -C runs/upstream/codance checkout --detach 77877549204b9199824978f89e9d10bf30aedc22
(
  cd runs/upstream/codance
  uv sync --locked --python "$IB_PYTHON"
  uvx --from huggingface-hub hf download GeneralRoboticsLab/CoDance \
    --repo-type dataset --revision a888a04f63170168198e294d147add85e05d19d0 --local-dir . \
    data/checkpoints/decoupled.pt data/checkpoints/decoupled.onnx \
    data/compliant/rc/20260830_comz_small_002/waltz_20260224_001_multilink_forcefield_seed3.npz \
    data/compliant/rc/20260830_comz_small_002/waltz_20260224_001_multilink_contact_seed3.npz
  .venv/bin/python "$IB_REPO/integrations/codance/export_waltz.py" \
    --output "$IB_REPO/runs/codance-export"
)
```

The download is public. The export writes `runs/codance-export/export.json` alongside both models, the ONNX policy, and the motion and contact arrays. The pinned checkout supplies the two unmodified reference tracks. Version 0.3.0 writes `interactionbench.codance_export.v3`, whose engine options are named `mujoco_options` and whose consumed assets have export-time hashes. Existing v2 exports can also be prepared with their missing historical exporter metadata explicitly recorded.

## Run and visualize

From the InteractionBench root, install the integration, generate the waltz setup and the G1 meshes, then start the simulation:

```sh
python -m pip install '.[simulation,live,visuals]' ./integrations/codance
python -m interactionbench_codance.setup_demo runs/codance-export runs/codance-waltz
python integrations/godot/export_g1.py \
  runs/codance-waltz/assets/robot/model.xml runs/codance-waltz/g1.glb
interactionbench run runs/codance-waltz/setup.json --run-id waltz \
  --viewer codance --registry integrations/godot/viewers.toml
```

Setup writes `runs/codance-waltz/setup.json` and the mesh exporter writes `runs/codance-waltz/g1.glb`. The trial saves its outcome in `runs/codance-waltz/runs/waltz/` (database `run.sqlite3`) after 1,940 simulation steps (9.7 s). To run headless, use `interactionbench run runs/codance-waltz/setup.json --run-id waltz`. To replay a completed outcome:

```sh
interactionbench export runs/codance-waltz/runs/waltz runs/codance-waltz/waltz-replay.json
interactionbench view runs/codance-waltz/waltz-replay.json \
  --viewer codance --registry integrations/godot/viewers.toml
```

To try a compatible waltz ONNX, place it under the setup directory and change only `controller.settings.checkpoint` to its relative path. Use a new run ID for the next trial. The manifest records the checkpoint, compliance track, partner replay, and spring tracks by hash, so two trials with different files at the same path stay distinguishable.

A waltz directory staged by an InteractionBench release before 0.2.0 has no `setup.json`, and 0.3.0 does not read its older input document. Run `setup_demo` again into a new directory.

## What the simulation accepts

The `codance-mujoco` simulation is specific to this scene. It requires actors named `robot` and `partner`, a 5 ms timestep, and a robot whose motors are MuJoCo affine-bias position servos (MJCF `<position>`); plain torque motors are rejected because they cannot apply the impedance command. Torque limits come from `forcerange` and `actuatorfrcrange`; `ctrlrange` bounds the position target only. Effort receipts report the requested effort from the controller's unclipped target, the accepted effort after target and force limits, and the measured actuator force. Contacts in each row are the ones the solver resolved during that interval.

Its settings live in the setup's `simulation.settings`: `partner_replay` (required), `mujoco_options` (`integrator`, `gravity`, `solver_iterations`, `ls_iterations`, `cone`, `jacobian`, `impratio`), `robot_initial_q`, `robot_initial_v`, and `spring_effects`. Unknown settings, unsupported spring capture modes, invalid gains or windows, duplicate effect IDs, and bodies that do not exist are rejected before the simulation starts. Each actor's `translation` is applied once to its floating root; references, replays, and `robot_initial_q` stay in the model's own frame. The partner replay interpolates positions linearly and orientations along the shortest rotation. Every active wrist spring appears in the outcome as an external effect with its applied force and torque, target, and capture tick. `get_state()` returns the state of the latest reset or step and never moves the partner or the clock.

The floor comes from the shared MuJoCo world assembly. Without a `scene` block in `setup.json` it is the historical floor, so the released waltz is unchanged. To dance in a room, add a [static scene](../../docs/scenes.md) to the generated `setup.json`: `scene.physical` sets the floor material and walls the robot can touch, and `scene.visual` sets what Godot draws. Nothing about the scene goes into `simulation.settings`, the policy, the springs, or the partner replay.

This recipe checks that the released waltz runs to completion with valid receipts and an upright robot. It is not a matched benchmark against the upstream simulator, and other choreography is outside its scope. See the [scope page](../../docs/scope.md#validation-envelope).

## Human partner variant

The released waltz has the partner's dance only on a G1 skeleton. This variant keeps that skeleton and motion and gives the partner a human body: human-shaped collision on the same pelvis, legs, and feet, and a human upper body that does not collide, matching the release. The policy's partner inputs (pelvis and knee positions) stay identical, so the robot runs the same setup. The [embodiment swap guide](../../docs/embodiment-swap.md) explains each step and the measured result.

After setting up the waltz above, derive the variant, export the robot meshes, and run it. Derivation copies required inputs and model bundles, leaving earlier visual exports, replays, outcomes and unrelated sibling files behind. A selected static scene is materialized from any installed provider with matching physical/visual data hashes and verified asset copies:

```sh
python -m interactionbench_codance.human_partner runs/codance-waltz/setup.json \
  runs/codance-human-partner --avatar PATH/TO/AVATAR.glb
python integrations/godot/export_g1.py \
  runs/codance-human-partner/assets/robot/model.xml runs/codance-human-partner/g1.glb
interactionbench run runs/codance-human-partner/setup.json --run-id human-partner \
  --viewer codance-human --registry integrations/godot/viewers.toml
```

`--avatar` takes a GLB with a 3ds Max Biped skeleton (`Bip01` bone names), such as a Microsoft Rocketbox avatar converted to GLB. The repository does not ship avatars. Without one, omit `--avatar` and use the `codance-human-shapes` viewer entry, which draws the partner with its collision shapes. The robot model path above follows the layout written by `setup_demo`; use the `robot` model path from your own `setup.json` if it differs.

New exports record exporter code, upstream revision, consumed motion/model/checkpoint identities and the released sibling ONNX relationship in `export.json` (`interactionbench.codance_export.v3`). Setup generation verifies the export hashes and records the manifest, exact consumed inputs, converter code, time/phase conventions and generated tracks in reference provenance. Earlier v2 exports remain usable: their consumed bytes are recorded, while export-time verification and original exporter identity stay explicitly unrecorded. No historical lineage or PyTorch/ONNX numerical equivalence is invented. Human-partner derivation preserves this source chain and appends its model change and converter identity.
