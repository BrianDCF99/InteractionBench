# Importing raw InterHuman motion

`interactionbench import-motion` converts one paired InterHuman PKL that you downloaded into the inputs the [GMR](../integrations/gmr/README.md) and [OmniRetarget](../integrations/omniretarget/README.md) retargeters read: a named joint-transform file in `interactionbench.joint-motion.v1` and a paired primitive source model. `interactionbench retarget-setup` then writes the retargeting and tracking setups, so you do not edit setups by hand.

The workflow has three independent stages:

1. **Import** (`import-motion`). Converts the raw PKL into joint motion and a source model. The output is the same whichever retargeter or controller you use later.
2. **Retarget** (`retarget.json`, `interactionbench prepare`). GMR or OmniRetarget turns the joint motion into a prepared G1 `reference.json`. The controller choice is not an input to this stage.
3. **Control** (`setup.json`, `interactionbench run`). Any registered controller tracks the prepared reference. The default is the built-in `pd` controller; [YAHMP](../integrations/yahmp/README.md) or any other installed controller plugin can be selected instead.

`retarget-setup` is a convenience that writes the setups for stages 2 and 3 in one step. Its GMR and OmniRetarget recipes below are examples of supported combinations, not the only ones.

For this InterHuman workflow, supply your own paired PKL and licensed SMPL/SMPL-X Blender model data. Follow their licenses. The separate [CoDance demo](../integrations/codance/README.md#quick-start) bundles G1 models/meshes and automatically downloads its released policy and motion inputs; those are specific to that demo.

## Requirements

| Component | Purpose | How to obtain |
| --- | --- | --- |
| InteractionBench with the `simulation` extra | Runs the import and checks the generated model with MuJoCo | `python -m pip install '.[simulation]'` from the repository root |
| Blender | Runs the SMPL-X add-on in the background | [blender.org](https://www.blender.org/download/). Use a release supported by the add-on version you download. |
| SMPL-X Blender add-on with its model data | Builds the body and poses it from the clip | Register at [smpl-x.is.tue.mpg.de](https://smpl-x.is.tue.mpg.de), accept the license, download the Blender add-on, and install it in Blender (Preferences, Add-ons or Get Extensions, Install from Disk). |
| A paired InterHuman PKL | The motion | Request the InterHuman dataset through the [InterGen project](https://github.com/tr3e/InterGen) and use any clip file from it. |

The importer finds Blender from `--blender PATH`, then a `blender` command on `PATH`, then `/Applications/Blender.app` or `~/Applications/Blender.app` on macOS. It enables the add-on module `bl_ext.user_default.smplx_blender_addon` (an add-on installed as an extension) or `smplx_blender_addon` (a legacy add-on install). Pass `--addon-module NAME` if yours is installed under another name. If Blender, the add-on, or the add-on's `.blend` model data is missing, the import stops with a message naming what to install. It does not save Blender preferences or `.blend` files.

The model names describe different stages: **SMPL+H** is the source PKL body model, **SMPL-X** names the Blender add-on, and GMR's `smplx` setting selects its joint mapping. The shared retargeter input contains 22 body joints. Those labels do not prove that the installed Blender model matches the source geometry; the import receipt records the model actually used and the shape values applied.

### Accepted PKL layout

The file is one pickled dictionary with exactly `person1`, `person2`, `mocap_framerate` (Hz, finite, greater than 0 and at most 1000) and `frames` (a positive integer). Each person has exactly `trans` `(frames, 3)`, `root_orient` `(frames, 3)`, `pose_body` `(frames, 63)`, `betas` `(10,)` as finite real NumPy arrays, and `gender` (`neutral`, `male` or `female`). Unknown fields, including any hand channels, are rejected rather than ignored.

The file is read with a restricted unpickler that allows only NumPy array, dtype and scalar reconstruction. A pickle that refers to any other global, for example a function that would run code, is rejected before the global is resolved. The PKL is never modified; its hash is checked again before the outputs are published.

## Import a clip

Choose a new output directory. The command refuses to write into an existing path.

```sh
interactionbench import-motion /path/to/your/clip.pkl runs/my-clip/import \
  --blender /path/to/blender
```

Omit `--blender` when Blender is on `PATH` or in a standard macOS location. Use `--actors lead follow` to name the two actors differently from the default `person1` and `person2`; setups must use the same names. `--timeout SECONDS` limits the Blender step (default 3600) and `--fk-tolerance METRES` sets the allowed kinematic mismatch against Blender (default 0.001). The command prints the output directory on success. The same conversion is available from Python as `interactionbench.motion_import.import_interhuman`.

All work happens in a hidden staging directory next to the output. The output directory appears only after every check has passed; a failed import leaves nothing behind and reports the tail of Blender's log.

| Output | Contents |
| --- | --- |
| `inputs/person1.npz`, `inputs/person2.npz` | Per-person add-on input: SMPL+H poses with the finger channels set to zero, the recorded translation, betas and gender |
| `extracted.npz` | Paired world bone-head positions and bone orientations from Blender, for every source frame |
| `joint-motion.json` | `interactionbench.joint-motion.v1` with the 22 SMPL body joints for both actors on shared timestamps |
| `source-model.xml` | Self-contained MJCF with one primitive body tree per person (`p1_` and `p2_` prefixes) |
| `blender.log` | Blender's console output |
| `import-receipt.json` | `interactionbench.motion-import.v1`: input hash, timing, conventions, checks, Blender, add-on and model-file identities, converter hashes, and the hash of every other output |

## Conventions and checks

- **Timing.** Timestamps are `round(frame * 1e9 / mocap_framerate)` nanoseconds, so a 30 Hz clip stays 30 Hz. Both per-person files declare 60 Hz to the add-on and the add-on is asked for 60 Hz, so it keys exactly one Blender frame per source frame. The importer checks the keyed frame count; it never resamples.
- **Frame and placement.** World coordinates are right-handed, Z up, in metres: the Blender scene the add-on builds, with `trans` and `root_orient` read as in AMASS. Both persons keep their recorded translations in that one frame; nothing is recentred. One shared vertical shift, recorded in the receipt, puts the lowest primitive of either person at frame 0 on `z = 0`.
- **Positions.** Joint positions are bone heads. They are computed by forward kinematics of `source-model.xml` and must match Blender's heads within the FK tolerance. MuJoCo then compiles the model and must reproduce the same positions and orientations.
- **Rotations.** With `q` a bone's world orientation and `q_rest` its rest orientation, the world delta is `D = q * inv(q_rest)`. Exported `rotations_wxyz` are `D * Rx(+90°)`, the SMPL body frame expressed in the Z-up world, which is what GMR's SMPL-X tables expect. Every exported rotation equals `Rx(+90°)` in the rest pose, so keep GMR's `rest_rotation_x_deg` at 0. The importer checks that each rest skeleton stands upright with its left side on +x.
- **Source model.** Bodies have identity frames at rest and sit at the child's rest head minus the parent's. Ball joints hold `inv(D_parent) * D_child`; the root free joint holds the pelvis head and `D_pelvis`. The model's `qpos0` is each person's rest skeleton. Its capsules and spheres exist for OmniRetarget's stature measurement and for kinematic checks. It is not a physically realistic human model.
- **Hands.** The source has no finger motion. Finger poses are explicitly zero with a flat hand reference, and no hand or finger joint is exported.
- **Body shape.** InterHuman supplies SMPL+H shape coefficients. The add-on version and its installed assets determine which body model it creates; versions supporting SMPL+H can load that family directly. The receipt records the observed model family, shape-key values and object names for each person, including whether the source betas and gender were applied. Matching beta values alone does not establish equality with the dataset's original geometry, especially across different model families.

## Retarget, run and view

Stage a target model inside the setup directory first. The two recipes below are conveniences for the retargeters this repository integrates. For GMR, install GMR as described in the [GMR guide](../integrations/gmr/README.md) and copy its G1:

```sh
cp -R runs/upstream/GMR/assets/unitree_g1 runs/my-clip/unitree_g1
interactionbench retarget-setup runs/my-clip/import runs/my-clip \
  --retargeter gmr --model unitree_g1/g1_mocap_29dof.xml
```

That target has GMR's 1 Nm placeholder motors. To simulate GMR's reference on the torque-limited mjlab G1 instead, stage it as in the OmniRetarget recipe below. Then pass `--retargeter gmr --model g1/g1.xml`, in a directory of its own. The solver still uses its own model from the checkout and checks the staged G1 against it, as described in the [GMR guide](../integrations/gmr/README.md). This is the GMR combination that has been run end to end on one clip; see [Tested results](#tested-results).

For OmniRetarget, set up the solver environment and patched checkout from the [OmniRetarget guide](../integrations/omniretarget/README.md), and stage the canonical 29-joint G1 with the YAHMP helper (see the [YAHMP guide](../integrations/yahmp/README.md) for the mjlab checkout):

```sh
python -m pip install ./integrations/yahmp
python -m interactionbench_yahmp.stage_g1 \
  runs/upstream/mjlab/src/mjlab/asset_zoo/robots/unitree_g1/xmls runs/my-clip/g1
interactionbench retarget-setup runs/my-clip/import runs/my-clip \
  --retargeter omni --model g1/g1.xml \
  --venv-python /path/to/solver-venv/bin/python --holosoma-root /path/to/holosoma
```

`retarget-setup` verifies the imported files against the receipt, copies `joint-motion.json`, `source-model.xml` and `import-receipt.json` into `runs/my-clip/source/`, and writes `retarget.json` and `setup.json` (both `interactionbench.setup.v1`, using the built-in MuJoCo simulation). Both name the same controller, a 5 ms timestep (`--timestep-ns`) and enough ticks to cover the clip. Nothing existing is overwritten. The controller options are:

| Option | Effect |
| --- | --- |
| `--controller NAME` | Registered controller plugin to write, for example `pd` (the default and built in), `yahmp`, or your own. Any short identifier is accepted, as in the setup schema; there is no fixed list. |
| `--controller-settings JSON` | That controller's settings as one JSON object, written unchanged. Keys must be unique and numbers finite. |
| `--grouping together\|per_actor` | One controller instance for both actors, or one per actor. If omitted, no `grouping` is written and the default (`together`) applies. |
| `--kp`, `--kd` | Gains for the default `pd` controller (30 and 2) when `--controller-settings` is not given. They must be finite and nonnegative; NaN, infinity and negative values are rejected before anything is written (the Python API also rejects booleans, strings and other non-`int`/`float` values). They are rejected for any other controller or together with `--controller-settings`, so PD gains are never added to another controller's settings. |

All options are checked before anything is written. From Python, pass the same values to `interactionbench.motion_import.write_retarget_setup` as `controller=`, `controller_settings=` (a mapping) and `grouping=`. The command does not load the controller plugin. `interactionbench run` checks that the plugin is installed and that it accepts the settings, grouping, model, reference and timestep.

Then prepare the reference, run one trial, and inspect its outcome:

```sh
interactionbench prepare runs/my-clip/retarget.json runs/my-clip/reference.json
interactionbench run runs/my-clip/setup.json --run-id first
interactionbench inspect runs/my-clip/runs/first
interactionbench export runs/my-clip/runs/first runs/my-clip/runs/first/replay.json
interactionbench view runs/my-clip/runs/first/replay.json \
  --viewer godot --registry integrations/godot/viewers.toml
```

The `godot` viewer entry draws bodies as markers. For G1 meshes, export a GLB with `python integrations/godot/export_g1.py MODEL.xml OUT.glb` and add a registry entry with `--g1-glb`, as the `yahmp` entry does. Add `--viewer godot --registry integrations/godot/viewers.toml` to `run` to watch live.

Because the receipt sits beside `source/joint-motion.json`, the retargeted reference's provenance gains `source.import`: the receipt hash and, when the receipt lists the source file with the same hash, the raw PKL's name and hash and the full import record. If the joint-motion file was edited after import, `source.import.status` is `source_differs_from_receipt` and no raw-input identity is claimed. `run` copies that provenance into each outcome.

## Track an OmniRetarget reference with YAHMP

YAHMP is selected only in stage 3. The import and the OmniRetarget solve stay exactly as above.

First get the plugin and the released nominal policy by following the first block of [Run the released walk-and-turn and dance turns motions](../integrations/yahmp/README.md#run-the-released-walk-and-turn-and-dance-turns-motions) in the YAHMP guide. That block installs `./integrations/yahmp`, checks out the pinned mjlab G1 and downloads `runs/yahmp/policies/g1_yahmp.onnx`. The policy is used as released; nothing is retrained for InterHuman.

`retarget-setup` never writes into an existing `source/`, so the YAHMP setup gets its own directory with a byte-identical copy of the G1 staged for the OmniRetarget recipe and the policy:

```sh
mkdir -p runs/my-clip-yahmp/policies
cp -R runs/my-clip/g1 runs/my-clip-yahmp/g1
cp runs/yahmp/policies/g1_yahmp.onnx runs/my-clip-yahmp/policies/g1_yahmp.onnx
interactionbench retarget-setup runs/my-clip/import runs/my-clip-yahmp \
  --retargeter omni --model g1/g1.xml \
  --venv-python /path/to/solver-venv/bin/python --holosoma-root /path/to/holosoma \
  --controller yahmp --controller-settings '{"model":"policies/g1_yahmp.onnx"}' \
  --grouping per_actor
```

The policy path is relative to the setup file. Two YAHMP actors need `--grouping per_actor`, because each G1 needs its own policy state; `run` rejects `together`. The default 5 ms timestep divides YAHMP's 20 ms control period, as the controller requires.

### Reuse one prepared reference with PD and YAHMP

Preparing a reference runs the OmniRetarget solve, and the result does not depend on the controller. Solve once, save the reference, and reuse the identical file in both setups instead of preparing again in the YAHMP directory:

```sh
interactionbench prepare runs/my-clip/retarget.json runs/my-clip/reference.json
cp runs/my-clip/reference.json runs/my-clip-yahmp/reference.json
shasum -a 256 runs/my-clip/reference.json runs/my-clip-yahmp/reference.json
interactionbench run runs/my-clip/setup.json --run-id pd
interactionbench run runs/my-clip-yahmp/setup.json --run-id yahmp
```

Both hashes must match. Setup paths must stay inside the setup's directory, which is why the file is copied rather than referenced. The reference records the target model's hash, so `run` rejects it if the G1 in either directory differs. That is why the model is copied with `cp -R`. Each outcome saves the reference its trial used, with its provenance, in `runs/<run-id>/reference.json`. If you prepare `runs/my-clip-yahmp/retarget.json` instead, OmniRetarget solves again and you get a second reference.

The same steps work with GMR. Write both setups with `--retargeter gmr --model g1/g1.xml`, and leave out the OmniRetarget solver options. Prepare once, from the environment that has GMR and its dependencies, and copy the reference as above. Do not use GMR's own `g1_mocap_29dof.xml` as the YAHMP target. Its 1 Nm placeholder motors are not the torque-limited G1 that YAHMP expects.

## Tested results

One 283-frame paired InterHuman clip has been imported and retargeted by both OmniRetarget and GMR onto the staged mjlab G1. Each prepared reference was tracked by PD and by per-actor YAHMP from one shared reference file, and the four trials were saved. All four trials complete. In all four trials, at least one robot falls under the diagnostic criteria, and the two robots never touch each other. The only robot that did not fall by these criteria was one actor in the GMR and YAHMP trial. The [validation envelope](scope.md#validation-envelope) lists the per-actor results and the criteria. These criteria were applied outside the repository, and no evaluator command for them ships here. Completion of these steps shows that the workflow runs. It is not evidence of a handshake, of balance on other clips, or of hardware behaviour.

## Limits

The import produces prepared inputs only. The source model exists to prepare references. No scene replays a general human body from it, and no human partner is simulated in these setups. Retargeters solve the two actors independently, so contact in the source is not a constraint; the [scope page](scope.md#interaction-task-support) explains what a trial does and does not establish. The PD baseline on GMR's solver model is clamped to that model's 1 Nm placeholder motors; see [physical actuation profiles](scope.md#physical-actuation-profiles).

`retarget-setup` checks only that the controller name is an identifier, the settings are a finite JSON object and the grouping is `together` or `per_actor`. It does not check that the plugin is installed or that the model, reference, settings or timestep suit it. `interactionbench run` checks those things when it builds the controllers and records a failed attempt if any of them fails.

Two YAHMP actors are two independent instances of a policy trained to track one robot. Neither knows about the other, and the retargeted reference does not enforce contact between them. The released policy has completed the authors' walk-and-turn and dance-turns clips in earlier local trials, and longer custom clips have failed (see the [YAHMP guide](../integrations/yahmp/README.md)). This repository makes no claim that YAHMP tracks any imported InterHuman clip; on the one clip tested it did not keep both robots upright with either retargeter's reference. The automated tests check the written setups and use a stand-in retargeter to check that one reference is shared by PD and YAHMP setups. They do not run OmniRetarget, YAHMP or a simulation.

To run the optional real-import regression, set `INTERHUMAN_PKL` to a locally obtained clip and optionally `BLENDER` to the executable, then run `python -m pytest tests/test_motion_import.py -m external_assets --no-skips`. The ordinary import tests use generated data and a stand-in extractor; they do not require licensed assets.
