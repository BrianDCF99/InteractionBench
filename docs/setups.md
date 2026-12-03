# Setups

A setup is the JSON document that arranges one trial's inputs: robot model files, motion inputs, the controller and its settings, and the simulation with its fixed clock. The [project vocabulary](vocabulary.md) defines setup, trial, Environment, and Outcome consistently across interfaces. The [demo guides](../README.md#run-codance) include complete setups.

| Field | Meaning |
| --- | --- |
| `schema` | `interactionbench.setup.v1` |
| `actors` | Map from actor ID to its relative `model` path (MJCF for the built-in simulation) and optional three-number world `translation` |
| `controller` | Object with a `name` and optional `settings` |
| `simulation` | Integer `timestep_ns` and `ticks`. Optional `sample_every` sets pose and state cadence. Optional `commit_every` (default 64) sets how many ticks may be lost if the process dies. Optional `name` selects the simulation implementation and optional `settings` configures it. Without a `name` the built-in `mujoco` simulation is used, which accepts no settings. |
| `reference` | Optional prepared joint-space motion file |
| `source` | Optional input path understood by the selected retargeter or controller |
| `retargeter` | Optional installed plugin with a `name` and optional `settings`. Requires `source`. |
| `grouping` | `together` by default. `per_actor` creates one fresh controller instance per actor with the same plugin and settings. |
| `scene` | Optional static scene with an independent `physical` part (floor material, static collision proxies) and `visual` part (room assets, floor appearance, background, lights), each a plugin `name` with optional `settings`. Omitted parts keep the simulation's own floor and the viewer's built-in world. `interactionbench run --scene BUNDLE` or `--scene none` replaces it for one trial without editing the setup. See [static scenes](scenes.md). |
| `seed` | Nonnegative integer delivered to controller and simulation factories |
| `runs` | Optional parent directory for outcomes, relative to the setup, default `runs` |

For example, a setup that selects the CoDance simulation carries its clock and its selection in one block:

```json
"simulation": {
  "timestep_ns": 5000000,
  "ticks": 1940,
  "sample_every": 4,
  "name": "codance-mujoco",
  "settings": {"partner_replay": "assets/partner-replay.npz"}
}
```

`interactionbench.setup.load_setup(path)` parses and checks a setup without loading a simulation. Unknown fields are rejected. Documents written for InteractionBench releases before 0.2.0 use a different schema and are not read; generate them again with the current setup scripts.

The built-in MuJoCo simulation expects each model and its dependencies in a dedicated directory beside the setup. Model identity includes the entry point and every file in its directory. Each controlled joint is a named scalar hinge with one named unit-gear torque motor. Floating bases and unactuated joints can be observed. The simulation supplies a shared floor and applies joint torque limits. A model's named floor plane is replaced by the shared floor, whose material and surrounding static geometry come from the setup's physical scene when it selects one. Gravity compensation, model plugins, external file references, and embedded mocap bodies are rejected by this model profile. A simulation plugin documents its own model profile and supported commands.

An actor's `translation` is added once to its floating root at reset, so references and configured initial states are written in the model's own frame and saved configurations are world coordinates. Scene-specific simulations document their own placement rules; the CoDance simulation applies the same convention to both actors.

## Motion inputs

A precomputed reference is JSON with schema `interactionbench.reference.v1`, strictly increasing `times_ns` starting at zero, and an `actors` map. Each actor entry has `model_sha256`, `qpos`, and `qvel`. The two arrays contain one full vector per timestamp. Configurations follow the model's MuJoCo coordinate order and use unit WXYZ quaternions for free or ball joints. Joint coordinates are in radians. Velocities follow MuJoCo's tangent-space layout. The Environment interpolates positions, quaternions, and velocities within the clip. After the final timestamp it holds the pose and sets reference velocity to zero.

A reference may carry a `provenance` object (`interactionbench.reference-provenance.v1`) describing how it was produced: the source file and hash, the retargeter or converter with its settings and code identity, and the target model hashes. `interactionbench prepare` writes it for retargeted references, and individual setup generators may supply it. Every trial using a reference copies it into its outcome's `reference.json`. When an `import-receipt.json` from `interactionbench import-motion` sits beside the source, `source.import` records the receipt hash and, if the receipt lists the source with the same hash, the raw input's identity and the import record. A reference without provenance is an imported reference whose regeneration recipe is not recorded.

A source file can instead be processed by a retargeter. Use `interactionbench prepare retarget.json prepared.json` to save a reusable reference. To use it across controller setups, set `reference` to that file and omit `retargeter`. An integrated controller can use `source` directly without a prepared reference.

## Local setup layout

Keep a setup and its assets in one directory under the ignored `runs/` tree. Paths in a setup are relative to the setup file. This example uses an offline retargeter and the default outcome directory.

```text
runs/my-clip/
  import/                    # Output of interactionbench import-motion
  source/
    joint-motion.json        # Prepared input for GMR or OmniRetarget
    source-model.xml         # Paired primitive source model, used by OmniRetarget
    import-receipt.json      # Raw-input record from the import
  models/
    g1/                      # MJCF and its meshes
  retarget.json              # Setup with source and retargeter entries
  reference.json             # Reusable result from prepare, with provenance
  setup.json                 # Setup with reference and controller entries
  rooms/ballroom/            # Optional visual scene document, its GLB, and license
  runs/.scene-assets/        # Verified downloads for bundles chosen with run --scene
  runs/<run-id>/             # One saved outcome per trial
    attempt.json             # Attempt receipt, present even for failed preparation
    reference.json           # Exact reference used by this trial
    scene/                   # Resolved static scene and verified asset copies, if selected
    run.sqlite3              # Outcome database: manifest, result, timing, intervals
    diagnostics.log          # Tracebacks, only after a failure
    replay.json              # Optional export for Godot
  evaluations/<run-id>/      # Suggested location for future evaluation outputs
```

For a paired InterHuman PKL that you downloaded, run `interactionbench import-motion` and `interactionbench retarget-setup` as described in [Importing raw InterHuman motion](motion-import.md). They write the `interactionbench.joint-motion.v1` file and source model that the GMR and OmniRetarget plugins read, copy them into `source/` with the import receipt, and write `retarget.json` and `setup.json`. The controller in those setups is chosen separately from the retargeter with `--controller`, `--controller-settings` and `--grouping` (default: built-in `pd`), and one prepared reference can be tracked by several controllers. See [Track an OmniRetarget reference with YAHMP](motion-import.md#track-an-omniretarget-reference-with-yahmp). Joint motion from another tool can be placed at `source/joint-motion.json` by hand; set `source` in `retarget.json` to it. Then run:

```sh
interactionbench prepare runs/my-clip/retarget.json runs/my-clip/reference.json
```

Set `reference` in `setup.json` to `reference.json` and use a new run ID. Keep `source` in the setup if you want the prepared motion's path and hash saved alongside the reference. You can also run `retarget.json` directly and let `run` prepare the reference for that trial.

```sh
interactionbench run runs/my-clip/setup.json --run-id first
interactionbench inspect runs/my-clip/runs/first
interactionbench export runs/my-clip/runs/first runs/my-clip/runs/first/replay.json
```

Attach a [Godot viewer](outcomes.md#viewer-format) to display simulated poses while the trial is saved, or open the exported replay afterwards. Use the same run ID for any later evaluation output so it can be associated with the corresponding outcome. The [evaluation data contract](evaluation.md) documents the files an evaluator receives.

## Joint PD baseline

`pd` tracks a prepared reference's position and velocity for each actuated joint. It accepts nonnegative `kp` and `kd` and a positive `period_ticks`.

A run ID must be unique within the setup's outcome directory; a second attempt with the same ID is rejected before anything is prepared. Each trial starts at tick zero. The source and model files should stay available alongside the outcome for reproducibility. See [Outcomes](outcomes.md).
