# Evaluation data contract

This page describes what the current InteractionBench program reads and writes. It covers setup inputs, outcome files, and the stable formats a finalized trial provides. The [project vocabulary](vocabulary.md) defines trial, trajectory, Outcome, execution result, task, grader, and evaluation harness. InteractionBench does not score tasks: every result reports `task_result: "not_evaluated"`, and the [scope page](scope.md) lists what outcomes can and cannot support.

## Produce an outcome with a reference

Follow the [YAHMP setup guide](../integrations/yahmp/README.md#run-the-released-walk-and-turn-and-dance-turns-motions) to generate the Walk and Turn setup. From the repository root, run:

```sh
interactionbench run runs/yahmp/walk-turn.json --run-id evaluation
interactionbench inspect runs/yahmp/runs/evaluation
```

The outcome directory contains the exact reference and the simulated result. Scene-specific integrations may use their own reference assets. For example, Salsa reads the authors' BVHs inside its simulation, so the outcome directory contains the database and the setup continues to reference the upstream files.

## Setup inputs

A setup is a JSON document with schema `interactionbench.setup.v1`. The core resolves its model, source, reference, and outcome paths relative to the setup file's directory.

- `actors` maps each actor ID to a `model` path and an optional world `translation`. The built-in MuJoCo simulation uses MJCF.
- `source` is an optional raw motion file. Its format belongs to the retargeter or controller plugin that reads it.
- `reference` is an optional prepared reference in `interactionbench.reference.v1`.
- `controller` names the controller and its settings.
- `simulation` sets integer `timestep_ns`, `ticks`, optional `sample_every`, optional `commit_every`, and the optional simulation `name` and `settings`.

See [setups](setups.md) for every field.

## Outcome files

`interactionbench run` prints a JSON summary of the finalized result and the outcome path on stdout. The outcome directory defaults to `runs/RUN_ID` beside the setup, and the setup's `runs` field can change the parent directory. It contains these files.

- `attempt.json` records the attempt: when it started, which phase it reached, how it ended, and how cleanup went. It exists even when preparation failed before any database was opened.
- `run.sqlite3` holds the manifest, the result, the timing, and one record per interval.
- `reference.json` is present when the trial used a reference, including its provenance block when the reference carried one.
- `scene/` is present when the setup selected a [static scene](scenes.md): the resolved `scene.json` and verified copies of its visual assets.
- `diagnostics.log` holds tracebacks of failures.

Carry the finalized `run.sqlite3`, `attempt.json`, and the optional `reference.json` and `scene/`. Raw source files and model bundles are supplied separately as needed. Their setup paths are relative to the setup root and their hashes are recorded. Receipts and plugin diagnostics also contain local process and installation information; see [local execution metadata](outcomes.md#local-execution-metadata). Use `interactionbench inspect` or `inspect_outcome()` before evaluating a directory. Finalized execution results may be `completed`, `terminated`, `failed` or `cancelled`; `unfinished` identifies a non-finalized execution, and initialization failures have a receipt but no finalized execution result. Choose the statuses appropriate to your evaluator. Execution completion does not establish interaction success.

## Stable formats

| Schema | File |
| --- | --- |
| `interactionbench.setup.v1` | Setup documents such as `setup.json` and `retarget.json` |
| `interactionbench.outcome.sqlite.v3` | `run.sqlite3` written by this release (the reader also returns `interactionbench.run.sqlite.v1` and `v2` databases as stored) |
| `interactionbench.attempt.v2` | `attempt.json` (the reader also returns `interactionbench.attempt.v1` receipts as stored) |
| `interactionbench.reference.v1` | `reference.json` and prepared references, optionally with a `provenance` object |
| `interactionbench.reference-provenance.v1` | The `provenance` object inside a reference |
| `interactionbench.replay.v1` | Exported replay JSON of an outcome without a scene |
| `interactionbench.replay.v2` | Exported replay JSON with an embedded scene and its asset folder |
| `interactionbench.scene.v1` | `scene/scene.json`: the resolved static scene |
| `interactionbench.physical_scene.v1`, `interactionbench.visual_scene.v1` | Static scene parts, as saved and as read by the `file` providers |

Use an outcome directory containing `run.sqlite3` with one of the supported schemas above. Other directory layouts are not supported. See [outcomes saved before 0.2.0](outcomes.md#outcomes-saved-before-020) for the field names older databases carry.

## Outcome layout

`interactionbench.outcomes.OutcomeReader` is available with the base install, `python -m pip install .`. Its `metadata()` method returns the manifest and result, `timing()` the wall-clock measurements, `last_durable_tick()` the last committed interval, and `intervals()` yields one record per tick in order.

### SQLite layout

The database has a `run` table holding the manifest, result, and timing, and a `step` table with one row per tick. JSON columns in `step` carry the following.

- `state` is nullable. When present it has `tick`, `time_s`, and an `actors` map. Each actor has `configuration`, `velocity`, `body_poses`, and an optional `sensors` map that appears only when the simulation reports sensor values.
- `contacts` is a list. Each contact has `body_a`, `body_b`, `point`, `normal`, and `force_on_b`. Actor body names have the form `actor_id/body_name`; MuJoCo floor contacts name `world`, Salsa floor contacts name `floor`, and contacts with a physical scene's static objects name `scene:<object id>`. The point, normal, and force are in world coordinates, with the normal pointing from A toward B and the force acting on B. The manifest's `simulation.capabilities.contact_observation` says whether the list covers the whole interval (`solver_step`) or is read once at the interval's end (`interval_endpoint`).
- `effects` is a list of external effects: configured springs (`prescribed_wrench`) and engine constraints (`fixed_constraint`), each with `effect_id`, `kind`, `actor`, `body`, `active`, optional world `force`, `torque`, and `point`, and a `detail` object. Contact and compliance analyses must account for these before attributing motion to learned control or rigid contact.
- `commands` maps each actor to the issuing `tick` and its per-joint `joints` values.
- `efforts` maps actors and joints to `requested`, `accepted`, and `measured` actuator effort. The manifest's `simulation.capabilities.effort_receipts` says whether receipts exist (`per_tick`) or are unavailable (`none`). Never treat an unavailable receipt as zero.

### Time, units, and frames

The time of tick `t` is `t * timestep_ns` nanoseconds. Reference samples sit at `reference.times_ns`. Lengths are metres, joint angles are radians, torques are newton metres, and forces are newtons. Quaternions are WXYZ. Body poses have the form `[x, y, z, qw, qx, qy, qz]` in a right-handed Z-up world. An actor's configured `translation` is already applied to its saved configuration and poses; references, replays, and configured initial states are expressed in each model's own frame.

### Reference

The reference stores a shared `times_ns` array and an `actors` map. Each actor has a `model_sha256` and one full `qpos` and `qvel` vector per reference sample, ordered by the actor's model. The corresponding sampled rollout fields are `configuration` and `velocity`. The shipped retargeters and setup generators write a `provenance` object naming the source file and its hash, the solver or converter with its settings and code identity, and the target model hashes. A reference without provenance is an imported reference whose recipe was not recorded. The manifest stores `reference_sha256` (the whole document) and `reference_motion_sha256` (the numbers only), so identical motions with different provenance are distinguishable.

### Ticks and sampling

Tick zero is the reset. Its commands and efforts are empty; its contacts are whatever the simulation reported at reset. Each later row describes the interval ending at that tick. Commands, contacts, and effects are saved for every advanced interval. `sample_every` controls which ticks carry a sampled `state`. The final configured tick, or the tick where the simulation terminated the episode, is always sampled. A trial that fails can end on an unsampled tick. Every interval, sampled or not, was validated against the model descriptors and the declared capabilities before it was certified.

### Manifest

For each actor, `manifest.models` records the model hash, `nq`, `nv`, the joint coordinate indices and effort limit for each actuator, the body names, and the quaternion indices. The manifest also records `setup` (the setup document as written) and `setup_sha256`, `setup.source` with its `source_sha256`, `reference_sha256`, `reference_motion_sha256`, and `reference_provenance` when a reference was used, the `simulation` metadata with its `capabilities`, the `plugins` identities (distribution, version, source hash, entry point), the static `scene` identity when one was selected, the `interactionbench` package identity, `dependencies` versions, and `controllers` with each controller group's provenance.

### Result

The result's `status` describes execution. `completed` means the Environment reached its configured tick limit. `terminated` means the simulation ended the episode and returned a `termination` object with `success` and `reason`. A trial can also end `failed` or `cancelled`, each with a `failure` object naming the error type, the phase, and the diagnostics file. The result includes `last_verified_tick`, which can be null if reset was never saved, `cleanup` with the status of releasing the controllers and simulation, and `task_result`, currently `not_evaluated`. No task or grader definition ships with InteractionBench.
