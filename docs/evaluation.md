# Evaluation handoff

This page describes what the current InteractionBench program reads and writes. It covers experiment inputs, run outputs, and the stable formats a finalized run provides.

## Produce two runs

Start from the root of a fresh clone with Python 3.12 or later. The demo generates its own MJCF models and reference motion.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install '.[simulation]'
interactionbench make-demo runs/demo
interactionbench run runs/demo/track.json --run-id tracking
interactionbench run runs/demo/zero.json --run-id passive
interactionbench inspect runs/demo/runs/tracking
interactionbench inspect runs/demo/runs/passive
```

Both runs use the same generated reference and save a copy in their run directories. The tracking run uses PD control, and the passive run sends zero torque.

## Experiment inputs

An experiment is a JSON document with schema `interactionbench.experiment.v1`. The core resolves its model, source, reference, and run paths relative to the experiment file's directory.

- `actors` maps each actor ID to a `model` path and an optional world `translation`. The default MuJoCo backend uses MJCF.
- `source` is an optional raw motion file. Its format belongs to the retargeter or controller plugin that reads it.
- `reference` is an optional prepared reference in `interactionbench.reference.v1`.
- `controller` names the controller and its settings.
- `simulation` sets integer `timestep_ns`, `ticks`, optional `sample_every`, and optional `physics`.

See [experiments](experiments.md) for every field.

## Run outputs

`interactionbench run` prints a JSON summary of the finalized result on stdout. The run directory defaults to `runs/RUN_ID` beside the experiment, and the experiment's `runs` field can change the parent directory. It contains these files.

- `run.sqlite3` holds the manifest, the result, and one record per interval.
- `reference.json` is present when the run used a reference.

Carry the finalized `run.sqlite3` and the optional `reference.json`. Raw source files and model bundles are supplied separately as needed. The manifest records their paths relative to the experiment root, along with their hashes.

## Stable formats

| Schema | File |
| --- | --- |
| `interactionbench.run.sqlite.v1` | `run.sqlite3` |
| `interactionbench.reference.v1` | `reference.json` and prepared references |
| `interactionbench.replay.v1` | Exported replay JSON |

## Recording layout

`interactionbench.recording.RunReader` is available with the base install, `python -m pip install .`. Its `metadata()` method returns the manifest and result. Its `intervals()` method yields one record per tick in order.

### SQLite layout

The database has a `run` table holding the manifest and result, and a `step` table with one row per tick. JSON columns in `step` carry the following.

- `state` is nullable. When present it has `tick`, `time_s`, and an `actors` map. Each actor has `configuration`, `velocity`, `body_poses`, and an optional `sensors` map that appears only when the backend reports sensor values.
- `contacts` is a list. Each contact has `body_a`, `body_b`, `point`, `normal`, and `force_on_b`. Actor body names have the form `actor_id/body_name`. The point, normal, and force are in world coordinates, with the normal pointing from A toward B and the force acting on B.
- `commands` maps each actor to the issuing `tick` and its per-joint `joints` values.
- `efforts` maps actors and joints to `requested`, `accepted`, and `measured` actuator effort. An empty object contains no effort receipts.

### Time, units, and frames

The time of tick `t` is `t * timestep_ns` nanoseconds. Reference samples sit at `reference.times_ns`. Lengths are metres, joint angles are radians, torques are newton metres, and forces are newtons. Quaternions are WXYZ. Body poses have the form `[x, y, z, qw, qx, qy, qz]` in a right-handed Z-up world.

### Reference

The reference stores a shared `times_ns` array and an `actors` map. Each actor has a `model_sha256` and one full `qpos` and `qvel` vector per reference sample, ordered by the actor's model. The corresponding sampled rollout fields are `configuration` and `velocity`.

### Ticks and sampling

Tick zero records reset. Its contacts, commands, and efforts are empty. Each later row describes the interval ending at that tick. Commands and contacts are recorded for every advanced interval. `sample_every` controls which ticks carry a sampled `state`. The final configured tick, or the tick where the backend terminated the episode, is always sampled. A run that fails can end on an unsampled tick.

### Manifest

For each actor, `manifest.models` records the model hash, `nq`, `nv`, the joint coordinate indices for each actuator, and the body names. The manifest also records `experiment.source` with its `source_sha256`, and `reference_sha256` when a reference was used.

### Result

The result's `status` describes execution. `completed` means the runner reached its configured tick limit. `terminated` means the backend ended the episode and returned a `termination` object with `success` and `reason`. The runner can also report `failed` or `cancelled`. The result includes `last_verified_tick`, which can be null if reset was never recorded, and `task_result`, currently `not_evaluated`.
