# Experiments

An experiment document combines robot model files, motion inputs, controller settings and a fixed physics clock. Run `interactionbench make-demo runs/demo` to generate a complete example.

| Field | Meaning |
| --- | --- |
| `schema` | `interactionbench.experiment.v1` |
| `actors` | Map from actor ID to its relative `model` path (MJCF for the default backend) and optional three-number world `translation` |
| `controller` | Object with a `name` and optional `settings` |
| `simulation` | Integer `timestep_ns` and `ticks`. Optional `sample_every` sets pose and state cadence. Optional `physics` selects a backend with a `name` and optional `settings`. The default is the built-in `mujoco`, which accepts no settings. |
| `reference` | Optional prepared joint-space motion file |
| `source` | Optional input path understood by the selected retargeter or controller |
| `retargeter` | Optional installed plugin with a `name` and optional `settings`. Requires `source`. |
| `grouping` | `together` by default. `per_actor` creates one fresh controller instance per actor. |
| `seed` | Nonnegative integer delivered to controller factories |
| `runs` | Optional output directory relative to the experiment, default `runs` |

The built-in MuJoCo backend expects each model and its dependencies in a dedicated directory beside the experiment. Model identity includes the entry point and every file in its directory. Each controlled joint is a named scalar hinge with one named unit-gear torque motor. Floating bases and unactuated joints can be observed. The simulator supplies a shared floor and applies joint torque limits. A model's named floor plane is replaced by the shared floor. Gravity compensation, model plugins, external file references, and embedded mocap bodies are rejected by this model profile. A physics plugin documents its own model profile and supported commands.

## Motion inputs

A precomputed reference is JSON with schema `interactionbench.reference.v1`, strictly increasing `times_ns` starting at zero, and an `actors` map. Each actor entry has `model_sha256`, `qpos`, and `qvel`. The two arrays contain one full vector per timestamp. Configurations follow the model's MuJoCo coordinate order and use unit WXYZ quaternions for free or ball joints. Joint coordinates are in radians. Velocities follow MuJoCo's tangent-space layout. The runner interpolates positions, quaternions, and velocities within the clip. After the final timestamp it holds the pose and sets reference velocity to zero.

A source file can instead be processed by a retargeter. Use `interactionbench prepare experiment.json prepared.json` to save a reusable reference. To use it across controller experiments, set `reference` to that file and omit `retargeter`. An integrated controller can use `source` directly without a prepared reference.

## Built-in controllers

- `pd` uses the reference's position and velocity for each actuated joint. It accepts nonnegative `kp`, `kd`, and positive `period_ticks`.
- `zero` applies literal zero torque. It accepts `period_ticks` and can use a reference to set the same initial state as a tracking run.

A run ID must be unique within the configured run directory. Each episode starts at tick zero. The source and model files should stay available alongside the run for reproducibility. [Recording guide](recordings.md)
