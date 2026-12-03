# Plugins

InteractionBench loads entry points from installed Python distributions. The host resolves the setup and provides typed state and target records. Plugins run as local code under the user's account. Install them from sources you trust. The [CoDance](../integrations/codance/README.md) and [YAHMP](../integrations/yahmp/README.md) integrations are complete, installable controller plugins.

| Entry-point group | Selected by | Interface |
| --- | --- | --- |
| `interactionbench.controllers` | `controller.name` | Factory returning a `Controller` |
| `interactionbench.retargeters` | `retargeter.name` | Callable returning a `Reference` |
| `interactionbench.simulations` | `simulation.name` | Factory returning a `Simulation` |
| `interactionbench.physical_scenes` | `scene.physical.name` | Callable returning a `PhysicalScene` ([static scenes](scenes.md)) |
| `interactionbench.visual_scenes` | `scene.visual.name` | Callable returning a `VisualScene` ([static scenes](scenes.md)) |

The built-in names `pd` (controller) and `mujoco` (simulation) need no entry point. The core distribution registers its scene providers (`flat-floor` and `file`) as ordinary entry points. The [example scene plugin](../examples/scene_plugin/README.md) registers an independent physical and visual provider.

## Controller

Register a factory under `interactionbench.controllers`. The factory takes a `ControllerContext` and settings dictionary. It validates the actor models and creates a controller for the assigned group. The `Environment` calls the factory once per group, so `grouping: per_actor` yields one fresh instance per actor.

A controller declares `period_ticks`, implements `reset(state)`, and implements `step(observation)`. Each step returns exactly one complete command per actuated joint for every actor it owns. Use an `Effort` command for a torque or an `Impedance` command for target position, target velocity, gains, and optional feedforward. A `JointOrientation` command gives a unit WXYZ orientation target for a spherical joint. The simulation owns that joint's tuning. The built-in MuJoCo simulation rejects `JointOrientation`. Before the simulation advances, the Environment rejects output that names other actors or joints, uses another command type, or holds non-finite numbers; the simulation then validates engine-specific limits for the complete batch and applies its actuator limit once per simulation step. A controller may also implement `close()`, which the Environment calls once when the trial ends.

A controller may expose a `provenance` attribute: a JSON object identifying everything it consumed, such as checkpoint hashes, runtime providers, and gains. It is stored in the outcome manifest under `controllers`. Two trials whose inputs differ must produce different provenance; a checkpoint replaced at the same path must change its hash.

The observation contains the latest validated scene state and the reference sampled at that tick. If a reference is loaded, `ControllerContext.sample_reference` also returns targets for all actors at a requested time in nanoseconds. A simulation can attach named vectors to `ActorState.sensors`. The default is empty. A source-conditioned controller can load its input from `ControllerContext.source`. Policy-specific observation history, normalization, and checkpoint interpretation belong in the plugin.

## Retargeter

Register a callable under `interactionbench.retargeters`. It receives `(request, settings, root)` with a source path, actor models, and setup directory. Return a validated `Reference` covering every target actor. Put solver-specific provenance in `Reference.provenance` (solver identity and revision, solver model hashes, settings, diagnostics); preparation wraps it with the source hash, the plugin identity, and the target model hashes under `interactionbench.reference-provenance.v1`. The callable can solve actors together or independently. Document the input format, shared time origin, and interaction constraints your implementation handles. The [setup guide](setups.md) defines the reference format.

## Simulation

Register a factory under `interactionbench.simulations` and select it with `simulation.name` in the setup. The factory receives `(actors, timestep_ns, seed, settings, root)` with the setup's `simulation.settings` and returns a `Simulation` (`interactionbench.api.Simulation`). A factory that realizes static collision geometry declares `physical_scene_shapes` and also accepts the keyword `physical_scene`, a validated `PhysicalScene`; it is passed only when the setup selects a physical scene, and preparation rejects a physical scene for a factory without the declaration before calling it. See [static scenes](scenes.md#simulation-support). Simulations never receive the visual scene. A simulation exposes `models` for exactly the configured actors. It also exposes `metadata`, a JSON object with string `engine` and `version` entries and a `capabilities` object that is stored in the outcome manifest. It implements `reset(targets)`, `advance(commands)`, `get_state()`, and `close()`.

`get_state()` takes no arguments and returns the immutable `SceneState` cached by the latest successful `reset` or `advance`. It must never step, run a new forward solve, move a kinematic actor, replace contact, effect, or effort evidence, or change time. It raises `InteractionBenchError` before the first reset and after `close()`; `reset` and `advance` also raise after `close()`, and `close()` itself is idempotent.

Ownership is explicit. `prepare()` resolves the static scene first, then builds the simulation and closes it if reference preparation fails. Otherwise the returned `Prepared` owns it until `Prepared.environment()` creates the trial's `Environment`, which then owns the simulation and the controllers it creates and closes all of them exactly once (controllers in reverse creation order, then the simulation). `execute()` does this for you. A `Prepared` serves one trial. Use it as a context manager or call `close()` if you never execute it.

`capabilities` declares three keys from `interactionbench.api.CAPABILITIES`:

| Key | Values | Meaning |
| --- | --- | --- |
| `effort_receipts` | `per_tick`, `none` | Whether every step carries an `AppliedEffort` for every actuated joint, or no receipts at all |
| `contact_observation` | `solver_step`, `interval_endpoint` | Whether each step's contacts cover the whole interval or are read once after the last substep |
| `external_effects` | `per_tick`, `none` | Whether every step lists the prescribed forces and engine constraints it applied, or the simulation applies none |

The Environment validates every reset and step against the models and these declarations before the outcome writer stores it: tick and time, actor coverage, configuration and velocity widths, finite values, unit quaternions, body pose coverage, contact rows, effect rows, and effort receipts. A simulation that reports data outside its declaration fails the trial at that tick, and `last_verified_tick` stops at the previous interval. Record the identity of every input the simulation consumed (replay files, scene files, images) in `metadata` so the manifest can reproduce the trial.

Each `advance` returns a `Step` whose state is one tick later. `state.contacts` must come from the solve that produced the interval, captured before any further forward pass or kinematic update. `effects` lists `ExternalEffect` rows for active springs or constraints. A simulation can end the episode by setting `Step.termination` to `Termination(success, reason)`. That step is saved, sampled, and published, and the trial then finishes with status `terminated`.

Reject settings whose meaning you have not implemented. Validate a whole command batch before mutating engine state so that a rejected batch leaves the simulation exactly as it was.

## Environment

`interactionbench.environment.Environment` is the trial's owner. `reset(on_reset=...)` resets the simulation to the reference start, validates the state, hands it to `on_reset` (the outcome writer stores tick zero there), and then resets every controller's history. `step()` asks only the controllers whose period divides the current tick for new commands, validates them, holds the last command of every other actor, advances the simulation once with the complete batch, validates the interval, and returns a `Transition` with the `Step`, the applied `commands`, their issuing `command_ticks`, and the `controlled` actors. `get_state()` returns the latest validated state without touching the simulation. The Environment has no scene, reward, or evaluator of its own: a setup's static scene reaches the simulation at preparation and the viewers through `execute()`, never the Environment or its controllers. Every actor in a setup uses the same controller plugin.

## Static scene providers

Register a callable `provider(settings, directory)` under `interactionbench.physical_scenes` or `interactionbench.visual_scenes`. `directory` is the setup's folder, or the bundle's folder when a [scene bundle](scenes.md#run-any-setup-in-a-scene-bundle) selects the provider at run time. It returns a `PhysicalScene` or `VisualScene` from `interactionbench.scenes`, whose constructors validate units, shapes, poses, materials, colors, and asset paths. The two parts are selected and hashed separately, so a provider of one part never depends on the other. Providers must not depend on the controller, retargeter, or actor joint names. The [static scene guide](scenes.md) documents the contracts and the built-in providers.

## Implementations

[YAHMP](../integrations/yahmp/README.md) selects a controller with the built-in MuJoCo simulation. The [Salsa setup](../integrations/interaction_graph/salsa.json) selects both an Interaction Graph controller and a PyBullet simulation. The [CoDance guide](../integrations/codance/README.md) selects its own MuJoCo simulation with a kinematic partner. [GMR](../integrations/gmr/README.md) and [OmniRetarget](../integrations/omniretarget/README.md) register retargeters. The [example scene plugin](../examples/scene_plugin/README.md) registers scene providers. The [scope page](scope.md) lists what each one supports.

## Simulation output paths

A factory that writes worker logs or similar runtime files declares `accepts_simulation_output = True` and accepts the keyword `simulation_output`, an `interactionbench.api.SimulationOutput`. Its `root` is the setup directory and `runs` is the resolved configured Outcome parent. Store runtime files under `runs` and use `simulation_output.relative(path)` for setup-relative metadata. This output context is separate from physics settings. Factories without this declaration keep their existing calling convention.
