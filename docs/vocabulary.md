# Project vocabulary

These definitions apply to the Python API, CLI, setup files, saved artifacts, and project documentation.

| Term | Meaning in InteractionBench | Current interface |
| --- | --- | --- |
| **Setup** | The inputs and configuration for a trial: actors/models, source or reference, controller, simulation, clock, and output location. | `Setup`, `load_setup()`, `interactionbench.setup.v1`; canonical filename `setup.json`. |
| **Static scene** | The fixed world around the actors, in two independently selected parts: the physical scene (floor material and static collision proxies, realized by a simulation) and the visual scene (what viewers draw, never simulated). Scene effects such as springs or grasps are not part of it. | `PhysicalScene`, `VisualScene`, `resolve_scene()`; setup `scene`, or a scene bundle chosen with `run --scene` (`choose_scene()`); plugin groups `interactionbench.physical_scenes` and `interactionbench.visual_scenes`. |
| **Simulation** | The engine-facing implementation that owns model state, advances dynamics, and reports contacts, effects, and actuator measurements where supported. | `Simulation`; `reset()`, `advance()`, `get_state()`, `close()`; plugin group `interactionbench.simulations`. |
| **Controller** | A component that receives observations and returns commands at its declared cadence. | `Controller`, `ControllerContext`, `Observation`; plugin group `interactionbench.controllers`. |
| **Environment** | The execution owner combining a simulation, controller instances, reference access, and control scheduling. | `Environment`; `reset()`, `step()`, `get_state()`, `close()`. |
| **State** | The immutable state cached by the latest reset or step. Reading it does not advance time or recompute contact measurements. | `SceneState`, `ActorState`, `get_state()`. |
| **Transition** | A validated simulation interval together with the applied commands, their issuing ticks, and the actors whose controllers updated. | `Transition` returned by `Environment.step()`. |
| **Reference** | The desired motion used for tracking, optionally produced offline by a retargeter. | `Reference`, `interactionbench prepare`, `reference.json`. |
| **Trial** | One attempt to execute a setup. Each trial has its own run ID and starts at tick zero if reset succeeds. Preparation or initialization failures are retained in the attempt receipt. | `run_attempt()`, `execute()`, `interactionbench run`. |
| **Trajectory** | A time-ordered sequence of motion or state data. Specify **reference trajectory** for desired motion and **executed trajectory** for observed motion. Saved intervals retain commands and measurements every tick; states are sampled at the configured cadence. | Reference tracks and `OutcomeReader.intervals()`; no separate `Trajectory` class. |
| **Outcome** | The saved artifact of a trial: its directory, attempt receipt, SQLite database when opened, reference when used, and failure diagnostics when present. The database keeps the filename `run.sqlite3`. | `OutcomeReader`, `OutcomeWriter`, `inspect_outcome()`, CLI `inspect` and `export`. |
| **Execution result** | The trial's execution status and cleanup result, stored inside its outcome. Completion does not establish task success. | `result.status`, `result.cleanup`, `result.task_result`. |
| **Evaluation task** | Defined inputs and success criteria for evaluating behavior. A setup alone does not define success criteria. | Evaluation terminology; no task schema or `Task` API is shipped. |
| **Grader** | Logic that checks an aspect of a trial against declared criteria and produces an evaluation result. | Evaluation terminology; no grader API is shipped. |
| **Evaluation harness** | Orchestration that executes evaluation tasks, invokes graders, and collects their results. | Evaluation terminology; no evaluation harness is shipped. |

**Outcome names the saved artifact in this project.** Use **execution result**, **final state**, or **evaluation result** for the corresponding information inside or derived from it. Do not use Outcome as a synonym for a success score.

The evaluation terms are informed by [Anthropic's evaluation terminology](https://www.anthropic.com/research/demystifying-evals-for-ai-agents), with the project-specific Outcome definition above. They define language, not additional implemented APIs. Every current trial result retains `task_result: "not_evaluated"`.

## Execution and storage

`prepare()` resolves a setup's static scene, simulation, and optional reference without creating its controllers. `Prepared.environment()` transfers the simulation to an Environment, which creates the controllers. `execute()` consumes validated transitions, saves the outcome, closes the Environment, and persists execution and cleanup results. A Prepared object supplies one Environment; it is not reused for another trial after ownership transfers.

`get_state()` is a no-argument read of cached state. It raises before reset and after close. The built-in MuJoCo, CoDance, and Salsa implementations use the same contract.

## Formats and compatibility

Version 0.3.0 uses the interfaces above without deprecated aliases or forwarding modules. When migrating input documents from releases before 0.2.0, regenerate setups with the current tools. The current CoDance demo prepares its setup automatically and needs no manual upstream export. New CoDance exports use `interactionbench.codance_export.v3` and `mujoco_options`; setup preparation also accepts v2 exports with explicitly unrecorded export-time lineage.

0.3.0 adds static scenes, detached ONNX policy capture, generated-reference provenance and an opt-in simulation output context. Setups and outcome databases from 0.2.0 remain supported, and existing simulation factory calling conventions are preserved: a setup without `scene` runs as before and exports `interactionbench.replay.v1`, and a simulation factory without `physical_scene_shapes` is called exactly as before. Two interfaces changed together: the live stream is now `interactionbench.live.v2`, which sends a `scene` message before the first frame (callers of `LiveStream` call `announce_scene()` before `publish()`, and `execute()` and `run_attempt()` accept `announce_scene`), and replays of outcomes with a scene use `interactionbench.replay.v2`. The Godot project in this release reads both replay versions and the v2 live stream. The plugin calling convention and distribution dependency requirements are separate: bundled plugin distributions require `interactionbench>=0.3,<0.4`. An older distribution with a `<0.3` requirement needs an updated release before it can be installed with this core.

Historical SQLite outcomes remain readable as stored through `OutcomeReader`; their metadata is not rewritten. This data compatibility does not restore removed Python APIs, setup fields, or plugin groups. See [Setups](setups.md), [Outcomes](outcomes.md), [Plugins](plugins.md), and the [evaluation data contract](evaluation.md).
