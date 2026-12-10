# Architecture and development

This page is a map of the code for contributors. It follows one trial from the command line to its saved outcome, names the module that owns each step, and lists the checks to run before a change. The contracts themselves are documented elsewhere: [setups](setups.md), [plugins](plugins.md), [static scenes](scenes.md), [outcomes](outcomes.md), and the [evaluation data contract](evaluation.md). Terms follow the [project vocabulary](vocabulary.md).

## One trial, step by step

`interactionbench run SETUP --run-id ID` passes through these stages in order:

| Stage | Code | What it does and what it hands on |
| --- | --- | --- |
| CLI | [`cli.py`](../src/interactionbench/cli.py) (`main`, `_run`) | Parses arguments, starts the optional live stream and viewer, calls `run_attempt`, prints the JSON result, and chooses the exit status. |
| Setup | [`setup.py`](../src/interactionbench/setup.py) (`load_setup`) | Reads and checks the setup document into an immutable `Setup`. Nothing is loaded or started. |
| Attempt receipt | [`outcomes.py`](../src/interactionbench/outcomes.py) (`reserve_outcome`, `update_attempt`, `finish_attempt`) | After the setup has loaded and before preparation starts, reserves `runs/<run-id>/` and writes `attempt.json`, so failed preparation is still recorded. A setup that cannot be read or checked fails before any directory or receipt exists. |
| Preparation | [`execution.py`](../src/interactionbench/execution.py) (`run_attempt`, `prepare`, `Prepared`) | Chooses and resolves the static scene ([`scenes.py`](../src/interactionbench/scenes.py): `choose_scene`, `resolve_scene`), checks that the simulation can realize its physical part, builds the simulation, and loads or retargets the reference ([`reference.py`](../src/interactionbench/reference.py)). The result is a `Prepared` that owns the simulation. |
| Environment | [`environment.py`](../src/interactionbench/environment.py) (`Environment`) | Takes over the simulation, creates the controllers, resets, and on each `step()` asks due controllers for commands, holds the others, advances the simulation once, and validates the interval ([`validation.py`](../src/interactionbench/validation.py)). It returns a `Transition` and knows nothing about files, viewers, or scenes. |
| Simulation | [`mujoco_simulation.py`](../src/interactionbench/mujoco_simulation.py) (built in), with [`mujoco_scene.py`](../src/interactionbench/mujoco_scene.py) (`StaticWorld`) for floor and static geometry; plugin simulations in `integrations/` | Owns engine state. Implements `reset`, `advance`, `get_state`, and `close` from [`api.py`](../src/interactionbench/api.py). |
| Controller | `_PD` in [`plugins.py`](../src/interactionbench/plugins.py) (built in); plugin controllers in `integrations/` | Receives an `Observation` and returns one command per actuated joint for the actors it owns. |
| Outcome | [`execution.py`](../src/interactionbench/execution.py) (`execute`, `_manifest`) and [`outcomes.py`](../src/interactionbench/outcomes.py) (`OutcomeWriter`) | Copies the resolved scene into the outcome, writes the manifest, stores every validated transition in `run.sqlite3`, closes the Environment, and stores the execution and cleanup results. |
| Live view | [`live.py`](../src/interactionbench/live.py) (`LiveStream`) and [`viewer.py`](../src/interactionbench/viewer.py) (`start_viewer`, `scene_announcement`) | Streams the scene message and sampled frames over local WebSocket to a viewer from a [registry](../integrations/godot/viewers.toml). The Godot project is in [`src/interactionbench/godot`](../src/interactionbench/godot/viewer.gd) (package data, so installed wheels can open viewers). |
| Inspect and replay | [`outcomes.py`](../src/interactionbench/outcomes.py) (`OutcomeReader`, `inspect_outcome`) and [`viewer.py`](../src/interactionbench/viewer.py) (`export_replay`, `launch`) | Read a saved outcome without a simulation engine, classify it, export its sampled frames as replay JSON, and open a viewer on it. |
| Replay hand-off | [`handoff.py`](../src/interactionbench/handoff.py) (`saved_replay`, `deliver_replay`) and [`live.py`](../src/interactionbench/live.py) (`offer_replay`) | After a viewed trial finalizes, export its replay once (staged, verified against the database) and offer it to `/handoff` viewers. |
| Evaluation (optional) | [`evaluation/`](../src/interactionbench/evaluation/__init__.py): `config` (schema), `context` (resolve and verify inputs), `engine` (the evaluator's pipeline), `artifacts` (identity, locks, records), `service` (`evaluate`, `run_and_evaluate`) | After the outcome is finalized and closed, measure it with the evaluator (`evalkit`, [capabilities](evaluator/capabilities.md)) into `evaluations/`. The execution core never imports it. |
| Results server (optional) | [`evaluation/server.py`](../src/interactionbench/evaluation/server.py), `catalog.py`, `webui.py`, `static_site.py`, `web_runtime.py`, `applying.py` | `interactionbench results`: catalog outcomes and evaluations, serve the evaluator's pages, replays and the browser 3D viewer; Apply computes a clip's evaluations again with an edited scenario (`applying`, in a child process, into the state folder). |

The evaluator itself is the `evalkit` package in [`src/evalkit`](../src/evalkit/__init__.py), migrated from the evaluation-metrics project with its configurations, web pages, tools and tests ([migration map](evaluator/migration-map.json), [capability matrix](evaluator/capabilities.md)). It is part of the wheel; its dependencies are the `evaluation`, `evaluation-web` and `evaluation-video` extras.

Two optional offline steps produce inputs for a setup. [`motion_import/`](../src/interactionbench/motion_import/__init__.py) implements `import-motion` and `retarget-setup` ([guide](motion-import.md)). `interactionbench prepare` runs only the preparation stage and saves the reference. [`onnx_capture.py`](../src/interactionbench/onnx_capture.py) is a helper for plugins that run ONNX policies.

## Ownership

- The `Prepared` returned by `prepare()` owns the simulation until `Prepared.environment()` transfers it. If the Environment cannot be built, it releases the controllers it already created and ownership stays with the `Prepared`; the simulation is released when the caller closes the `Prepared` or leaves its `with` block (as `run_attempt` does).
- The `Environment` owns the simulation and every controller it creates, and closes them exactly once: controllers in reverse creation order, then the simulation.
- `execute()` closes the Environment before it stores the result, and stores the cleanup result next to the execution result.
- The static scene goes to the simulation factory at preparation (physical part only) and to viewers through `execute()` (whole document). Controllers, retargeters, and the Environment never receive it.

## Distinctions to keep

**Scene assets and dynamic effects.** A static scene (floor material, collision proxies, rooms, lights) is data chosen by a setup or `run --scene`, and the same data goes to every simulation that supports it. Each engine realizes it with its own contact model and material combination rules, so numerical results for the same scene differ between engines. Dynamic effects such as the CoDance wrist springs ([`springs.py`](../integrations/codance/src/interactionbench_codance/springs.py)) and the salsa timed grasps (in the [worker](../integrations/interaction_graph/src/interactionbench_salsa/bullet_scene.py)) belong to the simulation that applies them. They are configured through that simulation's settings and saved as `effects` rows, not as scene data.

**Replay and reactive control.** Three different things are called replay:

- A kinematic actor, such as the CoDance partner ([`replay.py`](../integrations/codance/src/interactionbench_codance/replay.py)), follows recorded motion inside the simulation. It does not react to the other actor.
- A replay file from `interactionbench export` holds saved frames for viewers. Opening it runs no simulation.
- A reference is the desired motion that controllers track. It is not executed motion.

Reactive control is a controller that reads the latest simulated state each time it is due and chooses its commands from it. Kinematic replay and the reference do not adapt to that state. The physics engine still responds to contacts and forces on every simulated body; that response is simulation, not control.

**Execution completion and task success.** `completed` and `terminated` describe execution only. A terminated result carries the simulation's own `success` flag for its episode end, such as salsa's end of motion. No code in this repository decides whether an interaction task succeeded, and `task_result` is always `not_evaluated`.

## Plugin discovery

[`plugins.py`](../src/interactionbench/plugins.py) is the only place where selections in a setup become code. `controller_factory`, `simulation_factory`, `retargeter`, and `scene_provider` return the built-ins (`pd`, `mujoco`) or exactly one installed entry point from the `interactionbench.*` groups listed in the [plugin guide](plugins.md). A name registered by two distributions is rejected. `plugin_identity` and `package_identity` record which distribution and source files provided each selected plugin in the manifest.

Plugins are separate distributions with their own `pyproject.toml`, entry points, license, and tests:

| Directory | Registers |
| --- | --- |
| [`integrations/codance`](../integrations/codance/README.md) | `codance` controller, `codance-mujoco` simulation |
| [`integrations/interaction_graph`](../integrations/interaction_graph/README.md) | `interaction-graph-salsa` controller and simulation (the PyBullet scene runs in Docker) |
| [`integrations/yahmp`](../integrations/yahmp/README.md) | `yahmp` controller |
| [`integrations/gmr`](../integrations/gmr/README.md) | `gmr` retargeter |
| [`integrations/omniretarget`](../integrations/omniretarget/README.md) | `omni` retargeter (the solver runs in a separate Python environment) |
| [`examples/scene_plugin`](../examples/scene_plugin/README.md) | `walled-room` physical and `dance-studio` visual scene providers |

The core registers its own scene providers (`flat-floor`, `file`) in the root [`pyproject.toml`](../pyproject.toml) through the same mechanism. A plugin that is not installed in the active environment is invisible; reinstall it after changing its entry points.

## Development and verification

Install the repository packages editable from the root for the asset-free checks. This development recipe installs GMR without its heavy upstream solver dependencies; use the [GMR guide](../integrations/gmr/README.md) for a real solver environment.

```sh
python -m pip install -e '.[simulation,live,visuals,test]' -e ./integrations/codance \
  -e ./integrations/interaction_graph -e ./integrations/omniretarget -e ./integrations/yahmp \
  -e ./examples/scene_plugin
python -m pip install --no-deps -e ./integrations/gmr
ruff check src tests integrations examples conftest.py
ruff format --check src tests integrations examples conftest.py
mypy
python -m pytest -q -rs --no-skips -m "not external_assets and not godot and not docker"
```

The evaluator's tests are in [`tests/evaluator`](../tests/evaluator/conftest.py) (migrated unchanged in substance), and the integration's in `tests/test_evaluation*.py`, `tests/test_results_server.py`, `tests/test_web_runtime.py`, `tests/test_evaluator_tools.py` and `tests/test_migration.py`. Node runs the page tests. Set `MPLCONFIGDIR` to a writable folder when the home folder is read-only.

The last command is the asset-free release gate. `--no-skips`, defined in the root [`conftest.py`](../conftest.py), fails the session if any selected test is skipped. Core tests are in [`tests/`](../tests/test_environment.py) and each integration keeps its tests in `integrations/<name>/tests`. The CI workflow [`.github/workflows/verify.yml`](../.github/workflows/verify.yml) runs the same checks from built wheels and adds the jobs below.

Other tests are marked and need resources outside the repository:

| Marker | Needs | Run |
| --- | --- | --- |
| `godot` | Godot 4 via `GODOT` or `PATH`; the CoDance onboarding test also uses the installed CoDance plugin and downloads its pinned public inputs on first use. The browser viewer tests also need Godot 4.4.1, `GODOT_WEB_TEMPLATE` (its `web_nothreads_release.zip`) and, to run it, `CHROME` (a Chrome or Chromium executable) | `python -m pytest -m "godot and not external_assets"` |
| `external_assets` | `CODANCE_DEMO_DIR` (a staged waltz), `YAHMP_ASSET_DIR` (a folder with a staged G1 under `models/a`, the policy under `policies`, and the released motions under `source-npz`), `OMNI_FIXTURE_DIR` (an archived OmniRetarget reference), `SCENE_ROOM_ASSET` (the Great Drawing Room GLB), `INTERHUMAN_PKL` with the SMPL add-on installed (optionally `BLENDER`), `AVATAR_GLB` (a Biped-rigged avatar, together with Godot and `CODANCE_DEMO_DIR`) | `python -m pytest -m external_assets` |
| `docker` | A running Docker engine and `SALSA_UPSTREAM_DIR` | `python -m pytest -m docker` |

Tests carrying both `godot` and `external_assets` also need their documented research fixtures. A marked test whose required variable or executable is missing is skipped. Add `--no-skips` only when every resource the selected tests need is present. CI runs wheel checks on Python 3.12/3.13 for Windows, Linux and macOS, headless Godot and cold-cache humanoid onboarding on all three, plus a Linux reader-only job and the real Docker Salsa workflow.

For an end-to-end humanoid check, run the [CoDance demo](../integrations/codance/README.md#quick-start). Its models are bundled; pinned policy and motion downloads happen automatically on first use. With the [scene plugin](../examples/scene_plugin/README.md) installed, add `--scene examples/scene_plugin/studio` to the same demo command.
