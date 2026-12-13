# Evaluation data contract

This page describes what the current InteractionBench program reads and writes. It covers setup inputs, outcome files, and the stable formats a finalized trial provides, then the evaluator that measures saved outcomes: [evaluating an outcome](#evaluate-an-outcome), [evaluating right after a trial](#evaluate-after-a-trial) and [browsing results](#browse-results). The [project vocabulary](vocabulary.md) defines trial, trajectory, Outcome, execution result, task, grader, and evaluation harness. The evaluator computes metrics; it never decides task success: every execution result keeps `task_result: "not_evaluated"`, and the [scope page](scope.md) lists what outcomes can and cannot support.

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

## Evaluate an outcome

The evaluator (`evalkit`, from the evaluation-metrics project) is installed with the package; its dependencies are optional extras, each the smallest set for what it does:

| Extra | Adds | For |
| --- | --- | --- |
| `evaluation-core` | PyYAML, matplotlib | the `evalkit` commands (forward kinematics says it needs MuJoCo), `interactionbench metrics`, charts and page builders, `interactionbench results` for saved evaluations, serving a built page (`evalkit-tool ib-demo serve`) |
| `evaluation` | the core plus MuJoCo, Pillow | `interactionbench evaluate`, `run --evaluate`, the results server's evaluation jobs, rendered frames |
| `evaluation-web` | the evaluation extra plus trimesh, SciPy | the browser viewer's model meshes and the offline Godot web builds |
| `evaluation-video` | Pillow, imageio-ffmpeg | labelled video composites (`evalkit-tool make-composites`) only |

Help, `evalkit-tool --print-path` and the patch dry run (`evalkit-tool ib-godot`) need none of them; a command whose extra is missing says which one to install.

```sh
python -m pip install 'interactionbench[evaluation]'
interactionbench evaluate runs/yahmp/runs/evaluation --config g1-handshake.yaml
```

From Python, `interactionbench.evaluation.evaluate(outcome_directory, evaluation_config)` does the same and returns an `EvaluationResult` (status, whether it was reused, identity, folder, record). The configuration is a JSON or YAML document with schema `interactionbench.evaluation-config.v1`; two annotated examples are installed with the package in `interactionbench/evaluation/examples/` ([G1 handshake](../src/interactionbench/evaluation/examples/g1-handshake.yaml), [own files](../src/interactionbench/evaluation/examples/own-scenario.yaml)).

| Field | Meaning |
| --- | --- |
| `name` | Names the result folders and the evaluation set in `results` (letters, digits, `_`, `-`, `.`). |
| `robot` | Robot profile: a packaged name (`g1`, `g1_mjlab`, `synthetic`) or a YAML file. Required. |
| `scenario` / `clips_config` | A packaged scenario (`handshake`, `hug`, `dance`, `reach`) or a scenario YAML file; or a clips catalogue mapping clip labels to scenarios (scenario files it names are read relative to it). Default: the packaged catalogue. |
| `clip`, `method` | Labels of the evaluated clip and retargeting method. Default clip: the human import's source name and the first digits of its motion hash, so trials of the same motion with different controllers share a clip. Default method: `ib_` and the retargeter recorded in the reference. |
| `human.import`, `human.fps` | The import folder (`joint-motion.json`, `import-receipt.json`) the reference was retargeted from, and the evaluated frame rate. Default import: the setup's `source` when it is an import's `joint-motion.json`. |
| `setup`, `models` | Where the trial's models are when the recorded setup path is not on this machine. |
| `metrics`, `keypoint_profiles` | A preset (`quick`, `full`, `feet`, `interaction`, `physics`) or metric keys; profiles of the robot profile. |
| `statuses` | Finalized execution statuses to evaluate (default `completed`, `terminated`; `failed` and `cancelled` can be added for the kinematic metrics). |
| `thresholds` | Optional YAML/JSON thresholds file, resolved relative to this evaluation configuration. Selects A/C/custom fall rules and the supported scoring thresholds; its contents enter the evaluation identity and are kept with the results. |
| `options` | `floor_height_m`, `theta_m_s`, `contact_tolerance_cm`, `height_ratio`, `plot_tau_m` (the `evalkit report` options; thresholds may be zero), `plots`, `frames`, `theme`, `expect_f1`, `viewer_mesh_group`. |

A bare name is always a packaged profile or scenario, even when a file of that name exists beside the configuration; write files with their suffix or a folder (`robots/mine.yaml`, `./handshake.yaml`). Relative paths are relative to the configuration file. Unknown fields, names, metric keys and profiles are rejected before anything runs.

What happens:

1. The outcome must be finalized. Running or abandoned attempts (`unfinished`) are refused with exit status 2 and nothing is written.
2. Every input is resolved and its recorded identity checked: `reference.json` against the manifest's `reference_sha256`, each actor's model bundle against `manifest.models[actor].sha256`, and the human import against the reference's provenance (source and receipt hashes, whole-bundle model digests).
3. The evaluator converts the reference and the human motion to its clip format and runs its report with the outcome's physics section (fall, tracking error, contacts and forces, effort receipts when the simulation declared them, coverage of the observed frames), the long-format CSV, the summary and, for handshake and hug, the per-frame hand-gap curves. A trajectory shorter than its reference is measured on its observed frames only; nothing is padded.
4. The result is stored in `OUTCOME/evaluations/NAME-ID/` with `evaluation.json` (schema `interactionbench.evaluation.v1`): status, reason, the identities used and the SHA-256 of every output file. The outcome's `run.sqlite3`, `attempt.json`, `reference.json` and `scene/` are never written.

Statuses: `completed`; `unsupported` (an input is missing, the status is not selected, the trial used no reference, more or fewer than two actors), `failed` (an input contradicts its recorded identity or the evaluator raised; `diagnostics.log` holds the traceback) and `cancelled` (interrupted). `interactionbench evaluate` exits 0 only for `completed`.

The evaluation ID is the SHA-256 of the evaluator's code and configuration files, the runtime it runs in (the Python version and platform, the installed versions of NumPy, MuJoCo, PyYAML, Matplotlib, Pillow, trimesh and SciPy, which optional outputs can be made in this process (the model's meshes need trimesh, the rendered frames Pillow), `MUJOCO_GL` and `IB_REPLAY_RENDERER`; recorded as `identity.evaluator.runtime`), the outcome's recorded identities, the hashes of the input files (robot profile, scenario and catalogue) and the configuration. Calling `evaluate` again re-resolves and re-verifies every input, then reuses a completed result with the same ID; a changed input or setting gives a new folder, and so does a changed runtime: after installing `interactionbench[evaluation-web]` (or upgrading a dependency) the next evaluation is computed again and makes what is now possible, without `--force`, while the earlier result stays as it was (and is the one reused again in the environment that made it). A result whose files no longer match its record is moved to `evaluations/.quarantine/` with the reason and evaluated again; `--force` (or `force=True`) does the same for a valid one. Concurrent identical calls compute once (an operating-system lock per ID; a crashed holder releases it).

The evaluator's own commands remain available as `evalkit COMMAND` or `interactionbench metrics COMMAND` (for example `report`, `convert-ib`, `export-site`), and its tools as `evalkit-tool NAME`; the [capability matrix](evaluator/capabilities.md) lists them, and the [evaluator guide](evaluator/README.md) describes its metrics and legacy workflows.

### Thresholds and scored exports

For example, add `thresholds: study-thresholds.yaml` to the evaluation configuration, then create:

```yaml
thresholds_version: 1
fall_rule: custom
values:
  fall.custom.pelvis_z_m: {value: 0.45, basis: guess, source: "my study definition"}
  fall.custom.min_duration_s: {value: 0.2, basis: guess, source: "my study definition"}
```

These are example values, not validated recommendations. The shipped file lists the supported
thresholds and their bases: [thresholds.yaml](../src/evalkit/configs/thresholds.yaml).
On the results server, changing a fall rule takes effect after **Apply to clip**; each run keeps
its other scoring settings. Results exports include the scored scenario, robot, runnable threshold
file and settings/provenance JSON. Different selected definitions get separate evaluation files.
An unapplied Rules draft remains available through the Rules download and does not replace the
scored definitions in Results exports.

## Evaluate after a trial

```sh
interactionbench run SETUP --run-id ID --evaluate --evaluation-config g1-handshake.yaml
```

The configuration, the evaluator's dependencies, the robot profile, scenario and metric selection are checked before the simulation starts. After the trial finalizes and its Environment is closed, the outcome is evaluated once; the printed JSON has the execution `result` unchanged and a separate `evaluation` summary. The exit status follows the execution as before; when the execution succeeded but the evaluation did not complete, it is 3, and Ctrl-C during the evaluation records a `cancelled` evaluation and exits 130. `interactionbench.evaluation.run_and_evaluate()` is the same from Python. With `--viewer`, the viewer switches to the saved replay of the trial (see [outcomes](outcomes.md#viewer-format)) while the evaluation runs; replaying never runs the evaluation again.

## Browse results

```sh
interactionbench results --runs runs/yahmp/runs --runs runs/codance-waltz/runs --open
```

The server lists every outcome below the given folders (up to `--max-depth` levels, default 8; deeper folders are reported, not silently omitted) with its classification, execution status, coverage and evaluations, and serves for each evaluation set (all completed evaluations with one `name`) the evaluator's four-tab page: Library, Rules (metric selection, pass/fail lines and the scenario, with Apply: see [Apply a scenario](#apply-a-scenario)), Viewer (human motion, kinematic reference and physics runs on one timeline, with the hand gap and flagged frames) and Results (charts, physics comparison, export). It also serves the scenario builder, the static results site with its overview, the saved replays and every evaluation file. With `--evaluation-config FILE` (repeatable) the catalogue can evaluate runs. The catalogue automatically checks for terminal-launched runs, and open metrics pages update while preserving edited Rules and selected panes; nothing is written into the run folders to list them. The server's own files (exported replays, applied reports, your interaction types, `logs/server.log`) go into `--state` (default: a per-user cache folder).

Evaluations of one clip may be made at different frame rates (`human.fps`). Each keeps its own rate, frame count and stored per-frame values; nothing is resampled, interpolated or extended. The Viewer's timeline runs at the highest rate of the shown runs and covers the longest run in time. Every pane (rendered frames, 3D replay) shows its own recorded frame nearest the timeline's time, so at 0.5 s a 15 fps run shows its frame 7 or 8, not frame 15. A run counts as ended once the time is past its last recorded sample: from the timeline frame after the one nearest that sample (on a 60 fps timeline a 16-frame 15 fps run ends after frame 60, 1.0 s, although at frame 61, 1.0167 s, its nearest frame still rounds to its last), its pane holds its last picture and says the run ended, and no hand-gap value, line, flag or fall mark of it is shown as current; readouts say "no data" and where its values end. When rates differ, captions and readouts name each run's own frame and time; flagged ticks, jumps and the hand-gap chart (drawn against time) place each run's frames by time; the flagged-frames export lists each run's own frames with their times. The static site and its overview read each run the same way. A result whose files are consistent with its record but malformed where the page reads them (for example its `gap_curves.json`) is left out of the set with the reason, and the other results are still shown.

Results' **Export** writes the chosen viewers' numbers. **Full results (report.json)** holds each chosen viewer's own evaluation's records exactly as stored (every keypoint profile; local folders redacted as on every page): a kinematic viewer's column's newest evaluation, and a physics viewer's own run's evaluation, never the column's newest in its place (an older run of the column, or another repeat of the same controller, exports its own report). Each evaluation is written once however many viewers show it. Each record gains `exported_from` (its evaluation key and ID, its run and column, the viewers that show it and, after Apply, the applied folder) and, when you set passing targets, `passing_targets` computed from that evaluation's own numbers; no stored key changes and no evaluation file is written. After Apply each record is the one Apply computed again for that evaluation. A chosen viewer whose records are not on the page is named in the export's message, never left out silently. Pages built by the evaluator's own commands (without evaluation identities) export the records of each chosen viewer's clip and method, as before. **Charts (PNG)** are as wide as their title, unit and every run's identity (source, type, clip, method, mode, policy and, after Apply, the applied scenario; a long identity wraps at its ` · ` separators), so nothing is cut off.

The 3D panes need the browser viewer, built once with Godot 4.4.1 and its single-threaded web template (both from the official 4.4.1 release):

```sh
interactionbench web-viewer --godot /path/to/Godot --web-template web_nothreads_release.zip
```

The build goes into the cache and is found automatically (or pass `--web-viewer DIR`); one build serves every run. Only a build made from this installation's viewer project and patches is used: after an upgrade, older builds in the cache are skipped (the page says so) and an older `--web-viewer` build is refused, until `interactionbench web-viewer` is run again. Without a build the human and kinematic panes show rendered frames and the physics runs say why they have no 3D view. Frame rendering prefers OpenGL and automatically uses a CPU backend if the graphics context cannot start. Both use the recorded poses, compiled model geometry and camera. The CPU backend records its use and renders solid flat colors; texture maps, transparency, reflections and cast shadows are not reproduced. `IB_REPLAY_RENDERER=software` selects it explicitly, `opengl` requires OpenGL, and `auto` is the default. This setting affects saved thumbnail frames and participates in the evaluation identity. A frame-rendering failure leaves scoring available and publishes no partial frame set. A `MUJOCO_GL` this platform cannot use (such as `egl` on macOS), or a MuJoCo native library that does not load, stops `evaluate`, `run --evaluate` and `results --evaluation-config` before anything runs, with exit status 2 and a message naming the value and what to use; an explicit setting is reported, never replaced.

A trial that ran in a [static scene](scenes.md) is replayed in it, in the native viewer and in both browser panes: the evaluation's replays (`viewer/kinematic.json`, `viewer/physics.json`) are `interactionbench.replay.v2` documents with the saved scene, its asset files are copied into `viewer/scene.assets/` with their SHA-256 in the evaluation record, and the browser viewer fetches each asset beside its replay and checks its hash before loading it. A saved scene that cannot be verified gives no replay (the record says why) rather than a replay in another world.

The static site of a set (`/sets/NAME/site/`) is the evaluator's `export-site` for the set, each method's per-frame arrays computed with the robot profile and the scenario file its own evaluation kept (a custom scenario file, under its own name or a built-in one, is shown as it was evaluated): the evaluation viewer, the scenario builder (its checks go to the set's own endpoints and its presets are checked on the set's clips) and the overview, whose method columns, names and colours are the set's methods. Each method lists its physics runs (controller and run), their per-frame hand gap over the observed frames is drawn beside the kinematic one, and the key metrics table holds the set's kinematic metrics and physics headline values (fall, hand gap in the window, joint-position error). The overview's Live tab points to the live viewer of a running trial and to the replays of saved runs.

Pages and files are checked without slowing playback: a page is rebuilt only when an evaluation record (its complete content, even when its ID and time stay the same), its output files or the interaction library change (output files are hashed again only when their size, times or inode changed), and a frame, replay or asset request reads, hashes and checks only that file against its evaluation record, after checking (without reading it) that the record file is the one the page was built from; a changed record rebuilds the page first. A damaged evaluation record (any field the pages read with the wrong type, such as `results.viewer.frames` that is not a whole number) is listed as `invalid` with its problems, without hiding the outcome's other evaluations; the set's page leaves out every result it cannot show (a damaged record, files changed after the evaluation, or files whose content is malformed) and its banner names each one with the reason, while the other results of the set are shown. A folder whose `run.sqlite3`, `attempt.json`, `reference.json` or journal is a link is never read and is reported instead.

### Apply a scenario

On a set's page, the Rules tab edits the scenario of an interaction type: the body-part pairs, how close and for how long the people must be for the window to open, the leniency at its end, the trim of its edges, the success rule (distance with consecutive frames, or a share of the human interaction window) and the metrics to measure. **Apply to clip CLIP** sends that scenario for the clip the Rules tab shows (choose another in step 1). The server checks it with the evaluator's scenario loader (an invalid scenario is refused with the reason) and computes every evaluation of the clip again exactly as `evaluate` computed it, changing only the scenario: each method's kinematic report with its own robot profile, keypoint profiles, options and height ratio, and each physics run's physics section, read again from the run's Outcome with the run's own model (found like `evaluate` finds it: the server's `--evaluation-config` of the evaluation's name, else the setup the run recorded; its bundle digest and the Outcome's database and reference must still match the evaluation). The per-frame hand-gap curves are exported again for the applied windows, for each evaluation with its own report, converted clip and robot profile, and combined without dropping a method or a physics run. Every curve keeps the scaled-human series of its own evaluation (evaluations of one clip may use different height ratios), and the Viewer's difference from the human, its worst and best frames and the chart compare the chosen run with its own, on the stored curves as after Apply. The Viewer (physics cards, hand gap, flagged and worst frames), the Results charts and every export (CSV files with `applied_scenario=` on each run line, `report.json` records, the scenario file) then show those numbers, with a banner, until **Reset to default**. Applying the scenario a clip was evaluated with gives exactly the stored numbers.

If a physics run cannot be computed again (its model is not on this machine, or its Outcome changed after the evaluation), Apply fails and names the run and the reason; old physics numbers are never shown beside new ones. The work runs in a separate process stopped after 120 s; its files (`report.json`, `physics.json`, `curves.json`, `units.json` with each evaluation's own applied records by its identity, `scenario.yaml`) go into `--state` under `applied/SET/`. Not applied, and said so next to the button: the Rules tab's share of the window (the scenario format has no field for it) and your own metrics (the evaluator does not compute them). Your pass/fail lines stay in the page and are checked against the applied numbers. The scenario builder's checks (`api/validate`) and the evaluator's legacy define page use the same endpoints. Controls the evaluator ships as unconnected prototypes are listed in the [capability matrix](evaluator/capabilities.md#inherited-prototype-controls).

The server listens on 127.0.0.1 only and accepts requests whose `Host` names it. Requests that change anything (`POST`) must be JSON of at most 10 kB from the page's own origin. URLs carry opaque IDs, never paths; files are served only by the names an evaluation record lists, and never through a link. Browser responses carry short messages without stack traces or local paths; the details are in `logs/server.log` under the diagnostic ID the page shows.


See [window-share scoring](evaluator/WINDOW_SHARE.md) and [physics interaction success](evaluator/PHYSICS_SUCCESS.md) for their definitions and partial-coverage behavior. Current acceptance remains in [the checklist](evaluator/IMPLEMENTATION_CHECKLIST.md).
