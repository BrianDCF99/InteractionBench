# Outcomes

An outcome is the saved artifact of one trial, as defined in the [project vocabulary](vocabulary.md). Its directory contains `attempt.json`, the SQLite database `run.sqlite3` once the writer opens it, `reference.json` when saved for a tracking trial, `scene/` when the setup selects a [static scene](scenes.md), and `diagnostics.log` when something failed. The writer opens the database before reset, so a failed reset can also have a database and a finalized failure result. Read outcomes with Python and NumPy; no simulation engine is needed.

```python
from pathlib import Path
from interactionbench.outcomes import OutcomeReader, inspect_outcome

reader = OutcomeReader(Path("runs/yahmp/runs/walk-turn"))
manifest, result = reader.metadata()
timing = reader.timing()
for interval in reader.intervals():
    if interval["state"] is not None:
        print(interval["tick"], interval["state"]["time_s"], len(interval["effects"]))
print(inspect_outcome(Path("runs/yahmp/runs/walk-turn"))["classification"])
```

New outcomes use schema `interactionbench.outcome.sqlite.v3`. The manifest records the setup (`setup`) and its file hash (`setup_sha256`), the actuator-to-coordinate mapping with effort limits, model and input hashes, the resolved simulation metadata (`simulation`) with its declared capabilities, timestep, controller periods, the identity of every plugin (`plugins.controller`, `plugins.simulation`, `plugins.retargeter`) and of the core package, dependency versions, and each controller's own provenance (checkpoint hashes, gains, runtime providers).

When the trial uses a static scene, `scene/scene.json` (`interactionbench.scene.v1`) holds the resolved physical and visual parts with their providers, settings, data, and hashes, and `scene/assets/` holds verified copies of every visual asset. The manifest adds `scene` (`physical_sha256`, `visual_sha256`, the scene document's hash, and each asset's hash) and the identities of the providers used, `plugins.physical_scene` and `plugins.visual_scene`; `inspect` adds a `scene` report saying whether the saved copies still verify. An outcome without a scene has none of these entries.

`setup` is always the setup document as written. When `run --scene` chose the scene (a bundle or `none`), the manifest adds `scene_selection` with the `origin`, the setup's own `scene` block it replaced, and the bundle's path-free manifest and hash, and `attempt.json` adds a local `scene_selection` record of the requested and resolved bundle and where each asset was read (see [static scenes](scenes.md#resolution-identity-and-persistence)). Without `--scene` neither entry exists.

## Results describe execution, not task success

A result is stored when the trial finalizes. Its `status` describes execution only: `completed` means the Environment reached the setup's last tick, and `terminated` means the simulation ended the episode early, with the simulation's `success` and `reason` in `termination`. `failed` and `cancelled` carry a `failure` object. `task_result` is always `not_evaluated`: completing a trial says nothing about whether an interaction succeeded. The [evaluator](evaluation.md#evaluate-an-outcome) stores its metrics as a separate derived result beside the outcome and never changes the execution result. The final interval is always sampled. The `run` command exits with status 0 for a completed trial and for a terminated trial whose `success` is true, provided cleanup succeeded.

`cleanup` records how the Environment released its controllers and simulation, which happens before the result is stored: `{"status": "closed"}`, or `failed` or `cancelled` with the error `type`, `message`, and the diagnostics file. A cleanup failure never replaces the execution `status`; both are kept, the attempt receipt repeats the cleanup record, and `run` exits with status 1 and prints the cleanup error on stderr.

## Attempt lifecycle and classification

After loading and validating the setup, `interactionbench run` reserves the outcome directory and writes `attempt.json` (`interactionbench.attempt.v2`) with status `running`, the local setup path, hostname and process ID. Invalid setup parsing and an already reserved run ID fail before a new receipt is written. Preparation starts after reservation. The receipt is finalized with the status, the phase that ended the attempt, the last verified tick, and the cleanup record. `inspect_outcome()` and `interactionbench inspect` classify a directory:

| Classification | Meaning |
| --- | --- |
| `completed`, `terminated`, `failed`, `cancelled` | The outcome has a finalized result. |
| `unfinished` | A database or receipt exists without a result. The attempt is running or was abandoned. `last_durable_tick` names the last committed interval. |
| `initialization_failed`, `initialization_cancelled` | Preparation or initialization failed before an execution result was saved. The receipt holds the phase (`prepare` or `initialize`), the error type and message, and the name of the diagnostics log. Preparation failures occur before the writer opens a database. |
| `missing` | Neither artifact exists. |

Failures after the database opened finalize the result with `status: failed`, the error message as `reason`, and a `failure` object with the error `type`, the `phase` (`reset`, `controller`, `advance`, `validate`, `record`, `publish`), and the diagnostics file holding the traceback. `controller` covers controller resets, controller steps, and the validation of their commands before the simulation advances. The CLI prints the JSON summary (`{"outcome": PATH, "result": {...}}`) on stdout and the diagnostic pointer on stderr.

## Durability

Intervals become durable every `simulation.commit_every` ticks (default 64) and at finalization. A process that dies between commits keeps only the committed prefix; the database stays consistent and `inspect` reports it as `unfinished` with its last durable tick. The reader never reconstructs lost intervals. `interactionbench export --unfinished` exports the committed prefix with `execution_status: unfinished` and `last_durable_tick`; without the flag, export refuses an outcome that has no result.

## Interval rows

Tick zero describes reset, including any contacts the simulation reported at reset. Each subsequent row describes the interval ending at that tick. It contains the command every actor applied, the tick that issued it (a held command keeps its issuing tick), the contacts the solver resolved while producing the interval, the external effects active during the interval, and effort receipts. Body poses and full configurations appear at the configured sampling cadence. Sampled actor state includes a `sensors` map only when the simulation reports sensor values. Replay and live frames never include it.

Contacts include world position, world normal from A toward B, and world force on B. Actor body names in contacts are prefixed with the actor ID. An empty array means the solver reported no active rigid contact at the simulation's declared observation cadence: for `solver_step` simulations every contact of the interval is present, while for `interval_endpoint` simulations the array is read once after the last substep and a contact that started and ended inside the interval is absent.

Effort receipts hold `requested` (the effort implied by the controller's command before limits), `accepted` (after the simulation's position and force limits), and `measured` (the actuator force the engine reported for the interval). They exist only for simulations declaring `effort_receipts: per_tick`. An empty object from a simulation declaring `none` means the measurement is unavailable, not zero.

External effects describe forces that are not collision contacts: `prescribed_wrench` for configured springs and `fixed_constraint` for engine constraints such as timed grasps. Each row names the effect, its kind, the actor and body it acts on, whether it is active, the world-frame force, torque, and application point when the engine exposes them, and a `detail` object with effect-specific receipts such as the target pose, capture tick, hold period, or constraint pair.

[evaluation.md](evaluation.md) describes the inputs and outputs handed off for evaluation.

## Outcomes saved before 0.2.0

`OutcomeReader` also opens databases saved with `interactionbench.run.sqlite.v1` and `interactionbench.run.sqlite.v2`, and `read_attempt` opens `interactionbench.attempt.v1` receipts. Their manifest, result, and receipt objects are returned exactly as stored, with the field names those releases used; nothing on disk is rewritten. `export` and `inspect` work on them. Code that needs the new manifest fields (`setup`, `simulation`, `plugins.simulation`) or `cleanup` must either branch on `manifest["schema"]` or regenerate the outcome by running the setup again with 0.3.0. Directory layouts without `run.sqlite3` are not supported.

## Local execution metadata

Attempt receipts describe the local process. Plugin identities also record installation locations, and operational solver settings can contain absolute interpreter or checkout paths. These are generated execution records; the repository does not ship them. Pose replay export does not copy the attempt receipt and keeps scene assets beside the replay using relative paths.

## Timing

`OutcomeReader.timing()` returns the wall-clock measurements stored at finalization: total wall time, preparation time when the attempt went through `run`, the main loop duration, accumulated time per stage (including `cleanup`), the number of verified ticks, the simulated duration, the real-time factor (simulated over loop wall time), whether pacing to the wall clock was requested, and the number of frames published. The values are measured with a monotonic clock and are kept outside the result so that two trials of the same setup produce identical results.

## Viewer format

The replay JSON and local WebSocket frames share a pose layout. Each frame contains a simulation tick, time in seconds, and actor records with configurations and named world body poses. A pose has the form `[x, y, z, qw, qx, qy, qz]` in right-handed Z-up metres. An outcome without a scene exports `interactionbench.replay.v1`. An outcome with a scene exports `interactionbench.replay.v2`, which adds the `scene` document and `scene_assets`, the name of the `<replay name>.assets` folder written beside the replay with verified asset copies; move the replay and that folder together.

Live messages use `interactionbench.live.v2` with a run ID, episode ID, and a `scene`, `frame`, or `terminal` type. A viewer that connects to the path `/handoff` (`ws://127.0.0.1:PORT/handoff`) also receives, after the terminal message, one `replay` message: the local path of the trial's finalized replay (`replay/replay.json` in the outcome, exported once and verified against the database before every reuse) with its frame count, or no path and the reason. Connections to `/` receive exactly the scene, frame and terminal messages. Every connection first receives the `scene` message (the resolved scene document, or null for the built-in world, and the local folder of the outcome's asset copies), including viewers that connect late or reconnect; frames are never sent before it. Frames carry a `sequence` number. Terminal messages contain execution status, the last verified tick, and the number of frames published, so a viewer can report how many it missed. Viewers can miss intermediate samples because the server retains the newest frame. If preparation fails, viewers receive only the terminal message.

The [Godot registry](../integrations/godot/viewers.toml) names the Godot project installed with the package as `{godot_project}`: a verified copy in the per-user cache (`INTERACTIONBENCH_CACHE_DIR` to choose it), because Godot writes its import cache into the project it runs. Use a local TOML registry to configure other viewers. Each entry has an argument list with exactly one `{source}` argument. `{registry_dir}` expands to the directory containing the registry, as before, so registries that point `--path` at their own project folder keep working. Arguments go directly to the child program. The Godot project can load an optional external GLB using `--g1-glb PATH` after the source arguments; the same file serves every actor without its own asset. `--actor-glb ACTOR=PATH` gives one actor its own GLB, and `--actor-avatar ACTOR=RIG.json` draws one actor as a skinned humanoid avatar described by an `interactionbench.avatar-rig.v1` file (see the [embodiment swap guide](embodiment-swap.md#step-6-render-the-partner-as-a-human)). Mesh nodes named `BODY__visual*` follow the corresponding body. `--geometry-file PATH` loads per-actor primitive shapes; a body listed with an empty shape list is drawn with nothing. `--markers` draws every body as a sphere on purpose. For movie capture, `--autoplay`, `--exit-at-end`, `--follow`, `--camera DEGREES,METRES[,HEIGHT]`, `--caption TEXT`, and `--no-controls` combine with Godot's `--write-movie`. When requested geometry is missing or incomplete, the viewer keeps rendering with markers and shows a persistent warning naming the actor, the body count, and the file. A static scene is different: if a requested scene's document or asset is missing, corrupt, or unloadable, the viewer shows `SCENE ERROR`, draws no world and no frames, and never falls back to the built-in world. In live mode the play, loop, and timeline controls stay disabled: they act on saved frames only and never pause the simulation. When the stream offers the trial's saved replay, the viewer switches to it (same scene and actor geometry, frames at their recorded times) and enables play, pause, seek and loop. The desktop client connects to IPv4 loopback.

Open a saved replay or an existing live stream with `interactionbench view SOURCE --viewer NAME --registry PATH`. This command waits until the viewer exits. Start a stream for a manually launched viewer with `interactionbench run SETUP --live-view PORT`.

To launch a viewer with the trial, use `interactionbench run SETUP --viewer NAME --registry PATH`. The two options must appear together and use the same registry as `view`. Add `--live-view PORT` to choose the port. Without it the trial picks a free local port. The command binds the server, starts the viewer, and then prepares the simulation; the viewer waits for the scene message, which is sent after preparation and before the first frame. A missing registry entry or executable is reported before any simulation starts. The command waits up to 2.5 seconds for a viewer connection before stepping, so short trials are still visible. A slow viewer does not delay the trial beyond that limit. Such a viewer still receives the newest frame and the terminal message if it connects before the trial finishes.

The launched viewer gets no terminal input or output, so the JSON printed by `run` stays machine-readable. After the trial finalizes, the command exports the saved replay, offers it to the viewer, prints its result (with a `replay` entry) and exits without waiting for the viewer. The viewer window stays open to show the final state. Closing the viewer early does not stop the simulation, and the outcome is still saved. If the trial is interrupted with Ctrl-C or ends as `cancelled`, the command terminates the viewer it started. Viewers started separately are never touched.

## Policy input identity

ONNX policy plugins use `capture_onnx` from `interactionbench.onnx_capture`, installed through `interactionbench[onnx]` by the policy integrations. The official ONNX protobuf parser discovers external tensors structurally, including nested graphs, sparse tensors and model-local functions. Required files, ranges, shapes and declared checksums are validated. Captured external weights are embedded into detached model bytes; ONNX Runtime receives those bytes, never a later read of the original files. Provenance records original model/file hashes, tensor ranges, and the exact inference-byte hash. Models whose embedded form exceeds the 2 GiB protobuf limit are rejected explicitly. Plain Outcome readers do not require ONNX or ONNX Runtime.

The native Godot viewer retries its initial connection. After an established connection closes without a terminal message, it shows a disconnection status and stops receiving. A separately restarted client may reconnect while the stream is still available; the server sends its scene again.
