# Reading a recording

Each run directory contains `run.sqlite3` and, for tracking runs, the exact `reference.json`. Read them with Python and NumPy. MuJoCo is optional for the reader.

```python
from pathlib import Path
from interactionbench.recording import RunReader

reader = RunReader(Path("runs/demo/runs/tracking"))
manifest, result = reader.metadata()
for interval in reader.intervals():
    if interval["state"] is not None:
        print(interval["tick"], interval["state"]["time_s"])
```

The manifest records the experiment, actuator-to-coordinate mapping, model and input hashes, resolved physics, timestep and controller periods. A result is available after the runner finalizes the episode. `completed` indicates that the runner reached its requested last tick. `terminated` means the backend ended the episode early. The result's `termination` field holds the backend's `success` and `reason`. The `run` command exits with status 0 for a completed episode and for a terminated episode whose `success` is true. The final interval is always sampled. Task evaluation is performed by consumers of the recording.

Tick zero describes reset. Each subsequent row describes the interval ending at that tick. It contains the command, the tick that issued it, and solved contacts. Effort receipts with requested torque, accepted torque, and measured actuator force appear for backends that report them. Body poses and full configurations appear at the configured sampling cadence. Sampled actor state includes a `sensors` map only when the backend reports sensor values. Replay and live frames never include it. Contacts include world position, world normal from A toward B, and world force on B. Actor body names in contacts are prefixed with the actor ID. An empty array means the solver reported no active rigid contact in that interval.

[evaluation.md](evaluation.md) describes the inputs and outputs handed off for evaluation.

## Viewer format

The replay JSON and local WebSocket frames share a pose layout. Each frame contains a physics tick, time in seconds, and actor records with configurations and named world body poses. A pose has the form `[x, y, z, qw, qx, qy, qz]` in right-handed Z-up metres. Live messages use `interactionbench.live.v1` with a run ID, episode ID and a `frame` or `terminal` type. Terminal messages contain execution status and the last verified tick. Viewers can miss intermediate samples because the server retains the newest frame.

Use a local TOML registry to configure viewers. Each entry has an argument list with exactly one `{source}` argument. `{registry_dir}` expands to the directory containing the registry. Arguments go directly to the child program. The Godot project can load an optional external GLB using `--g1-glb PATH` after the source arguments. Mesh nodes named `BODY__visual*` follow the corresponding body. The desktop client connects to IPv4 loopback.

Open a saved replay or an existing live stream with `interactionbench view SOURCE --viewer NAME --registry PATH`. This command waits until the viewer exits. Start a stream for a manually launched viewer with `interactionbench run EXPERIMENT --live-view PORT`.

To launch a viewer with the run, use `interactionbench run EXPERIMENT --viewer NAME --registry PATH`. The two options must appear together and use the same registry as `view`. Add `--live-view PORT` to choose the port. Without it the run picks a free local port. The run binds the server, starts the viewer, and then prepares physics. A missing registry entry or executable is reported before any simulation starts. The run waits up to 2.5 seconds for a viewer connection before stepping, so short runs are still visible. A slow viewer does not delay the run beyond that limit. Such a viewer still receives the newest frame and the terminal message if it connects before the run finishes.

The launched viewer gets no terminal input or output, so the JSON printed by `run` stays machine-readable. After the run finalizes, the command prints its result and exits without waiting for the viewer. The viewer window stays open to show the final state. Closing the viewer early does not stop the simulation, and the recording is still saved. If the run is interrupted with Ctrl-C or ends as `cancelled`, the command terminates the viewer it started. Viewers started separately are never touched.
