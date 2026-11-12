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

The manifest records the experiment, actuator-to-coordinate mapping, model and input hashes, resolved physics, timestep and controller periods. A result is available after the runner finalizes the episode. `completed` indicates that the runner reached its requested last tick. Task evaluation is performed by consumers of the recording.

Tick zero describes reset. Each subsequent row describes the interval ending at that tick. It contains the command and the tick that issued it, requested and accepted torque, measured actuator force, and solved contacts. Body poses and full configurations appear at the configured sampling cadence. Contacts include world position, world normal from A toward B, and world force on B. Actor body names in contacts are prefixed with the actor ID. An empty array means the solver reported no active rigid contact in that interval.

Keep the recording, its source data, and matching model files when transferring an experiment for evaluation. Compare source against the reference for retargeting and the reference against the rollout for tracking.

## Viewer format

The replay JSON and local WebSocket frames share a pose layout. Each frame contains a physics tick, time in seconds, and actor records with configurations and named world body poses. A pose has the form `[x, y, z, qw, qx, qy, qz]` in right-handed Z-up metres. Live messages use `interactionbench.live.v1` with a run ID, episode ID and a `frame` or `terminal` type. Terminal messages contain execution status and the last verified tick. Viewers can miss intermediate samples because the server retains the newest frame.

Use a local TOML registry to configure viewers. Each entry has an argument list with exactly one `{source}` argument. `{registry_dir}` expands to the directory containing the registry. Arguments go directly to the child program. The Godot project can load an optional external GLB using `--g1-glb PATH` after the source arguments. Mesh nodes named `BODY__visual*` follow the corresponding body. The desktop client connects to IPv4 loopback.
