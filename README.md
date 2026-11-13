# InteractionBench

InteractionBench prepares motion references, runs controllers in a shared MuJoCo scene, and records what each actor actually did. Controllers, retargeters, and desktop viewers are selected through configuration.

## Quickstart

From the root of the cloned repo, use Python 3.12 or later. `make-demo` generates two fixed-base arms, a shared motion reference, and two experiment configs. The demo needs only the simulation extra.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install '.[simulation]'
interactionbench make-demo runs/demo
interactionbench run runs/demo/track.json --run-id tracking
interactionbench inspect runs/demo/runs/tracking
```

The tracking run uses joint PD. It writes `run.sqlite3` and the reference it used to `runs/demo/runs/tracking/`.

### Run the same experiment with zero torque

The second config starts both actors from the same reference and applies zero joint torque. It writes its own recording to `runs/demo/runs/passive/`.

```sh
interactionbench run runs/demo/zero.json --run-id passive
interactionbench inspect runs/demo/runs/passive
```

## View a run in Godot

Install Godot 4 and make its executable available as `godot` on your path.

```sh
interactionbench export runs/demo/runs/tracking runs/demo/tracking-replay.json
interactionbench view runs/demo/tracking-replay.json --viewer godot --registry examples/viewers.toml
```

Space plays or pauses the replay. The arrow keys step through samples. Drag to orbit, scroll to zoom, and press F to frame the actors.

For live viewing, install `.[simulation,live]` and run the experiment with a viewer attached:

```sh
interactionbench run runs/demo/track.json --run-id live --viewer godot --registry examples/viewers.toml
```

To launch the viewer yourself instead, pass `--live-view PORT` and point the viewer at `ws://127.0.0.1:PORT`.

The viewer consumes pose frames. The runner owns simulation time and saves the full set of interval records independently.

## Develop and extend

- [Experiment files and robot models](docs/experiments.md)
- [Controller and retargeter plugins](docs/plugins.md)
- [Recordings and pose interchange](docs/recordings.md)
- [Optional upstream GMR adapter](integrations/gmr/README.md)

Run the development checks with:

```sh
python -m pip install -e '.[simulation,live,test]'
ruff check src tests examples integrations
ruff format --check src tests examples integrations
mypy
pytest
```

Set `GODOT` to the Godot binary to include its headless replay test. GitHub Actions installs and exercises the built wheel on macOS and Linux.

See [LICENSE](LICENSE) for terms.
