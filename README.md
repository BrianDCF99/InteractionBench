# InteractionBench

InteractionBench prepares motion references, runs controllers in a shared MuJoCo scene, and records what each actor actually did. Controllers, retargeters, and desktop viewers are selected through configuration.

## Run a paired experiment

Use Python 3.12 or later. The example generates its own model and motion.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install '.[simulation]'
interactionbench make-demo runs/demo
interactionbench run runs/demo/track.json --run-id tracking
interactionbench run runs/demo/zero.json --run-id passive
interactionbench inspect runs/demo/runs/tracking
interactionbench export runs/demo/runs/tracking runs/demo/tracking-replay.json
```

Both runs start from the same reference. The tracking controller uses joint impedance. The passive controller sends zero torque. The generated actors are simple fixed-base rigs for checking the pipeline.

## View a run in Godot

Install Godot 4 and make its executable available as `godot` on your path.

```sh
interactionbench view runs/demo/tracking-replay.json --viewer godot --registry examples/viewers.toml
```

Space plays or pauses the replay. The arrow keys step through samples. Drag to orbit, scroll to zoom, and press F to frame the actors.

For live viewing, install `.[simulation,live]`, start the viewer, and run the experiment in another terminal:

```sh
interactionbench view ws://127.0.0.1:8765 --viewer godot --registry examples/viewers.toml
interactionbench run runs/demo/track.json --run-id live --live-view 8765
```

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
