# InteractionBench

> **Work in progress — NOT READY TO MERGE INTO MAIN.** This branch contains the evaluator/results integration. [Open functionality work](docs/evaluator/OPEN_WORK.md) remains unfinished; passing regression tests does not complete it. See [Branch status](docs/evaluator/BRANCH_STATUS.md) for the integration scope.

InteractionBench runs multi-actor trials with pluggable controllers, retargeters and simulations.

A setup selects the inputs and plugins. The Environment runs the trial and saves an Outcome with trajectories, measurements, execution status and input provenance. Godot can display poses live or replay them later.

A completed trial does not establish task success. See the [project vocabulary](docs/vocabulary.md) for the execution model and the [scope page](docs/scope.md) for supported combinations and validation limits.

## Install

Use Python 3.12 or 3.13 and Git. Clone the repository:

```sh
git clone https://github.com/BrianDCF99/InteractionBench.git
cd InteractionBench
```

Create and activate a virtual environment on **macOS or Linux**:

```sh
python3 -m venv .venv
source .venv/bin/activate
```

On **Windows PowerShell**:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, use `.\.venv\Scripts\python.exe` instead of `python`
in the commands below. Activation is optional; it only selects the environment's tools. For CLI commands without
activation, use `.\.venv\Scripts\interactionbench.exe` instead of `interactionbench`.

### Install Godot for live viewing

Download the **Standard** build of [Godot 4.4.1](https://godotengine.org/download/archive/4.4.1-stable/),
the version tested by CI, for your operating system and CPU architecture. Extract the
ZIP before running the demo:

| OS | After downloading |
| --- | --- |
| macOS | Move the extracted `Godot.app` into `/Applications` or `~/Applications`; it is detected automatically. |
| Windows | Extract the ZIP into a stable folder such as `C:\Tools\Godot`; set `GODOT` to the extracted console executable as below. |
| Linux | Extract the archive, make the executable runnable with `chmod +x`, and set `GODOT` to its full path. |

Windows PowerShell example:

```powershell
$env:GODOT = "C:\Tools\Godot\Godot_v4.4.1-stable_win64_console.exe"
```

On macOS/Linux, an installation elsewhere can be selected with
`export GODOT="/path/to/godot"`. `godot` or `godot4` on `PATH` is also detected.
Paths containing spaces are supported. The [platform guide](docs/platforms.md#install-godot)
has exact commands to check each installation.

Continue with **Run CoDance** below in the same terminal. The command starts the
simulation and opens its Godot viewer automatically. You do not need to open the
Godot editor, import a project, or press Play. Godot is the viewer; MuJoCo runs the
physics simulation through Python. Godot is currently a separate download, not bundled
or automatically installed by the demo. Use `--headless` to run without a viewer.

## Run CoDance

The default demo is the released **CoDance humanoid waltz**: a G1 controlled by the
released ONNX policy dances beside a prescribed G1 partner in MuJoCo. The robot is
physically simulated; the partner follows recorded motion; the released wrist springs
provide the hand interaction. Godot displays both humanoids live.

From the repository root, with the virtual environment active:

```sh
python -m pip install . './integrations/codance[demo]'
python -m interactionbench_codance.demo --run-id waltz
```

The G1 models and their visual meshes are bundled in the CoDance package. On first use,
the command downloads **6.3 MB** of pinned policy and motion inputs directly from the
authors, verifies their sizes and SHA-256 hashes, prepares the setup and viewer mesh,
and opens Godot. No upstream checkout, training environment, manual asset extraction,
dedicated GPU or Docker is needed. Godot 4 must be installed; the command finds `godot` on `PATH`,
`GODOT`, or the macOS app in `/Applications` or `~/Applications`.

You should see two G1 humanoids performing the released waltz in a viewer window.
The trial completes 1,940 ticks (9.7 seconds). It saves its Outcome under
`runs/codance-waltz/runs/waltz`. To run without a viewer, add `--headless`. Omit
`--run-id` on later runs to create a new ID automatically. Verified cached inputs and
an unchanged prepared setup are reused; later runs need no asset download.

```sh
interactionbench inspect runs/codance-waltz/runs/waltz
interactionbench export runs/codance-waltz/runs/waltz runs/codance-waltz/waltz-replay.json
interactionbench view runs/codance-waltz/waltz-replay.json \
  --viewer codance --registry integrations/godot/viewers.toml
```

In replay, Space plays or pauses and the
arrow keys step; drag to orbit, scroll to zoom, and press F to frame the actors.
Live playback controls are disabled because the viewer never pauses the simulation.
See the [CoDance guide](integrations/codance/README.md) for scene swaps, a human-shaped
partner, asset provenance, and advanced export from upstream.

## Other humanoid demos

| Demo | What it runs | Setup |
| --- | --- | --- |
| **Interaction Graph salsa** | Two dancers driven by separate ONNX policies in the original PyBullet scene | [Salsa guide](integrations/interaction_graph/README.md). Docker fetches and builds the original scene, motions and checkpoints. |
| **YAHMP Walk and Turn / Dance Turns** | Two separate single-G1 setups using the same nominal YAHMP policy in MuJoCo | [YAHMP guide](integrations/yahmp/README.md). Download two motions. The guide fetches and prepares the G1 and policy. |

Each demo is a scene-specific integration. Its simulation, models, commands, and effects are listed in the [capability matrix](docs/scope.md#simulations-commands-and-effects); none of them is a general feature of InteractionBench.

To start with **Salsa**, open Docker and run these commands from the repository root:

```sh
python -m pip install '.[live]' ./integrations/interaction_graph
sh integrations/interaction_graph/setup_salsa.sh
interactionbench run runs/interaction-graph/salsa.json --run-id salsa \
  --viewer salsa --registry integrations/godot/viewers.toml
```

[`integrations/godot/viewers.toml`](integrations/godot/viewers.toml) has one entry per demo (`salsa`, `codance`, `codance-human`, `codance-human-shapes`, `yahmp`) plus the marker-only `godot` entry. All launch the same Godot project; the demo entries add the character geometry generated by that demo's setup. Omit `--viewer` and `--registry` to run headless. To classify and open the outcome:

```sh
interactionbench inspect runs/interaction-graph/runs/salsa
interactionbench export runs/interaction-graph/runs/salsa runs/interaction-graph/salsa-replay.json
interactionbench view runs/interaction-graph/salsa-replay.json \
  --viewer salsa --registry integrations/godot/viewers.toml
```

To run the same setup in another room supported by its simulation, add `--scene` with a [scene bundle](docs/scenes.md#run-any-setup-in-a-scene-bundle) folder. The setup is not edited, and the room's pinned assets are downloaded and verified on first use:

```sh
interactionbench run runs/interaction-graph/salsa.json --run-id salsa-outpost \
  --scene examples/industrial_outpost --viewer salsa --registry integrations/godot/viewers.toml
```

Setups and outcomes written by releases before 0.2.0 need the steps in [Setups](docs/setups.md) and [Outcomes](docs/outcomes.md#outcomes-saved-before-020).

## Evaluate and browse results

The evaluator measures saved outcomes against their reference and the human motion they were retargeted from (hand gap, contacts, foot skating and penetration, falls, tracking error, forces and more). It stores its reports beside each outcome and never changes the execution result:

```sh
python -m pip install 'interactionbench[evaluation]'   # evaluation-web adds the 3D models
interactionbench evaluate runs/yahmp/runs/walk-turn --config g1-handshake.yaml
interactionbench run SETUP --run-id ID --evaluate --evaluation-config g1-handshake.yaml
interactionbench results --runs runs/yahmp/runs --open
```

`results` serves a local page with every saved run, its evaluations, replays and the evaluator's metrics page (Library, Rules, Viewer, Results). See the [short website guide](docs/evaluator/UI_GUIDE.md), the [new upstream comparison](docs/evaluator/UPSTREAM_UPDATE.md), [evaluating outcomes](docs/evaluation.md#evaluate-an-outcome), [browsing results](docs/evaluation.md#browse-results) and the [evaluator's capabilities](docs/evaluator/capabilities.md).

## Extend the pipeline

- [Architecture and development](docs/architecture.md): where each step of a trial lives in the code, how plugins are discovered, and how to run the checks
- [Project vocabulary and execution model](docs/vocabulary.md)
- [Setup files, motion formats, and models](docs/setups.md)
- [Importing a raw paired InterHuman PKL](docs/motion-import.md) for GMR or OmniRetarget, tracked by PD, YAHMP or another registered controller
- [Controller, retargeter, and simulation plugins, and the Environment](docs/plugins.md)
- [Static scenes](docs/scenes.md): independent physical (floor, walls, materials) and visual (rooms, lights) scene plugins, scene bundles chosen with `run --scene`, and the [example scene plugin](examples/scene_plugin/README.md)
- [Outcome, attempt, and replay formats](docs/outcomes.md)
- [Evaluation data contract, evaluating outcomes and browsing results](docs/evaluation.md), with the [evaluator's capability matrix](docs/evaluator/capabilities.md) and [guide](docs/evaluator/README.md)
- [Supported integrations and capability limits](docs/scope.md)
- [Swapping a CoDance partner from a G1 to a human](docs/embodiment-swap.md)
- [GMR retargeter](integrations/gmr/README.md) and [OmniRetarget retargeter](integrations/omniretarget/README.md)

## Development

The [architecture and development guide](docs/architecture.md#development-and-verification) lists the editable install, the lint and type checks, the asset-free release gate (`python -m pytest -q -rs --no-skips -m "not external_assets and not godot and not docker"`), and the environment variables for the Godot, asset-backed, and Docker tests.

See [LICENSE](LICENSE) for terms. Third-party models, policies, motions, and scene assets are downloaded separately under their own licenses, as described in each guide.
