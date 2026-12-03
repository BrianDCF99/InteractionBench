# Interaction Graph salsa

Run the released salsa pair from [Simulation and Retargeting of Complex Multi-Character Interactions](https://github.com/JackZhouSz/InteractionGraph). InteractionBench schedules both ONNX policies at 30 Hz. The `interaction-graph-salsa` simulation runs the original PyBullet scene at 480 Hz with 16 substeps per decision, including the timed grasp constraints. Both dancers use the authors' URDF models and BVH references.

## Install and run

Use Git, Python 3.12 or 3.13, and a running Docker engine that can run Linux amd64 containers. For live viewing, follow the [Godot setup guide](../../docs/platforms.md#install-godot); `GODOT`, `godot`/`godot4` on `PATH` and standard macOS app locations are supported. On Windows, run the shell setup recipe in Git Bash or WSL2, as described in [platform requirements](../../docs/platforms.md#other-integrations). From the InteractionBench repo root in your activated environment, run:

```sh
python -m pip install '.[live]' ./integrations/interaction_graph
sh integrations/interaction_graph/setup_salsa.sh
interactionbench run runs/interaction-graph/salsa.json --run-id salsa \
  --viewer salsa --registry integrations/godot/viewers.toml
```

The setup script checks out the pinned Interaction Graph source and the authors' fairmotion fork. It builds the Docker worker, exports one ONNX policy per dancer from `SalsaGraspIGScaledExp01`, and writes the box-shaped character geometry for Godot. The generated setup is `runs/interaction-graph/salsa.json` (schema `interactionbench.setup.v1`). The authors' specification, BVHs, URDFs, and original checkpoint remain under `runs/interaction-graph/upstream/`. Run the script once per checkout and reuse the generated setup for later trials. A directory generated before 0.2.0 holds the retired input format; copy the current `integrations/interaction_graph/salsa.json` over its `salsa.json`, which changes nothing else.

To run headless, use `interactionbench run runs/interaction-graph/salsa.json --run-id salsa`. The worker runs inside Docker, while the controller, the outcome writer, and the optional Godot viewer run on the host. The trial saves its outcome in `runs/interaction-graph/runs/salsa/`. Successful completion reports `end_of_motion` for both dancers at tick 905. To open the saved outcome, use the [replay commands](../../README.md#other-humanoid-demos).

The episode spans about 30 seconds of simulated time. A machine emulating Linux amd64 may take longer to run it.

## What the outcome contains

The simulation declares `effort_receipts: none`, because the upstream stable-PD step does not expose joint torques; effort metrics are unavailable for this scene, not zero. Contacts are read once after the last of the 16 substeps in each control interval, so a contact that starts and ends inside one interval is not reported. Each row lists the seven timed grasp constraints as `fixed_constraint` effects with their parent and child links, schedule, and whether they are active; PyBullet does not report the constraint wrench in world coordinates, so the raw constraint state is kept in the effect detail. The manifest records the resolved Docker image ID, the expected and verified upstream revision, and the hashes of the scene script, specification, BVHs, URDFs, and both exported policies. `get_state()` answers from the last state the worker sent and never sends the worker a request.

This is a scene-specific integration. The PyBullet simulation serves this pair only and is not a general PyBullet simulation. With a physical scene the simulation metadata also contains a `static_scene` record (see [Static scenes](#static-scenes)).

## Static scenes

Salsa accepts both [static scene](../../docs/scenes.md) parts. A `scene.visual` part only changes what the viewer draws around the dancers. A `scene.physical` part is realized inside the Docker worker after the authors' environment is built and before its reset:

- The worker first proves that the authors' ground is the scene contract's floor: vertical rays at (±6, ±6) m must hit it at z = 0 with normal +Z, and gravity must point along −Z when PyBullet reports it. Otherwise the trial fails before the first step.
- The ground keeps its shape and takes the floor material (`lateralFriction`, `spinningFriction`, `rollingFriction` from the scene's sliding, torsional, and rolling coefficients). Its original coefficients are recorded.
- Every static object becomes a fixed (mass 0) Bullet body with the requested box, sphere, capsule, or cylinder at the requested pose and material. Contacts with it are named `scene:<id>`; floor contacts keep the name `floor`.
- The worker re-reads every pose and material from Bullet after construction and again after the reset and fails if any differs. Its report (body IDs, bounding boxes, applied and original materials, and the dancers' own link friction) is checked by the host and saved as `static_scene` in the simulation metadata.

Bullet combines the coefficients of two touching bodies, by default as the product of their lateral frictions, so the effective friction between a foot and the floor is the scene's coefficient times that link's coefficient. MuJoCo instead takes the scene surface's coefficient (see [engine material rules](../../docs/scenes.md#engine-material-rules)). The same physical scene therefore does not give numerically identical friction in both engines.

Without `scene.physical`, the worker command, its input, the authors' ground, contact cadence, timed grasps, and the policy path are exactly as before, so the default trial is unchanged. A trial with a physical scene is a different scene from the authors' and is not evidence of upstream parity. To run the generated setup in a scene without editing it, pass `interactionbench run SETUP --scene BUNDLE` (or `--scene none` for no scene); see [run any setup in a scene bundle](../../docs/scenes.md#run-any-setup-in-a-scene-bundle).

The policy exporter writes `policies/export.json` with checkpoint/configuration hashes, exporter code identity, environment versions and output-policy hashes. The controller verifies this record against the captured policy bytes and carries it into the Outcome. Older policies without an export manifest have no fabricated export lineage. Worker logs are written below the setup's configured `runs` directory in `logs/`; metadata gives their setup-relative path.
