# Supported integrations and capability limits

This page describes the supported integrations, their validation boundaries, and capabilities that are not implemented. A capability that is not listed here is not supported, even if a plugin happens to accept the setting.

## Execution and outcomes

InteractionBench runs one multi-actor trial per command: an `Environment` owns a pluggable simulation and the setup's controllers, a retargeter can prepare the reference, every interval is validated before it is stored, and the saved outcome can be read by an external evaluator. The [project vocabulary](vocabulary.md) defines these terms. It is not a scored benchmark. Every result carries `task_result: "not_evaluated"`, and no evaluator, task definition, or grader ships in this repository. Section [Evaluation](#evaluation) lists the conventions an evaluator can rely on.

## Simulations, commands, and effects

| Simulation | Selection | Actors and models | Commands | Effort receipts | Contact observation | External effects | Seed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Built-in MuJoCo | default, or `simulation.name: mujoco` | Any number of MJCF robots in the [documented profile](setups.md): unit-gear torque motors on named hinges | `Effort`, `Impedance` | `per_tick` | `solver_step` (one solver step per tick, every contact kept) | `none` | Unused |
| Assisted MuJoCo | `simulation.name: assisted-mujoco` | Floating-root actors in the documented MJCF profile; optional package | `Effort`, `Impedance` | `per_tick` | `solver_step` | `per_tick`: root guidance and gravity compensation as `prescribed_wrench` | Unused |
| CoDance MuJoCo | `simulation.name: codance-mujoco` | Exactly `robot` (affine-bias position servos, floating base) and `partner` (kinematic replay) | `Impedance` for the robot, empty for the partner | `per_tick` for the robot | `solver_step` | `per_tick`: wrist springs as `prescribed_wrench` | Unused |
| Interaction Graph salsa | `simulation.name: interaction-graph-salsa` | Exactly `player1` and `player2` with the authors' URDFs in the upstream checkout, zero translation, seed 0 | `JointOrientation` | `none` | `interval_endpoint` (read after 16 substeps) | `per_tick`: seven timed grasps as `fixed_constraint` | Must be 0 |

Each simulation declares these values in `metadata.capabilities`, the Environment validates every step against them, and the manifest stores them. All four implement `get_state()` as a read of the state cached at the latest reset or step. A general PyBullet simulation and a reusable scene-effect layer do not exist. The built-in simulation still applies no root assistance. The optional [Assisted PD integration](../integrations/assisted_pd/README.md) adds explicit root guidance and partial gravity compensation through a separate simulation, with complete interval wrench receipts. The CoDance springs and the salsa grasps are owned by their scenes and cannot be attached to other simulations.

## Static scenes

| Simulation | Physical scene (floor material, static collision proxies) | Visual scene |
| --- | --- | --- |
| Built-in MuJoCo | Box, sphere, capsule, and cylinder proxies through the shared `StaticWorld` | Yes |
| Assisted MuJoCo | The same static proxies as built-in MuJoCo | Yes |
| CoDance MuJoCo | The same `StaticWorld`; the kinematic partner is never pushed by static objects | Yes |
| Interaction Graph salsa | Box, sphere, capsule, and cylinder proxies as fixed Bullet bodies inside the Docker worker; the authors' ground takes the floor material. Without a physical scene the worker is started and run exactly as before | Yes |

A [static scene](scenes.md) is static geometry, contact material, and presentation only. Meshes are visual only; there is no mesh, heightfield, or terrain collision, no restitution or contact-softness setting, and no moving scene object. Friction coefficients mean the same thing to a user in both engines, but MuJoCo and Bullet combine them differently, so the same physical scene does not give numerically identical friction in MuJoCo and in Salsa's PyBullet (see [engine material rules](scenes.md#engine-material-rules)). Visual assets must be glTF 2.0 data (GLB or embedded glTF). A setup using a simulation that supports the bundle's physical part runs in that bundle with `interactionbench run SETUP --scene BUNDLE`, without editing the setup. The [Great Drawing Room example](../examples/great_drawing_room/README.md) is a bundle describing a third-party CC BY 4.0 room by its pinned download; the 53.7 MB GLB itself is not committed and is fetched on first use. Scene effects (springs, grasps, imposed forces, replay mechanics) are not part of the scene interface.

## Controllers and retargeters

| Plugin | Kind | Works with | Requirements |
| --- | --- | --- | --- |
| `pd` | controller, built in | Built-in MuJoCo | A prepared reference |
| `yahmp` | controller | Built-in MuJoCo with the staged mjlab G1 | One actor per controller (`grouping: per_actor`), a 29-joint G1 reference, 5 ms timestep, the released ONNX policy |
| `codance` | controller | CoDance MuJoCo | Both actors in one group, the exported checkpoint and compliance track, 5 ms timestep |
| `interaction-graph-salsa` | controller | Interaction Graph salsa | Both exported ONNX policies, 1/30 s timestep |
| `gmr` | retargeter | Any MJCF whose controlled skeleton matches the GMR solver model; a free-root label and one-sided jointless marker bodies may differ ([details](../integrations/gmr/README.md)) | Upstream GMR checkout at the pinned revision on `PYTHONPATH`, with GMR's own dependencies in the environment that runs `prepare` |
| `omni` | retargeter | Two G1 models in the canonical 29-joint layout | Isolated solver environment and the patched holosoma checkout |

A setup selects one controller plugin. `grouping: per_actor` creates one instance of that plugin per actor with the same settings; it does not assign different plugins to different actors. Swapping a controller requires a compatible observation layout, command type, timestep, reference, and scene. PD and YAHMP both accept a compatible G1 reference on the built-in simulation. That interface compatibility does not establish successful tracking of arbitrary motion or interchangeability with other policies.

## Validation envelope

| Integration | Asset-free regression tests | Installed-path check with real assets | Upstream parity |
| --- | --- | --- | --- |
| Core Environment and outcome writer | Environment ownership, reset, cadence, held commands, command validation, cleanup results, `get_state` reads, validation, provenance, durability, reader compatibility, docs links | CoDance humanoid demo end to end | Not applicable |
| Static scenes | Contract validation, entry-point discovery and composition, rejection before construction, MuJoCo collisions, poses, and floor friction, unchanged default floor, visual-only swaps leaving intervals identical, saved and exported scenes verified after the source is removed, pinned downloads with a verifying TLS context, run-time scene bundles (`run --scene`) from an unmodified setup with automatic pinned fetches into a verified cache, `--scene none`, live scene ordering | Headless Godot replay and live with a generated GLB room (needs `GODOT`); the staged waltz in a walled scene (needs `CODANCE_DEMO_DIR`); the pinned Great Drawing Room GLB (needs `SCENE_ROOM_ASSET`); Salsa static objects and floor friction in the real worker (needs `SALSA_UPSTREAM_DIR`) | Not applicable |
| CoDance | Interval contacts, servo limits, actuator profile, placement, replay rotation, settings, spring receipts, `get_state` reads that leave contact, effect, and effort evidence unchanged, real plugin trial on a generated scene, human-partner body swap leaving robot evidence unchanged | Staged waltz completes 1,940 ticks with valid receipts and an upright G1 (needs `CODANCE_DEMO_DIR`) | None. No matched trace comparison against the upstream simulator exists. |
| YAHMP | Observation terms, mjlab actuator staging, effort clamping, demo setup with provenance | Released Walk and Turn clip completes upright with in-limit receipts (needs `YAHMP_ASSET_DIR`). Longer custom clips failed in earlier local trials. | None. Upstream comparisons used solo actors and a different simulator version. |
| Interaction Graph salsa | Shared contract, worker protocol parsing, `get_state` without the worker, Python 3.7 syntax of the worker, the physical-scene wire contract between host and worker, the worker's scene report checked against the request, an unchanged worker command and input without a scene | Released pair terminates successfully at tick 905 with seven grasp receipts per interval; a three-tick worker probe; static-object contacts, poses, and floor friction in the real worker (all need `SALSA_UPSTREAM_DIR`) | The scene is the authors' code inside their Docker image; the policies are exported from their checkpoint. A trial with a physical scene is a different scene from the authors' and is not an upstream parity result |
| GMR | Skeleton compatibility checks, including free-root label aliases, one-sided marker bodies, and rejected joint, body, and ancestor changes; the adapter's prepare path with a stand-in solver | One 283-frame paired InterHuman clip, the same one as for OmniRetarget, through the pinned upstream solver onto the staged mjlab G1. The prepared reference was then tracked by PD and by per-actor YAHMP for 941 ticks each, and both trials were saved to SQLite. Both trials complete, but neither keeps both robots upright (see below). Needs the GMR checkout and its dependencies, the mjlab G1, the released YAHMP policy, and the import assets. | None |
| OmniRetarget | Compiled joint limits, protocol handling with a scripted worker, revision check | One 283-frame paired InterHuman clip through the actual solver, then a PD trial saved to SQLite and replayed in Godot on macOS, and a saved per-actor YAHMP trial. Neither trial keeps both robots upright (see below). This does not establish successful interaction. | None |
| InterHuman import | Restricted unpickling and schema rejection, non-60 Hz timestamps, shared placement and floor shift, rotation convention, forward kinematics against a synthetic skeleton and MuJoCo, failure cleanup, receipt hashes, GMR and OmniRetarget input parsing, lineage into prepared references; synthetic tests use a stand-in for Blender | One 283-frame paired InterHuman clip through Blender 5.1.1 with the installed SMPL+H model. Optional regression requires `INTERHUMAN_PKL` and the installed SMPL add-on/model data; `BLENDER` can select the executable. | None |

Completion, upright behaviour, and reproduction of a paper benchmark are separate claims. This release claims completion and upright behaviour only where the table above states them. The InterHuman trials below complete but do not stay upright. The four-way diagnostic comparison below was measured with the 0.1 series and remains historical; it has not been repeated in full for 0.3.0. Local 0.3.0 checks cover the bundled CoDance demo, current CoDance and YAHMP assets, Blender import, prepared GMR/Omni references, saved outcomes, Godot and the real Docker worker. Prepared solver fixtures are distinct from running a new full solver pass. These checks establish executable workflows and their declared measurements, not a reproduction of the comparison or paper benchmarks. Native CI now checks built wheels on Windows, Linux and macOS with Python 3.12/3.13, and cold-cache CoDance setup, scene swaps, live viewing and relocated replay on all three. The viewer checks use headless Godot; manual desktop viewing was checked on macOS. See [platform requirements](platforms.md) and the [published CI results](https://github.com/BrianDCF99/InteractionBench/actions). Fresh full GMR/Omni solver passes and the licensed Blender/SMPL workflow have not been repeated on every OS. Fresh native upstream CoDance acquisition/export also remains unverified; the default demo uses verified bundled models and direct pinned input downloads.

The raw-PKL checks verify the preparation and outcome workflow for one clip. They do not show control quality. That clip was retargeted by OmniRetarget and by GMR onto the staged mjlab G1. Each reference was then tracked by PD (`kp` 30, `kd` 2) and by per-actor YAHMP with the released policy, without retraining, for 941 ticks at 5 ms. PD and YAHMP shared one prepared reference for each retargeter. Each OmniRetarget reference was prepared once and reused byte for byte, and its provenance records the package versions that prepared it. All four tracking trials were executed with the same installed core and YAHMP packages and the same MuJoCo version. All four trials complete, and all four fail physically. The outcomes were checked against diagnostic criteria chosen for this investigation. A fall is the pelvis staying below 0.45 m for at least 0.2 s, or any contact between the pelvis or torso and the floor with a force magnitude above 0.01 N. Contact between the robots counts any saved contact row between a body of one robot and a body of the other. The results were:

| Retargeter | Controller | `person1` | `person2` | Contact between the robots |
| --- | --- | --- | --- | --- |
| OmniRetarget | PD | Falls; pelvis low from 0.485 s | Falls; pelvis low from 0.615 s | None reported |
| OmniRetarget | YAHMP | Falls; pelvis low from 1.110 s | Falls; pelvis low from 2.410 s | None reported |
| GMR | PD | Falls; pelvis low from 0.625 s | Falls; pelvis low from 0.535 s | None reported |
| GMR | YAHMP | Falls; pelvis low from 0.585 s, torso on the floor from 0.835 s | No fall by these criteria; lowest pelvis height 0.720 m | None reported |

The built-in simulation keeps every contact of every solver step, and each of these outcomes has contact data for every tick from the start to the end of the trial. The absence of contact between the robots is therefore measured, not inferred: no outcome has a single contact row between the two robots at any force, let alone above 0.01 N. No trial shows a handshake. These criteria are not a validated benchmark, and this repository has no evaluator or command that applies them. Those InterHuman comparisons have not been repeated across other clips, other robots, all fresh upstream solver environments or hardware. The fresh-clone CoDance checks above validate a separate released humanoid demo.

The CoDance human-partner variant keeps the released partner skeleton and motion and changes only the partner's body shapes. Its robot trajectory is identical to the two-G1 waltz because the dancers never collide in this clip. It shows that embodiments can be swapped and rendered per actor; it is not evidence about how the policy reacts to a human. See the [embodiment swap guide](embodiment-swap.md).

## Retargeting and embodiment

A setup selects one retargeter for all actors, and each actor's model file sets its target. No retargeter targets a human body, none maps a robot skeleton back to a human, and a setup cannot assign different retargeters to different actors. CoDance does not use the retargeter interface because its motions already exist on G1 skeletons.

## Interaction task support

No successful handshake or hug task is qualified by this repository. Execution completion and brief contact do not establish task success. A handshake evaluation needs a definition of the intended body pair, contact window, duration, force bounds, balance, and tracking tolerance. GMR and OmniRetarget solve the two actors independently; shared timestamps do not preserve contact constraints. Changes to a source or reference trajectory, actor placement, collision model, or assistance create a different setup and must be identified in its provenance.

## Evaluation

Each outcome stores, per interval, the issuing tick, commands, solved contacts, external effects, and effort receipts, plus sampled states at the configured cadence. The [evaluation data contract](evaluation.md) defines units, frames, time bases, and the availability rules for each measurement. Evaluators must read `manifest.simulation.capabilities` before computing effort or contact metrics: an empty receipt from a simulation that declares `effort_receipts: none` is missing data, never zero effort, and contacts read at an interval's end cannot prove that no contact happened inside the interval.

## Outcome format

Outcomes store their manifest, result, timing, and interval records in `run.sqlite3`. The writer uses `interactionbench.outcome.sqlite.v3`; the reader also returns databases with the earlier `interactionbench.run.sqlite.v1` and `v2` schemas as stored (`v1` lacks effects and timing). See the [outcome format](outcomes.md) for the supported layout.

## Supported motion inputs and models

The core consumes prepared references in `interactionbench.reference.v1` and plugin-owned sources. GMR and OmniRetarget read `interactionbench.joint-motion.v1`, a named joint-transform JSON. `interactionbench import-motion` converts one raw paired InterHuman PKL into that format plus a primitive paired source model; it needs the user's Blender and the user's licensed SMPL Blender add-on/model data, which the repository does not ship ([guide](motion-import.md)). The import receipt records the body model family and shape values actually loaded; equality with the dataset's original body geometry is not independently established. Hand motion is absent from the source and not exported. Other datasets and BVH, FBX, URDF, or SMPL-X parameter files are not converted. Each actor uses its own model file; nothing generates target bodies from source shape parameters.

## Interfaces

The supported interfaces are the Python API (`setup`, `environment`, `execution`, `outcomes`, and the types in `api`) and the `interactionbench` CLI. The local WebSocket serves the scene, pose frames, and a terminal message to viewers; it is not a job control API. There is no HTTP job service, browser playground, ROS 2 bridge, or physical robot deployment. Simulation success does not establish hardware readiness.

## Physical actuation profiles

The GMR solver model `g1_mocap_29dof.xml` carries 1 Nm placeholder motors on all 29 joints. Simulating with it makes the built-in simulation clamp every request to 1 Nm, which is the limiter working correctly on a model that is not a physical actuation profile. The GMR adapter therefore compares kinematic trees instead of file bytes, so a kinematically equivalent model with a justified actuator profile can be simulated. The staged mjlab G1 from the [YAHMP guide](../integrations/yahmp/README.md) carries the mjlab 1.2 effort limits and armatures. The GMR trials above simulated that model, not the solver model. No result in this release has been qualified as physically representative G1 tracking.

## Viewer

Replay mode (`--source FILE`) offers play, pause, loop, step, and seek over saved frames. Live mode (`--source ws://127.0.0.1:PORT`) shows frames as the simulation publishes them; the controls are disabled because the viewer cannot pause or step the simulation. `--g1-glb` applies one mesh file to every actor without its own asset; `--actor-glb` and `--actor-avatar` assign a mesh or a skinned humanoid avatar to a single actor. Avatars need a GLB with a Biped (`Bip01`) skeleton, which the repository does not ship. Geometry files supply per-actor primitive shapes. Any body without requested geometry is drawn as a marker with a persistent on-screen warning naming the actor and file, unless `--markers` was requested. Both modes draw the trial's static scene from the same document; a scene that cannot be loaded is reported and is never replaced by the built-in world.

## Measurement limits

- Contact cadence is declared per simulation. Salsa reads contacts once at the end of a 16-substep interval; sub-interval contact events are below its resolution and no substep event stream is provided in this release.
- Effort receipts are declared per simulation. Salsa provides none.
- Prescribed springs and engine constraints are saved as external effects with their actor, body, activation, and the applied wrench when the engine exposes it. PyBullet does not expose a documented world-frame wrench for a fixed constraint; the raw constraint state is kept in the effect detail.
- Wall-clock stage timings and the real-time factor are stored beside the result, not in it. Live frames carry sequence numbers so a viewer can count dropped frames. Nothing here measures end-to-end latency to the viewer's screen. A real-time claim must quote hardware, workload, versions, and the measurement method.
