# General Motion Retargeting adapter

Install this adapter alongside the simulation extra and an upstream GMR checkout. The adapter uses the solver from [YanjieZe/GMR](https://github.com/YanjieZe/GMR) at revision `25f56db79ac411258b377b6d4ccba0c8ff3372ac`. Follow the upstream license and model terms when obtaining its source and assets. Install GMR's own dependencies as described in the [upstream instructions](https://github.com/YanjieZe/GMR#installation).

From the repository root:

```sh
python -m pip install '.[simulation]'
python -m pip install ./integrations/gmr
git clone https://github.com/YanjieZe/GMR.git runs/upstream/GMR
git -C runs/upstream/GMR checkout 25f56db79ac411258b377b6d4ccba0c8ff3372ac
export PYTHONPATH="$PWD/runs/upstream/GMR${PYTHONPATH:+:$PYTHONPATH}"
```

For `unitree_g1`, the solver always loads its own model from the checkout. Each actor's model file sets the simulated target. One option is to copy `runs/upstream/GMR/assets/unitree_g1/` into the setup directory, keeping its files and meshes, and point each actor at `unitree_g1/g1_mocap_29dof.xml`. That model has placeholder motors (see below). The tested option is the mjlab G1 staged by the [YAHMP guide](../yahmp/README.md), which needs a separately obtained mjlab checkout.

The adapter compares the actor model with the solver's model by controlled skeleton, not by file bytes. The models are only read and never edited. The comparison requires:

- the same `nq`, `nv`, and full rest configuration `qpos0`;
- every joint in the same order, with the same type, `qpos` and `qvel` addresses, body, axis, and anchor;
- the same names for all non-free joints, including hinge, slide, and ball joints. Only a free root joint's label may differ, and only when it matches in every other field. Each such alias is recorded;
- the same set of bodies that carry a joint or are an ancestor of one, matched by name rather than array position, with the same parent and local position and orientation. Inserting, removing, renaming, or reparenting a body on any joint's chain is rejected;
- the same parent and local transform for every other body present in both models.

A jointless body outside every joint's ancestor chain, such as a marker, visual frame, or mocap target, cannot move the skeleton. Such a body may exist in only one model, and it is listed in the provenance. Actuators, inertia, collision geometry, and joint limits may differ. This lets a simulation model with a physical actuator profile use the solver's kinematics. For each actor, the reference provenance records both model file hashes, both full kinematic signatures, the hash of the compared skeleton, any free-root alias, and the one-sided jointless bodies.

For `unitree_g1`, the pinned GMR solver model was compared by body name with the mjlab G1 staged by the [YAHMP guide](../yahmp/README.md). Their joint layouts, axes, addresses, anchors, shared body transforms, and `qpos0` matched. There were two differences, and the rules above allow both. First, GMR labels the free root `pelvis`, while the mjlab model uses `floating_base_joint`. Second, GMR's model has eight extra jointless leaf bodies, such as `head_mocap`, `imu_in_torso`, and `left_toe_link`. Passing the check establishes kinematic compatibility only. It does not show that the retargeted motion can be tracked physically.

## Tested envelope

This pair has been run end to end on one clip. The clip was a 283-frame paired InterHuman clip imported as described in [Importing raw InterHuman motion](../../docs/motion-import.md). The setup was:

- GMR at the pinned revision with no local edits, in its own Python environment with GMR's dependencies and MuJoCo 3.17.0;
- the solver's own `g1_mocap_29dof.xml`, loaded from the checkout and unmodified;
- the staged mjlab G1 as the target model for both actors.

The prepared reference covers all 283 frames for both actors. Its provenance records the verified revision, both model hashes, the free-root alias, and the eight one-sided bodies. The reference traces back to the raw PKL through a matched import receipt. One reference file was copied byte for byte into a PD setup and a per-actor YAHMP setup. Each setup ran one 941-tick trial at 5 ms in the built-in MuJoCo simulation.

Both trials complete, and both fail physically. In the PD trial both robots fall. In the YAHMP trial one robot falls and the other does not fall by the diagnostic criteria. No contact between the robots was reported in either outcome. The exact results and criteria are in the [validation envelope](../../docs/scope.md#validation-envelope). This is one clip on one robot model. It does not qualify a handshake, balance on other motions, other GMR robots, or hardware.

## Actuation, source format, and running

The upstream `g1_mocap_29dof.xml` declares 1 Nm force limits on all 29 motors. It is a kinematic solver model, not a physical actuation profile: simulating with it clamps every joint to 1 Nm, which makes the result a deliberately weak baseline. Use a kinematically equivalent model with justified motor limits, such as the mjlab G1 staged in the [YAHMP guide](../yahmp/README.md), before describing a trial as physical G1 tracking. Using such a model does not make a trial succeed: the tested trials above used it and still fell. No model in this repository has been qualified as physically representative.

The source schema is `interactionbench.joint-motion.v1`. It has a shared integer `times_ns` array starting at zero and an `actors` object. Each actor supplies a `joints` list and corresponding `positions` and `rotations_wxyz` arrays with shapes `(frames, joints, 3)` and `(frames, joints, 4)`. Use metres and world orientations. The default `human_format` is `smplx`. Set `rest_rotation_x_deg` only when a source convention requires the correction. `height_m` is optional and applies the same height assumption to the pair.

Set the retargeting setup's `source` to the prepared joint-motion JSON and configure `"retargeter": {"name": "gmr", "settings": {"robot": "unitree_g1"}}`. The adapter starts from named joint transforms. To produce them from a raw paired InterHuman PKL and generate both setups, follow [Importing raw InterHuman motion](../../docs/motion-import.md); its rotations already include the SMPL rest frame, so leave `rest_rotation_x_deg` at 0.

```sh
interactionbench prepare retarget.json reference.json
```

Then run `interactionbench run setup.json`, whose `reference` names the saved file. GMR's dependencies can live in a separate environment. In that case, run `prepare` there and `run` from the simulation environment. The tested trials were done this way.

The plugin uses a fresh IK solver for each actor and computes reference velocities in MuJoCo coordinates. It preserves the shared timestamps. Actors are solved independently, so inter-actor contact in the source is not preserved as a constraint. Physical balance and inter-actor contact remain properties of the selected reference, scene, and controller. The prepared reference carries provenance with the solver settings, the expected and verified GMR revision, and the model identities.

Before solving, the adapter checks the revision of the GMR checkout that provides `general_motion_retargeting`. If that directory is a Git checkout, its `HEAD` must be the pinned revision; any other revision is rejected before the solve starts, and `revision_check` is `git` in the provenance. An unpacked copy without `.git` cannot prove a revision. It is still accepted, but `verified_revision` is `null`, `revision_check` is `unavailable`, and the package's source hashes are the only record of the code that ran. The solver model is recorded by its path relative to the checkout, such as `assets/unitree_g1/g1_mocap_29dof.xml`, together with its SHA-256. A solver model outside the checkout is rejected because it has no upstream-relative identity.
