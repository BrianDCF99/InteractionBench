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

Set `retargeter.name` to `gmr` and `retargeter.settings.robot` to the upstream model key, for example `unitree_g1`. Put the matching MJCF and its assets in the experiment directory. Each actor's MJCF must match the one used by upstream GMR.

The source schema is `interactionbench.joint-motion.v1`. It has a shared integer `times_ns` array starting at zero and an `actors` object. Each actor supplies a `joints` list and corresponding `positions` and `rotations_wxyz` arrays with shapes `(frames, joints, 3)` and `(frames, joints, 4)`. Use metres and world orientations. The default `human_format` is `smplx`. Set `rest_rotation_x_deg` only when a source convention requires the correction. `height_m` is optional and applies the same height assumption to the pair.

The plugin uses a fresh IK solver for each actor and computes reference velocities in MuJoCo coordinates. It preserves the shared timestamps. Physical balance and inter-actor contact remain properties of the selected reference, scene, and controller.
