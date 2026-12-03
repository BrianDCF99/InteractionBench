# YAHMP controller

This plugin runs the released nominal YAHMP motion-tracking policy on a floating-base, 29-joint Unitree G1. It uses the setup's sampled G1 reference and sends joint impedance commands to InteractionBench.

## Run the released walk-and-turn and dance turns motions

Use Git and Python 3.12 or 3.13 in your InteractionBench virtual environment. For live viewing, follow the [Godot setup guide](../../docs/platforms.md#install-godot); `GODOT`, `godot`/`godot4` on `PATH` and standard macOS app locations are supported. From the repository root, install the plugin, obtain the pinned mjlab G1 model, and download the nominal policy:

```sh
python -m pip install '.[simulation,live,visuals]' ./integrations/yahmp
mkdir -p runs/yahmp/policies runs/yahmp/motions runs/upstream
git clone --depth 1 --branch v1.2.0 --filter=blob:none --no-checkout \
  https://github.com/mujocolab/mjlab.git runs/upstream/mjlab
git -C runs/upstream/mjlab sparse-checkout set src/mjlab/asset_zoo/robots/unitree_g1/xmls
git -C runs/upstream/mjlab checkout --detach 5af32e378dcb93c9e881ace83cc5a3f5d373fe60
python -m interactionbench_yahmp.stage_g1 \
  runs/upstream/mjlab/src/mjlab/asset_zoo/robots/unitree_g1/xmls runs/yahmp/models/g1
python integrations/godot/export_g1.py runs/yahmp/models/g1/g1.xml runs/yahmp/g1.glb
curl --fail --location \
  https://raw.githubusercontent.com/hucebot/yahmp/7953a1f4b72995a8c819d7dcde7e488574512b79/assets/models/g1_yahmp.onnx \
  --output runs/yahmp/policies/g1_yahmp.onnx
```

Download the [authors' retargeted motion archive](https://drive.google.com/file/d/13GOHVAp5plhQCbUCrOnD_aOkqwy46gHi/view). Extract `accad_B9____Walk_turn_left_90.npz` and `sfu_0018_DanceTurns001.npz` and put both files under `runs/yahmp/motions/`.

```sh
python -m interactionbench_yahmp.setup_demo \
  runs/yahmp/motions/accad_B9____Walk_turn_left_90.npz runs/yahmp \
  --model models/g1/g1.xml --policy policies/g1_yahmp.onnx --name walk-turn
python -m interactionbench_yahmp.setup_demo \
  runs/yahmp/motions/sfu_0018_DanceTurns001.npz runs/yahmp \
  --model models/g1/g1.xml --policy policies/g1_yahmp.onnx --name dance-turns

interactionbench run runs/yahmp/walk-turn.json --run-id walk-turn \
  --viewer yahmp --registry integrations/godot/viewers.toml
interactionbench run runs/yahmp/dance-turns.json --run-id dance-turns \
  --viewer yahmp --registry integrations/godot/viewers.toml
```

Setup writes the setups `runs/yahmp/walk-turn.json` and `runs/yahmp/dance-turns.json` (schema `interactionbench.setup.v1`) and a reference for each. Setups written before 0.2.0 must be generated again with these commands. The same `runs/yahmp/g1.glb` works for both. For headless trials, omit `--viewer` and `--registry`. Outcomes are saved under `runs/yahmp/runs/`. To open a saved outcome, export it and launch the viewer:

```sh
interactionbench export runs/yahmp/runs/walk-turn runs/yahmp/walk-turn-replay.json
interactionbench view runs/yahmp/walk-turn-replay.json \
  --viewer yahmp --registry integrations/godot/viewers.toml
```

The setup command reads the released `fps`, `root_pos`, `root_quat_w`, and `joint_pos` arrays in the G1 model's joint order and derives velocities in MuJoCo coordinates. The reference it writes carries a provenance block naming the source motion and its hash, the conversion, and the target model hash. `stage_g1` adds unit-gear torque motors with the mjlab 1.2 effort limits (5 to 139 Nm by joint) and armatures; the built-in MuJoCo simulation clamps any request above those limits and records the clamp in the effort receipts. To control two robots, supply a paired G1 reference and use `"grouping": "per_actor"`. Each G1 gets its own policy state and reference.

## Use the controller in your own setup

Set `controller` to `{"name":"yahmp","settings":{"model":"policies/g1_yahmp.onnx"}}`, with the ONNX path relative to the setup file. The outcome manifest records the policy hash, the ONNX Runtime version, and the execution provider. Supply a prepared G1 reference or a retargeter that produces one. Use a free pelvis and 29 unit-gear torque motors with appropriate effort limits. Set `simulation.timestep_ns` to `5000000` to match the upstream simulation step. The policy runs at 50 Hz.

For a raw InterHuman clip, `interactionbench retarget-setup --retargeter omni --controller yahmp --controller-settings '{"model":"policies/g1_yahmp.onnx"}' --grouping per_actor` writes such a setup. See [Track an OmniRetarget reference with YAHMP](../../docs/motion-import.md#track-an-omniretarget-reference-with-yahmp), which also shows how to reuse one prepared reference with PD.

The adapter follows the [upstream MuJoCo deployment script](https://github.com/hucebot/yahmp/blob/7953a1f4b72995a8c819d7dcde7e488574512b79/src/yahmp/scripts/deploy/run_yahmp_onnx_mujoco.py). The [authors' license](https://github.com/hucebot/yahmp/blob/7953a1f4b72995a8c819d7dcde7e488574512b79/LICENSE) covers the separately downloaded policy.

The released Walk and Turn and Dance Turns clips have completed in earlier local trials. Longer custom clips have failed, and no upstream parity comparison is part of this repository. See the [scope page](../../docs/scope.md#validation-envelope).
