# OmniRetarget integration (`interactionbench-omni`)

Retargets paired human joint motion to Unitree G1 (29-DOF, nq=36) using the
holosoma `InteractionMeshRetargeter` SQP solver, running in an isolated
subprocess so the InteractionBench environment never imports holosoma/torch/CVXPY.

---

## Requirements

| Component | Tested version | Notes |
|-----------|---------------|-------|
| Python | 3.12 | The solver venv must be 3.12 |
| mujoco | 3.17.0 | In solver venv only |
| cvxpy | 1.9.3 | In solver venv; needs CLARABEL |
| clarabel | 0.11.1 | In solver venv |
| numpy | 2.3.5 | In solver venv |
| scipy | 1.18.1 | In solver venv |
| torch | 2.14.1 | In solver venv (holosoma utils.py import) |
| smplx | 0.1.28 | In solver venv (holosoma utils.py import) |
| holosoma | commit b739a6cb | Patched checkout, **not** pip-installed |
| interactionbench-omni | this package | Installed in the InteractionBench environment |

---

## Setup

### 1. Solver environment

Create a separate virtual environment for the solver, outside the InteractionBench
virtual environment. Any stable location works:

```bash
# Requires Python 3.12
python3.12 -m venv /path/to/solver-venv
/path/to/solver-venv/bin/pip install \
    mujoco==3.17.0 numpy==2.3.5 scipy==1.18.1 \
    cvxpy==1.9.3 clarabel==0.11.1 \
    torch==2.14.1 smplx==0.1.28 \
    trimesh==5.2.0 yourdfpy==0.0.60 lxml==6.1.3 \
    viser==1.1.1 tqdm==4.70.1 Jinja2==3.1.6 \
    embreex==4.4.0.post1
```

Verify:
```bash
/path/to/solver-venv/bin/python -c "import mujoco, cvxpy, clarabel; print('ok')"
```

### 2. Holosoma checkout

The pinned upstream commit is `b739a6cb7b1f8b9918669f8f776edb1855bfda1a`.
Clone or point at an existing checkout of [amazon-far/holosoma](https://github.com/amazon-far/holosoma)
at that commit.  Apply `holosoma-joint-type-compat.patch` before use; it ships
inside the `interactionbench_omni` package
(`integrations/omniretarget/src/interactionbench_omni/` in this repository), and the
worker verifies the patch is active at runtime.

From the InteractionBench repository root:

```sh
mkdir -p runs/upstream
git clone https://github.com/amazon-far/holosoma.git runs/upstream/holosoma
git -C runs/upstream/holosoma checkout b739a6cb7b1f8b9918669f8f776edb1855bfda1a
git -C runs/upstream/holosoma apply \
  "$PWD/integrations/omniretarget/src/interactionbench_omni/holosoma-joint-type-compat.patch"
```

Do **not** `pip install` holosoma inside the solver venv.  The worker adds it
to `sys.path` at startup via `holosoma_root`.

### 3. Install this package into the InteractionBench environment

```bash
python -m pip install '.[simulation]' ./integrations/omniretarget
```

---

## Setup entry

Add this entry to your setup JSON:

```json
{
  "retargeter": {
    "name": "omni",
    "settings": {
      "venv_python": "solver-venv/bin/python",
      "holosoma_root": "upstream/holosoma",
      "source_model": "source/paired-actors.xml",
      "actor_prefixes": {"a": "p1_", "b": "p2_"}
    }
  }
}
```

Relative paths in these three settings resolve from the setup file's directory, and
absolute paths are also accepted. For example, with the holosoma checkout from step 2 and a
setup in `runs/my-clip/`, `holosoma_root` is `../upstream/holosoma`. Set the setup's `source` to your paired joint-motion file and
the two `actors` to compatible G1 models. For a raw paired InterHuman PKL,
`interactionbench import-motion` writes both the joint-motion file and the paired
`source_model`, and `interactionbench retarget-setup --retargeter omni` writes this entry;
see [Importing raw InterHuman motion](../../docs/motion-import.md). The retargeter settings do
not depend on the tracking controller; `--controller` selects PD (the default), YAHMP or another
registered controller for the same reference. Run
`interactionbench prepare retarget.json reference.json` to write the reference by itself or
`interactionbench run retarget.json` to prepare the reference and run one trial.

### Required settings

| Key | Type | Description |
|-----|------|-------------|
| `venv_python` | path | Python interpreter in the solver venv |
| `holosoma_root` | path | Root of the patched holosoma checkout |
| `source_model` | path | MuJoCo XML with paired source-actor collision geoms (for stature measurement) |
| `actor_prefixes` | object | Maps actor-id → body-name prefix in `source_model` (e.g. `{"a":"p1_","b":"p2_"}`) |

### Optional settings

| Key | Default | Description |
|-----|---------|-------------|
| `timeout_s` | 3600 | Subprocess wall-clock limit in seconds; a finite positive number |

---

## Source format

`interactionbench.joint-motion.v1` with exactly 2 actors.  Each actor entry:

```json
{
  "joints":          ["pelvis", "left_hip", ...],
  "positions":       [[[x,y,z], ...], ...],
  "rotations_wxyz":  [[[w,x,y,z], ...], ...]
}
```

`joints` must cover all 22 SMPLX_DEMO_JOINTS via the `SOURCE_TO_SMPLX` table
in `worker.py`.  `rotations_wxyz` is required by schema but not used (retained
for GMR compatibility).  Timestamps must start at 0 and increase.

---

## Target model requirements

Each actor model must be a Unitree G1 (29-DOF) model with:
- `nq = 36` (freejoint 7 + 29 hinges)
- Hinge joints in canonical order (verified at startup, not just nq count):

```
left_hip_pitch_joint, left_hip_roll_joint, left_hip_yaw_joint,
left_knee_joint, left_ankle_pitch_joint, left_ankle_roll_joint,
right_hip_pitch_joint, right_hip_roll_joint, right_hip_yaw_joint,
right_knee_joint, right_ankle_pitch_joint, right_ankle_roll_joint,
waist_yaw_joint, waist_roll_joint, waist_pitch_joint,
left_shoulder_pitch_joint, left_shoulder_roll_joint, left_shoulder_yaw_joint,
left_elbow_joint, left_wrist_roll_joint, left_wrist_pitch_joint,
left_wrist_yaw_joint, right_shoulder_pitch_joint, right_shoulder_roll_joint,
right_shoulder_yaw_joint, right_elbow_joint, right_wrist_roll_joint,
right_wrist_pitch_joint, right_wrist_yaw_joint
```

A wrong layout raises `InteractionBenchError` before the subprocess launches. The worker reads joint limits from the compiled target model, so degree units, default classes, and includes are honoured, and it checks that each joint's axis and coordinate address match the upstream solver model.

## Provenance and diagnostics

When `holosoma_root` is a Git checkout, the adapter verifies that its `HEAD` is the pinned commit and refuses any other revision; otherwise it records that the revision could not be checked. The worker verifies at runtime that the compatibility patch is active. The prepared reference carries a provenance block with the expected and verified revision, the patch and worker hashes, the settings, and the worker's full result (normalization, per-actor bounds audit, solver parameters, timings). Worker output goes to stderr, so `interactionbench` stdout stays machine-readable. If the solver fails, the worker's result and the tail of its stderr are attached to the error and saved in the run's `diagnostics.log`.

The adapter and worker speak protocol version 2. The worker rejects other versions; the legacy single `physical_model_path` request form is no longer accepted.

The worker writes `result.json` and, when at least one actor solved, `result.npz`. `result.npz` holds `times` (seconds, copied unchanged from the request) and `qpos_<i>` with shape `(T, 36)` for each actor index `i` that solved. Any ordinary exception during an actor's solve, including `ValueError`, solver errors and failed upstream imports, becomes a failed entry in `actor_meta` and `actor_errors` instead of an uncaught traceback. `KeyboardInterrupt` and `SystemExit` are not caught. Each actor entry records the phase that was running (`import_upstream`, `prepare_inputs`, `build_retargeter`, `patch_check`, `solve`, `validate_output`, or `done`), the completed phases, and `patch_check`:

| `patch_check` | Meaning |
|---------------|---------|
| `passed` | The joint-type check ran to completion and every hinge and slide column was active |
| `failed` | The check ran and found an inactive column: the patch is not applied |
| `incomplete` | The check raised before finishing |
| `not_run` | The actor failed before the check |

An actor's `patch_verified` is true only when its `patch_check` is `passed`. The top-level `patch_verified` is true only when that holds for every actor, and the adapter accepts a result only then.

Normalization scales the shared source stature to the nominal G1 height of 1.32 m. Before any solve, the worker checks that the pinned upstream `RobotConfig("g1").ROBOT_HEIGHT` equals this value and stops with a fatal error if it differs, so a different upstream height can never silently change the solved motion.

The worker does not choose the QP solver. At the pinned revision, upstream `interaction_mesh_retargeter.py` calls `cp.CLARABEL` in both branches of its solve. Its initial-step retry drops the second-order-cone constraints and solves again with CLARABEL. It does not fall back to OSQP or ECOS.

Local paths: the setup's `venv_python`, `holosoma_root`, and `source_model` settings are executable inputs. They are kept as written in the setup and recorded unchanged in the reference provenance. The worker's temporary `request.json` contains the resolved absolute paths it must open, and it is deleted after the run. `result.json`, which is copied into the reference provenance, names files by logical identity: each actor model by actor id and SHA-256, and the upstream solver model by its path inside the holosoma checkout and its SHA-256. Error messages may name local paths. They appear only in that run's diagnostics.

---

## Running tests

```bash
python -m pytest integrations/omniretarget/tests/ -v
```

The adapter and worker tests use generated G1-layout models, a scripted worker and
stand-in holosoma modules, so they need neither the solver environment nor research data.
`test_fixture_reference_parses` is marked `external_assets` and needs
`OMNI_FIXTURE_DIR` pointing at a directory containing `omni-reference.json`.

---

## Known limitations

1. Exactly 2 actors required (shared stature normalization across both).
2. Source schema `interactionbench.joint-motion.v1` only; `rotations_wxyz` ignored.
3. `robot_only`/`ground` task only — no object interaction or climbing.
4. Per-frame CVXPY solver status not exposed by upstream API.
5. Stature is approximate (collision-geometry extent at qpos0).
6. No post-solve floor shift (non-penetration constraint manages floor contacts).
7. Inter-actor coupling not constrained (two independent SQP solves).

---

## Upstream pinned commit

`b739a6cb7b1f8b9918669f8f776edb1855bfda1a` — apply `holosoma-joint-type-compat.patch`.
