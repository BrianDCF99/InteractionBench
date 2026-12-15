# Assisted PD: root-assisted MuJoCo tracking

`interactionbench-assisted-pd` registers one simulation, `assisted-mujoco`. It is the built-in MuJoCo simulation plus explicit, reported assistance on each actor's floating root. Use it with the built-in `pd` controller to record reference tracking in which the simulation helps the robots. Label such trials **Assisted PD**: the controller is the unchanged built-in PD, and the simulation adds external wrenches that the robots' own motors do not produce.

**This is assisted tracking, not autonomous balance.** An outcome from `assisted-mujoco` does not show that a controller can keep a robot upright, track a motion, or complete an interaction by itself. Report it as assisted, together with the gains, limits, and gravity compensation fraction stored in its manifest.

The built-in `mujoco` simulation has no root assistance. Installing this package does not change it: a setup is assisted only when it names `assisted-mujoco`.

## Install

From the repository root:

```sh
python -m pip install '.[simulation]' ./integrations/assisted_pd
```

Install the core from this same checkout: the plugin requires the protected MuJoCo force-hook API and rejects older cores that lack it, even if their package version also says 0.3.0.

The package downloads nothing and ships no models or motion. You provide the actor models and a saved reference.

## Setup

The setup keeps the built-in `pd` controller with explicit gains and selects the simulation by name. The top-level `reference` and `simulation.settings.reference` must name the same saved reference file:

```json
{
  "schema": "interactionbench.setup.v1",
  "actors": {
    "person1": {"model": "models/g1/g1.xml", "translation": [0.0, -0.5, 0.0]},
    "person2": {"model": "models/g1/g1.xml", "translation": [0.0, 0.5, 0.0]}
  },
  "reference": "reference.json",
  "controller": {"name": "pd", "settings": {"kp": 30, "kd": 2, "period_ticks": 1}},
  "simulation": {
    "name": "assisted-mujoco",
    "timestep_ns": 1000000,
    "ticks": 2740,
    "sample_every": 4,
    "settings": {
      "reference": "reference.json",
      "root_translation_kp": 7000,
      "root_translation_kd": 1000,
      "root_rotation_kp": 2000,
      "root_rotation_kd": 20,
      "root_force_limit_n": 1500,
      "root_torque_limit_nm": 250,
      "gravity_compensation_fraction": 0.5
    }
  }
}
```

```sh
interactionbench run setup.json --run-id assisted
interactionbench inspect runs/assisted
```

The model paths, actor names, tick count, and PD gains above must match your actual inputs. The explicit 1 ms timestep and rotational damping of 20 differ from the package defaults and were checked for the paired G1 hug recording. Choose gains and timestep together for the physical model; the larger default damping at 5 ms produced rotational jitter in that recording. `reference.json` is a reference saved by `interactionbench prepare` or a conversion script, as described under [motion inputs](../../docs/setups.md#motion-inputs). A setup that prepares its reference with a `retargeter` at run time is not supported: the simulation reads its reference when it is built, before preparation runs a retargeter. Prepare and save the reference first.

### Settings

`reference` is required. Every other key is optional and takes the default below. The manifest records every effective value, including defaults. Numbers must be finite JSON numbers; booleans, strings, `NaN`, and infinities are rejected, as are unknown keys.

| Setting | Default | Unit | Meaning |
| --- | --- | --- | --- |
| `reference` | required | path | Saved `interactionbench.reference.v1` `.json` file, relative to the setup folder and inside it |
| `root_translation_kp` | 7000 | N/m | Root position stiffness, nonnegative |
| `root_translation_kd` | 1000 | N s/m | Root linear velocity damping, nonnegative |
| `root_rotation_kp` | 2000 | N m/rad | Root orientation stiffness, nonnegative |
| `root_rotation_kd` | 80 | N m s/rad | Root angular velocity damping, nonnegative |
| `root_force_limit_n` | 1500 | N | Limit on the Euclidean norm of each root force, positive |
| `root_torque_limit_nm` | 250 | N m | Limit on the Euclidean norm of each root torque, positive |
| `gravity_compensation_fraction` | 0.5 | 1 | Share of each body's weight offset by an upward force, from 0 to 1 |

Setting all four root gains to 0 turns root assistance off, and a fraction of 0 turns gravity compensation off. With both off, the simulation reproduces the built-in `mujoco` simulation exactly for the same commands (this is tested).

## What is applied

The simulation extends the built-in `MujocoSimulation` ([source](../../src/interactionbench/mujoco_simulation.py)) through its protected `_before_step` hook. The built-in class validates each command batch, writes the joint torques, runs one `mj_step` per tick, and produces the contact rows and effort receipts. Before that step, for the interval that starts at tick `t`, this simulation:

1. clears `mjData.xfrc_applied`;
2. samples its reference with `Reference.at(t * timestep_ns)`, the same sampling the Environment uses for controller targets: positions and velocities are interpolated linearly, quaternions by slerp, and after the last frame the last configuration is held with zero velocity;
3. computes one root wrench per actor and one weight offset per body, as below;
4. writes their sum to `xfrc_applied` once and reports each of them as an effect of that interval.

Nothing else changes. The simulation never writes `qpos` or `qvel` after reset, never teleports or clamps a body, adds no kinematic constraint, leaves global gravity and MuJoCo's `body_gravcomp` unchanged, and does not alter the controller's commands. `reset` clears `xfrc_applied`, and every interval rewrites it from zero, so wrenches never accumulate across intervals or trials.

### Root assistance

For each actor, with `p` and `v` the root body origin's world position and linear velocity, `q` its body-to-world WXYZ orientation, and `w` the free joint's angular velocity in body axes:

```text
force  = kp_t * (p_ref + translation - p) + kd_t * (v_ref - v)
torque = kp_r * log(q_ref * conj(q)) + kd_r * (R(q_ref) w_ref - R(q) w)
```

- `p_ref`, `q_ref`, `v_ref`, and `w_ref` are the reference root's position, orientation, linear velocity, and body-axis angular velocity at tick `t`, read from the actor's own model layout.
- `translation` is the actor's setup `translation`. It is added to the reference root position with the same addition the built-in reset applies, so a translated actor has a translated target and an actor that starts on its reference feels no root wrench.
- `log(q_ref * conj(q))` is the world rotation vector (axis times angle in radians, angle from 0 to pi) of the shortest rotation that turns the current orientation into the target. It does not depend on the sign of either quaternion. A positive component turns the body toward the target about that world axis.
- Both angular velocities are rotated into world axes by their own orientations before they are compared, following MuJoCo's free joint convention (world linear velocity, body-axis angular velocity).
- Each of `force` and `torque` is scaled down, keeping its direction, if its norm exceeds its limit. The unscaled request is kept in the receipt.
- The wrench is applied through `xfrc_applied` of the root body, which MuJoCo applies at that body's centre of mass. The position error is measured at the body origin, and the torque is a pure world torque.

Each actor's root is found by its own free joint, so actors may use different models and root names.

### Gravity compensation

Every body of an actor that has mass and moves with the actor receives the constant world force `-fraction * mass * gravity` at its centre of mass, with gravity from the compiled model. Massless bodies, such as markers, receive nothing. With fraction 1 the bodies are weightless; with 0.5 every body falls with half of gravity when nothing else acts on it.

## Receipts

Every `Step.effects` lists each wrench applied during that interval as an `ExternalEffect` with kind `prescribed_wrench`, the actor, the body name in the actor's own model, `active: true`, the world `force` and `torque` that were written to the engine, and `point`, the body's centre of mass at the start of the interval. Disabled components are neither applied nor listed. The listed wrenches add up exactly to the `xfrc_applied` array used for the step; replaying only the listed wrenches through the built-in simulation reproduces every state, contact row, and effort receipt bit for bit (this is tested).

| `effect_id` | `detail` |
| --- | --- |
| `<actor>/root_assistance` | `tick`, `reference_time_ns`, target and current position, `orientation_wxyz`, linear and world angular velocity, `position_error`, `rotation_error`, `requested_force`, `requested_torque` and their norms, `force_limit_n`, `torque_limit_nm`, `force_capped`, `torque_capped`, `gains`, `frame: world`, `application_point: body_com`, `error_point: body_origin` |
| `<actor>/gravity_compensation/<body>` | `fraction`, `mass_kg`, `gravity_m_s2`, `frame: world`, `application_point: body_com` |

Contacts and effort receipts are those of the built-in simulation: contacts are kept from every solver step, and every actuated joint has an `AppliedEffort` per tick. Contact forces in an assisted trial are produced with the assistance acting; attribute them accordingly. See the [evaluation data contract](../../docs/evaluation.md).

## Metadata

`manifest.simulation` keeps every built-in MuJoCo entry. `capabilities` keeps `effort_receipts: per_tick` and `contact_observation: solver_step` and declares `external_effects: per_tick`. `body_gravity_compensation` is true when the fraction is above 0; the offset is applied as external forces, not through MuJoCo's `body_gravcomp`. `assistance` adds:

- `display_label` (`Assisted PD`), `kind` (`assisted_tracking`), `autonomous_balance` (`false`), and a plain-language `statement`;
- `settings`, every effective setting including defaults;
- `reference`: the setup-relative `path`, the file's `sha256`, `document_sha256` and `motion_sha256` (equal to the manifest's `reference_sha256` and `reference_motion_sha256` when the setup uses the same file), the frame count and duration, the sampling rule, and each actor's `model_sha256`;
- `root`: whether it is enabled, `gains`, `limits`, the control law, and each actor's root body and translation;
- `gravity_compensation`: whether it is enabled, the fraction, the method, the gravity vector, and the compensated bodies and mass of each actor.

## Viewer label

The viewer does not read the manifest. To label an assisted trial, pass the display label as a caption, for example with a registry entry of your own whose `--path` points at `integrations/godot` (the [viewer](../godot/viewer.gd) accepts `--caption TEXT`):

```toml
[viewers.assisted-pd]
argv = ["godot", "--path", "/absolute/path/to/integrations/godot", "--", "--source", "{source}", "--caption", "Assisted PD"]
```

## Requirements and limits

- **Matched model and reference.** The assistance pulls each root toward whatever the reference contains for that actor's model. The reference must be prepared for exactly the configured actors and model files: its `model_sha256` values are checked against the actor models, and `reset` must start at the reference's first frame (the Environment does this when the setup's `reference` is the same file). These checks catch a different file or model, not a poor retarget. A reference that is physically implausible for the model, penetrates the floor, or disagrees with the other actor still gets assisted toward, which can push robots into the floor or into each other.
- **Supported layouts.** Each actor needs exactly one free joint, on a direct child of the world, and every body of the actor must belong to that root's tree. Fixed-base models, several floating bodies, detached static bodies, and free joints below another body are rejected rather than guessed at. The built-in MJCF profile (unit-gear torque motors on uniquely driven hinges, and so on) still applies.
- **Inputs.** Only saved reference JSON is read; no pickled, NumPy, or other motion format is loaded. The reference is used as saved: nothing is repaired, resampled, clipped, or dropped, and invalid references (for example non-unit quaternions or the wrong actors) are rejected. Joint commands come from the controller and are limited only by the built-in effort limits.
- **No success guarantee.** Assistance can still fail to keep actors upright or on their reference: the norm limits can saturate, joints can hit their torque limits, contacts can oppose the target, and gains that suit one body mass or timestep may not suit another. When it does keep them upright, the result is still assisted. None of the defaults has been tuned or qualified for a particular robot, clip, or interaction.
- `seed` is unused, as in the built-in simulation. Static physical scenes are supported exactly as in the built-in simulation.

## Tests

The tests in [`tests/`](tests/test_assisted_pd_physics.py) generate small floating MJCF models and references and run them in real MuJoCo; no asset is downloaded. They cover translated targets, rotation sign and world axes (checked against MuJoCo's own quaternion and velocity functions), norm limits with the resulting momentum change, gravity compensation dynamics and receipts, separate actors with different root names, reset without accumulated wrenches, exact reproduction of the built-in simulation when disabled, bit-for-bit replay of the reported wrenches, side-effect-free `get_state`, settings and path validation, reference and model identity, unsupported layouts, entry-point registration, physical scenes, and whole `prepare`/`execute` trials with the built-in `pd` controller. They do not run real humanoid models, retargeted human motion, long trials, or a viewer.
