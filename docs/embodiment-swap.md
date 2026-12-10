# Swapping a CoDance partner from a G1 to a human

This page explains how to turn the CoDance waltz from "a G1 dancing with a G1-shaped partner" into "a G1 dancing with a human partner" while running the same setup. It also explains what would change with real human motion data, and what the retargeting plugin system can and cannot do today.

Short version: the robot is unchanged and still controlled by the CoDance policy in MuJoCo. The partner is still a kinematic replay of the recorded human dance. The partner now has a human body in the simulated scene and is drawn as a skinned human in Godot. The robot's motion is bit-for-bit identical to the two-G1 run, because in this clip the two dancers never touch except through the released wrist springs.

## 1. What the two-G1 waltz is

The CoDance release ships one waltz clip, `ml_human_fwd_s3`, with two actors.

| Actor | Role | How it moves |
| --- | --- | --- |
| `robot` | The Unitree G1 under test | Physically simulated in MuJoCo at 200 Hz. 29 position servos receive impedance commands from the released `decoupled` ONNX policy at 50 Hz. |
| `partner` | CoDance's `g1_human`: the human's dance recorded onto a G1 skeleton | Kinematic. Its recorded joint angles are replayed every 4 simulation ticks (50 Hz), and each body becomes a MuJoCo mocap body that the robot can push against but never move. |

The pipeline that produces the setup:

1. `integrations/codance/export_waltz.py` runs inside the pinned CoDance checkout. It writes `export.json`, both MJCF models, the policy, and four motion arrays: `free_motion` (the robot's reference), `human_motion` (the partner), `robot_motion` (the spring anchor), and `contact` (spring events and compliance).
2. `python -m interactionbench_codance.setup_demo` turns the export into `setup.json`: `reference.json` holds the robot and partner tracks, `assets/partner-replay.npz` holds the partner replay, `assets/compliance.npz` holds the policy's stiffness input, and `assets/force-*.npz` holds the wrist-spring targets.
3. `interactionbench run` builds an Environment with the `codance` controller and the `codance-mujoco` simulation and saves the trial's outcome.

The partner reaches the setup through four channels. Each one matters when the partner's embodiment changes.

| Channel | What the robot gets from the partner | Where it is defined |
| --- | --- | --- |
| Policy observation | The partner's `pelvis`, `left_knee_link`, and `right_knee_link` positions, expressed in the robot's pelvis frame, with 50 frames of history | Checkpoint metadata `observation_params`, read by `policy.py` |
| Collision | Contact with the partner's pelvis, hip joints, thighs, shins, and feet only. The partner's torso, arms, and hands have no collision geometry in the release. | The partner MJCF (`contype 0`, `conaffinity 1` on leg geometry) |
| Hand interaction | None from the partner at run time. Seven released wrist-spring events pull the robot's wrists toward recorded setpoints, captured relative to the robot's own torso. | `spring_effects` in the simulation settings |
| Rendering | Body poses in the outcome | The viewer |

A full 1,940-tick trial (9.7 s) of the released waltz reports no contact at all between robot and partner. Every physical exchange in this clip goes through the wrist springs, which are active in 1,469 of the 1,940 intervals.

## 2. Three meanings of "make the partner a human"

| Level | What changes | Possible for this clip |
| --- | --- | --- |
| A. Skin only | The viewer draws a human avatar over the same G1-shaped partner. The simulation is untouched. | Yes |
| B. Human body, same skeleton | The partner's collision and visual shapes become human-shaped. Skeleton, joint layout, and motion stay identical, so the policy's inputs are unchanged. | Yes. This variant uses level B. |
| C. Human skeleton, human motion | The partner uses a human skeleton (for example SMPL) driven by the original human motion capture. | No. See below. |

Level C is not possible with the pinned release. The CoDance dataset at the pinned revision contains only checkpoints and contact tracks. The CoDance repository at commit `77877549` stores the waltz motions only as `data/reference_motion_edits_g1_g1_waltz/20260224_001_human.npz` and `..._robot.npz`, both on G1 skeletons. No SMPL, BVH, or other human-skeleton version of this dance is published.

## 3. Derive and run the variant

### Step 1: confirm what the partner data is

The exported `human_motion` array has 29 joint angles and 30 body frames per sample, with the same names as the robot's G1 bodies. It is a G1 skeleton. The partner stands about 1.33 m tall, with hips at 0.69 m, knees at 0.35 m, and shoulders at 1.08 m.

### Step 2: build a human body on the partner's skeleton

`interactionbench_codance.human_partner.build_human_partner()` loads the partner MJCF with `MjSpec`, deletes every G1 mesh, and attaches human-proportioned shapes to the same bodies:

| Body | Shape | Collides with the robot |
| --- | --- | --- |
| `pelvis` | Capsule across the hips, radius 10 cm | Yes, as in the release |
| `*_hip_roll_link` (hip joints) | Sphere at each hip, radius 7.5 cm | Follows the source body's collision settings |
| `*_hip_yaw_link` (thighs) | Capsule hip to knee, radius 6.8 cm | Yes |
| `*_knee_link` (shins) | Capsule knee to ankle, radius 5 cm | Yes |
| `*_ankle_roll_link` (feet) | Capsule heel to toe, radius 3 cm, resting on the floor | Yes, with the release's foot friction |
| `torso_link` | Abdomen, chest, neck, and a head sphere reaching 1.34 m | No, as in the release |
| Shoulder, elbow, wrist links | Upper arm, forearm, and hand capsules | No, as in the release |

The function keeps each body's original mass and inertia, copies the release's contact filtering, friction, and solver parameters, and checks that the compiled skeleton (joints, joint addresses, axes, body tree, rest configuration) is identical before writing `model.xml`.

The skeleton is kept on purpose. The policy reads the partner's pelvis and knee positions, so keeping the skeleton keeps those inputs exactly where the policy was trained to see them. A human with adult proportions would move the pelvis and knees, which would put the policy outside its training distribution and turn this into a different setup.

### Step 3: derive the new setup

`python -m interactionbench_codance.human_partner SOURCE/setup.json OUTPUT --avatar AVATAR.glb` copies the staged waltz and changes only what the new body requires:

| File | Change |
| --- | --- |
| `setup.json` | `actors.partner.model` points to the generated human model. Control, motion and output settings are preserved. A selected static scene is materialized into local file providers with identical scene-data hashes. |
| `reference.json` | The partner's `model_sha256` becomes the human model's hash. A `provenance` block of kind `embodiment_swap` records the source reference, the old partner hash, and what was left unchanged. The motion numbers are untouched. |
| `assets/partner-replay.npz`, robot model, policy, compliance, springs | Copied byte for byte |
| `partner-geometry.json` | The human shapes in the viewer's geometry format |
| `partner-avatar.json`, `assets/partner-avatar.glb` | Only with `--avatar`: the rig that maps partner bodies to avatar bones |

Only declared input files and model bundles are copied; exported meshes, old replays, outcomes and unrelated files beside the source setup are left behind. Static scenes from installed providers are resolved once and saved with verified assets; the original provider records stay in derivation provenance. Shared actor model bundles are preserved whole. The command refuses a source whose reference does not match its partner model, a source that does not use the `codance-mujoco` simulation, and an output inside the source folder.

### Step 4: run it

```sh
interactionbench run runs/codance-human-partner/setup.json --run-id human-partner
```

The CoDance simulation already accepted any kinematic partner with a floating root; the replay width follows the partner model. No controller or simulation code changed for this step.

### Step 5: compare with the two-G1 trial

| Measure | Two G1s | G1 and human |
| --- | --- | --- |
| Status | Completed, 1,940 ticks | Completed, 1,940 ticks |
| Robot-partner contacts | 0 intervals | 0 intervals |
| Intervals with an active wrist spring | 1,469 | 1,469 |
| Lowest robot pelvis height | 0.639 m | 0.639 m |
| Robot pelvis position difference between trials | | 0.0 m at every sample |
| Partner pelvis and knee positions | | Identical |

The robot behaves identically because nothing it senses or touches changed: its observations of the partner are the same and the two never collide. The swap is therefore a clean demonstration of the plumbing, not evidence about how the policy reacts to a human body. A clip where the dancers' legs touch, or a partner with different proportions, would be needed to see a behavioural difference.

### Step 6: render the partner as a human

The Godot viewer selects assets per actor:

| Option | Effect |
| --- | --- |
| `--actor-glb robot=g1.glb` | The robot uses the G1 meshes; other actors do not. Without this, both G1-named skeletons would receive G1 meshes. |
| `--actor-avatar partner=partner-avatar.json` | The partner is drawn as a skinned humanoid avatar. |
| `--geometry-file partner-geometry.json` | The partner is drawn with its collision and body shapes. This works without any avatar download. |

The avatar driver ([`avatar.gd`](../src/interactionbench/godot/avatar.gd), part of the Godot project installed with the package as `interactionbench/godot`) reads the rig file written in step 3. For each mapped Biped bone it computes `W = D * A * W_rest`: `D` is the partner body's rotation from its rest frame, `A` aligns the avatar bone's rest direction with the partner segment's rest direction (using the character's left, forward, or up axis to fix the twist), and `W_rest` is the bone's rest rotation. Unmapped bones (spine segments, neck, head, clavicles, fingers, toes) keep their rest pose relative to their parent. The avatar is scaled to the partner's hip-to-ankle length (0.79 for the Rocketbox female avatar) and anchored at the hip midpoint every frame.

| Avatar bone | Driven by partner body | Segment used for alignment |
| --- | --- | --- |
| Pelvis | `pelvis` | pelvis to torso |
| Spine | `torso_link` | torso to the shoulder midpoint |
| Thigh | `*_hip_yaw_link` | hip to knee |
| Calf | `*_knee_link` | knee to ankle |
| Foot | `*_ankle_roll_link` | forward and slightly down |
| UpperArm | `*_shoulder_yaw_link` | shoulder to elbow |
| Forearm | `*_elbow_link` | elbow to wrist |
| Hand | `*_wrist_yaw_link` | forward |

Checked on every fifth frame of the released waltz, every driven avatar bone stays within 6 degrees of its partner segment. The test suite checks a 10-degree bound on every eighth replay frame.

### Step 7: record the GIF

The viewer can auto-play a replay, follow the dancers, fix the camera, add a caption, hide the playback row, and quit at the end. Godot's movie writer renders the frames and `ffmpeg` builds the GIF. `g1.glb` and `partner-avatar.json` are the files written by the [human partner variant](../integrations/codance/README.md#human-partner-variant) commands.

The Godot project is installed with the package. Godot writes its import cache into the project it runs, so the recipe runs the same writable copy that the [Godot registry](../integrations/godot/viewers.toml) names `{godot_project}` (see [viewer format](outcomes.md#viewer-format)): `prepared_project()` checks that copy, creates it in the per-user cache when needed (`INTERACTIONBENCH_CACHE_DIR` chooses another folder), and prints its absolute path. Run it with the `python` of the environment where InteractionBench is installed. The quotes keep paths that contain spaces intact.

```sh
interactionbench export runs/codance-human-partner/runs/human-partner \
  runs/codance-human-partner/human-partner-replay.json
R="$PWD/runs/codance-human-partner"
P="$(python -c 'from interactionbench.viewer_project import prepared_project; print(prepared_project())')"
mkdir -p "$R/frames"
godot --path "$P" --resolution 960x540 --fixed-fps 20 \
  --write-movie "$R/frames/f.png" -- --source "$R/human-partner-replay.json" \
  --actor-glb "robot=$R/g1.glb" --actor-avatar "partner=$R/partner-avatar.json" \
  --autoplay --exit-at-end --follow --no-controls --camera 330,1.9,0.2 \
  --caption "G1 robot: CoDance policy in MuJoCo   |   Human partner: kinematic replay"
ffmpeg -framerate 20 -i "$R/frames/f%08d.png" -vf "scale=720:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle" \
  -loop 0 "$R/waltz-human-partner.gif"
```

This movie/GIF recipe uses a POSIX shell with `godot` and `ffmpeg` on `PATH`. If you selected the engine with `GODOT`, replace the direct `godot` command above with `"$GODOT"`; the shell command does not go through InteractionBench's executable discovery. The movie writer needs a desktop session; it does not run with `--headless`.

## 4. What a real human skeleton would require

If human motion for the partner were available (for example SMPL joint rotations from motion capture), level C would need these steps. Items marked "missing" do not exist yet.

1. **Source motion.** The [InterHuman importer](motion-import.md) converts a raw paired InterHuman PKL into `interactionbench.joint-motion.v1`, preserving shared placement and time. General BVH, standalone SMPL parameter files and other PKL formats are not imported.
2. **Human model.** The importer also generates a paired primitive MJCF source model with floating roots, ball joints and named bodies for reference preparation. It is not a physically qualified human or a general replay-actor integration. Reusing that skeleton as a partner still needs the motion-provider and controller mappings below. A separately obtained model must comply with its asset license.
3. **Partner motion.** Express the human motion on that model, which is direct if the model uses the source skeleton. Missing as a plugin (see section 5).
4. **Robot reference.** The robot still needs a G1 reference. Today it comes from CoDance's own G1 data. From human motion it would come from a retargeter such as GMR or OmniRetarget.
5. **Policy inputs.** The policy expects partner bodies named `pelvis`, `left_knee_link`, and `right_knee_link`. A human model with other names needs a body-name map in the CoDance controller. Missing.
6. **Distribution shift.** The policy was trained against a G1-sized partner. A full-size human moves the pelvis and knees, so behaviour must be re-validated and may degrade.
7. **Wrist springs.** The released spring targets were recorded against the G1-sized partner's hands. A partner with longer arms would hold hands elsewhere, so the spring targets would have to be regenerated from the human's hand positions. Missing.
8. **Simulation.** Already supported: the CoDance simulation accepts any kinematic partner with a floating root and samples quaternions correctly for ball joints.
9. **Rendering.** Already supported: write an avatar rig that maps the human model's bodies to avatar bones.

## 5. Is there a retargeting plugin that chooses what gets retargeted into what?

Partly. Here is what exists and what does not.

| Capability | Status |
| --- | --- |
| A retargeter plugin interface (`interactionbench.retargeters`) that receives the source file and every actor's model | Exists |
| Choosing one retargeter and its settings per setup (`"retargeter": {"name": ..., "settings": ...}`) | Exists |
| Choosing the target embodiment per actor through that actor's model file | Exists, as long as the retargeter supports the model |
| GMR: SMPL-X joint motion to robots GMR supports (G1 and others) | Exists; one robot type for all actors |
| OmniRetarget: SMPL joint motion to two G1s | Exists |
| Choosing a different retargeter per actor (for example GMR for the robot and none for a human partner) | Missing |
| Any retargeter whose target is a human body | Missing |
| Any retargeter from a robot skeleton back to a human (G1 to SMPL) | Missing |
| CoDance going through the retargeter interface | Not used: CoDance's motions are already on G1 skeletons, so `setup_demo` writes the reference directly |

The embodiment swap on this page did not need retargeting, because it kept the partner's skeleton. A swap to a real human skeleton would need per-actor retargeter selection plus a human-target retargeter, and neither exists. How per-actor selection should look in the setup format (for example a `retargeter` entry on each actor) is a design decision that has not been made.

## 6. Limitations

- The human partner is about 1.33 m tall with the G1's joint spacing, because that is the only skeleton the dance exists on.
- The avatar is a separate asset. The repository does not ship or convert avatars. The avatar must be a GLB with a 3ds Max Biped skeleton (`Bip01` bone names), such as a Microsoft Rocketbox avatar (MIT license) converted to GLB.
- The avatar's head, neck, spine segments, and fingers follow their parents, because the G1 skeleton has no joints for them.
- The GIF is rendered from the recorded replay, not live, and is not a real-time measurement.
- Matched parity with the upstream CoDance simulator remains unverified, as for the two-G1 waltz.
