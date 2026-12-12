# interaction-eval

> **Upstream reference.** This is the evaluator's own guide, kept as written for its repository
> (`papaya830/evaluation-metrics` `v1.handoff` at `cb234b9`). Its install commands (`pip install -e ".[ib-web]"`),
> `tools/*.py` paths and `python tools/...` or `python3 tools/...` invocations work only in a
> clone of that repository. In InteractionBench (installed from a wheel or a source checkout):
>
> - Install: `python -m pip install 'interactionbench[evaluation]'` (or the `evaluation-core`,
>   `evaluation-web` and `evaluation-video` extras; see the
>   [evaluation guide](../evaluation.md#evaluate-an-outcome)); from a source checkout,
>   `python -m pip install -e '.[evaluation,evaluation-web]'`. The upstream `ib-web` extra is
>   `evaluation-web`.
> - `python tools/NAME.py ARGS` is `evalkit-tool NAME ARGS` with dashes for underscores (for
>   example `evalkit-tool ib-demo check ...`, `evalkit-tool export-gap-curves ...`,
>   `evalkit-tool make-composites ...` for `make_composites2.py`), or
>   `python -m evalkit.tools.MODULE ARGS`; `--ib-repo` is optional (the installed package carries
>   the Godot project). The bash wrappers are found with `evalkit-tool --print-path NAME.sh`.
> - `python -m evalkit COMMAND` also runs as `evalkit COMMAND` and `interactionbench metrics
>   COMMAND`.
> - `configs/`, `web/` and `evalkit/scenarios/` are package data of the installed `evalkit`
>   (`python -c "import evalkit.resources as r; print(r.PACKAGE_DIR)"`); the robot profile
>   `configs/robots/g1_mjlab.yaml` is the packaged `g1_mjlab`.
> - Evaluating saved Outcomes and browsing them (with the four-tab page and its Apply) is
>   `interactionbench evaluate` and `interactionbench results`: see the
>   [evaluation guide](../evaluation.md) and the [capability matrix](capabilities.md), which
>   also lists the evaluator's inherited prototype controls.
>
> Everything below this note is the upstream text, unchanged.

Reproducible metrics, plots and JSON/CSV reports for two-person humanoid interaction
retargeting (InterHuman -> GMR / OmniRetarget -> kinematic replay -> PD controller).
Metric definitions follow `docs/metrics.pdf`; every departure is listed below.

Status: **step 6 of 7** (plus the restructure, default clips, F1 baselines, hand-to-hand candidate, exclusion sets and `export-long`) (schema, io, synthetic data, kinematic metrics, scenarios, interaction metrics, CLI, GMR/OmniRetarget adapters, comparison report with CSV and plots). The PD adapter and the physics metrics (step 7) wait for a saved PD trajectory. Per-metric docs (definition, units,
inputs, "what a bad score means") are added as each metric lands.

## Scenarios (step 3)
`evalkit/scenarios/*.yaml`; logic in `scenario.py` (loading, pair distances, analysis) and `windows.py`
(pure window, phase and success functions). Computed on the HUMAN data, applied to the robot.
- **Contact distance:** per pair `{a, b, symmetric}`, agent 1's role `a` to agent 2's role `b`
  (`torso` = the partner's oriented torso box); `symmetric: true` adds the mirror. Per-frame contact
  distance = the minimum over pairs.
- **Windows:** start when `d < tau` for `k` consecutive frames (window starts at the first of them); end when
  `d > tau + margin` for `k_end` frames (window ends at the first of them). `hysteresis: false` ends at
  `d > tau`, which splits flickering contact into many windows. Several windows per clip are supported.
- **Phases** per window: approach, contact, hold, release (see Assumptions).
- **`metric_scope`:** `whole_clip` metrics (skating, penetration, jerk, whole-clip F1, AWD, ...) vs
  `in_window` metrics (hand gap, success, wrist-in-torso, in-window F1).
- **Success** (robot, in-window): handshake >= 10 consecutive frames with hand distance < 0.3 m and std < 0.15 m;
  hug wrist(s) within 0.45 m of the partner torso for >= 3 frames. Values REPORTED from Beyond Mimicry via the PDF.
- **Reach:** no contact windows. Pass means no robot contact frames; `n_contact_frames = 0`, so F1 is NaN.
- Every analysis output records tau, k, k_end, margin, hysteresis, hold fraction and torso box settings.

## Default clips (`configs/clips.yaml`)
Maps clip id -> scenario -> trigger overrides (`tau_m`, `k_frames`, `margin_m`, `hysteresis`, `k_end_frames`). Defaults: 1137 hug,
377 handshake, 2367 dance, 1000 reach. When `--scenario` is omitted, `evalkit report` / `evalkit run` take the scenario from this
file by clip id (one scenario per clip id in a multi-clip report; `--clips-config` points at another file) and print which entry was
used. An explicit `--scenario` wins and applies no overrides. The overrides are empty: no tuned trigger exists for any of the four
clips (every YAML value is a GUESS). Frame counts of the four clips are in the file comments.

## Adapters (step 5)
Read-only against local paths; nothing is copied into the repo. Only `<runs_root>/<clip>/g1/<method>/`
(`p1.pkl`, `p2.pkl`, `meta.json`) is read; any path containing `hs_out` is refused (frozen outputs).
```
evalkit convert --clip 1137 --method gmr --out data/common      # -> data/common/1137_gmr.npz
evalkit verify-adapter --clip-npz data/common/1137_gmr.npz       # foot heights, keypoints, alignment, observations
evalkit crosscheck --clip-npz data/common/1137_gmr.npz --metrics-json <runs_root>/1137/g1/gmr/metrics.json
```
`--trim-human-tail N` (convert and report; default 0 = refuse): when the robot run has FEWER frames than the human after the stride
(GMR on clips 377 and 2367: 141 vs 142 and 912 vs 913), drop up to N trailing human frames instead of stopping; the count is stored in
`provenance.human_tail_trimmed_frames` and printed. GUESS: GMR drops the last raw frame and `hs_data` keeps raw frames 0, 2, 4, ..., so
an odd raw length leaves one extra human frame. Nothing is padded; the robot is never trimmed. The check is printed
(`frame check <clip>/<method>: robot R frames after stride, human H, difference D, allowed N -> OK / matches`) and stored in
`provenance.frame_check`; with N > 0 the conversion FAILS if the difference is larger than N or negative (robot longer than the human),
and with N = 0 any difference is refused.
`--runs-root` / `--mjcf` come from flags or `configs/paths.yaml` (`runs_root`, `g1_mjcf`).
- **pkl** (`fps, root_pos, root_rot, dof_pos`): `root_rot` is **xyzw** and is converted to wxyz for `qpos[3:7]`;
  `qpos = [root_pos, wxyz, dof_pos]` in MJCF joint order. The pickle is read with a numpy-only unpickler (any other
  class is refused). A file whose joints do not move is refused as frozen.
- **Link positions:** MuJoCo FK (`mj_kinematics`, body origins) on the MJCF **the retargeter itself used**: GMR runs
  with `g1_mocap_29dof.xml`, OmniRetarget runs with holosoma's `models/g1/g1_29dof.xml` (pass it as `--mjcf`;
  `verify-all` does this). **VERIFIED (mujoco, 300 random poses): the two models do NOT agree.** Pelvis, legs and
  ankles match to 0.000 mm, but the waist pivot differs (`waist_roll_link` 9 mm, `torso_link` up to 12 mm) and so
  every arm link (shoulders, elbows, wrists, hands) differs by up to 6.7 mm. Joint names and order are identical.
  Sharing one FK model across the two methods is therefore not accepted. The emitted link set is the config's
  `emit_links` (canonical GMR names; holosoma's `*_rubber_hand_link` is aliased), so both methods have the same links.
  `evalkit compare-models --a <gmr.xml> --b <holosoma.xml>` reproduces the comparison.
- **Joint limits differ between the two models.** VERIFIED: 15 of 29 joint ranges differ; GMR's are narrower, e.g.
  `left_hip_yaw` +-1.57 vs holosoma's +-2.7576 (also hip pitch/roll, waist yaw, shoulder pitch/roll/yaw, elbow).
  Joint-limit observations are computed against the file used for FK. Consequences (arithmetic, VERIFIED; your
  data not yet checked): GMR's `left_hip_yaw` "pinned near -1.57" is GMR's own lower limit; Omni's "violation of up
  to 1.19 rad" is 2.7576 - 1.57 = 1.1876, i.e. Omni sits within holosoma's own limit and exceeds only GMR's
  narrower one. The 29 `dof_pos` columns have the same order in both models.
- **Head point (DERIVED, not a body).** `head_link` in the MJCF is a stub at pelvis height (VERIFIED: at zero pose
  its z equals the pelvis), which is why the old head keypoint gave 0.008 m. `head_mocap` is an ordinary rigid
  child of `torso_link` (VERIFIED: `nmocap = 0`, `body_mocapid = -1`) at (0, 0, 0.40) in the torso frame. The head
  keypoint is `head_point = torso_link origin + R_torso @ (0, 0, 0.40)`, computed at FK time. It equals the
  `head_mocap` FK (tested). VERIFIED at zero pose with the real MJCFs: pelvis-to-head 0.444 m (GMR model) /
  0.454 m (holosoma model), head point 1.201 m / 1.211 m above the ankle origin (holosoma's `torso_link` origin is
  10 mm higher). The height ratio uses this point against the human head joint, both minus the lowest ankle; the
  SMPL head joint sits below the crown while the G1 point is near its top, so expect a ratio above the
  total-height ratio (GUESS: about 0.9 rather than 0.8). `verify-adapter` prints the real value and warns outside
  0.7-0.95.
- **Human:** `global_joint_positions` from `<clip>/g1/omni/work/hs_data/<clip>_p{1,2}.npz` (override with
  `--human-p1/--human-p2/--human-key`), loaded unscaled and unmodified. `p1_raw.npz:human_joints` is not used:
  its value range is about 0.84-0.87 of the hs_data range (REPORTED from your inspection output), which suggests
  it is already scaled for the retargeter (GUESS). `hs_out/human_joints` is never used.
- **Time alignment:** explicit integer stride = `round(robot_fps / human_fps)`, accepted only if the resulting rate is
  within 1% of `--human-fps` (default 30). GMR: 59.94 fps -> stride 2 -> **29.97 fps** (0.1% from 30.0). Output frame
  `i` = native frame `2*i` (263 native frames -> 132, native frames 0, 2, ..., 262). Omni: stride 1, 30.0 fps. If the
  frame counts still differ the adapter stops; it never trims or pads. The clip's `fps` is the robot's resampled rate;
  the human is assumed frame-aligned. **Frame 0 of the robot is ASSUMED to be frame 0 of the human** (GUESS):
  `verify-adapter` prints the MAE of the right-wrist distance at frame lags -10..+10 (raw and scale-normalised),
  whether the minimum sits at the range edge, and how flat it is. The data is never shifted.
- **No floor snap, no smoothing, floor height 0**, recorded in `provenance` and in every result's `meta`.
  (`play_g1_mujoco.py` renders with `--smooth 3 --floor snap`; none of that is applied here.)
- **Observations, recorded and not corrected** (in `provenance.observations`): per-joint limit violations against the
  MJCF ranges (worst first) and near-constant joints. REPORTED by you: GMR `left_hip_yaw` pinned near -1.57 rad;
  OmniRetarget joint-limit violations up to 1.19 rad. Which joints violate is printed by `verify-adapter` (the
  numbers here are from this repo's own check against the MJCF ranges, which may differ from `metrics.json`).
- **Method names** are the run directory names (`gmr`, `gmr_partner`, `omni`, `omni_partner`, `omni_sticking-off`);
  `meta.json` method, options and retarget steps are copied into `provenance.meta`. REPORTED from your `meta.json`
  output: in `omni_partner`, p1 is retargeted with `holosoma_fixed_retarget.py` and p2 with
  `holosoma_partner_retarget.py`. What the partner script does differently is not known to this repo (not read).
  Nothing is known about `gmr_partner` (no meta pasted).
- **Keypoint links** (VERIFIED by reading the retargeters' configs, not data): GMR targets `*_wrist_yaw_link`,
  `*_shoulder_yaw_link`, `*_elbow_link`, `pelvis`; OmniRetarget (holosoma) targets `*_rubber_hand_link`,
  `*_shoulder_roll_link`, `*_elbow_link`, `pelvis_contour_link` (names from holosoma's own G1 model). So the two
  methods optimise different points. Three profiles exist in `configs/robots/g1.yaml` and the one used is named in every
  table, plot and CSV row: **`anatomical`** (default, method-neutral: shoulders at the shoulder-joint centre, wrists
  at the wrist), `gmr_targets` and `omni_targets` (secondary rows). VERIFIED (both MJCFs, identical, zero pose): the
  left-right shoulder width is 0.2004 m (pitch link), 0.2811 m (roll) and 0.2936 m (yaw) against the scaled human
  0.296 x 0.830 = 0.2457 m, and the yaw link is 0.10 m lower than pitch/roll (in the upper arm). The roll link is
  the closest and sits at shoulder height, so `anatomical` uses it; that is a **GUESS** (no body origin is the joint
  centre, and none matches the width). `omni_targets` resolves holosoma's `*_rubber_hand_link` through the alias to
  the canonical `*_rubber_hand`: VERIFIED on the real holosoma XML (with synthetic motion) that the profile runs and
  gives AWD values that differ from the other profiles. The MJCF puts `*_rubber_hand` 0.0415 m from the wrist origin
  in the link frame (VERIFIED). Head and ankle roles are our choice (GMR has no head target).
- **Skating peak:** `verify-adapter` prints the frame, foot, speed, neighbouring speeds and a one-frame-spike flag
  behind the max skating velocity, with the foot speed at the native rate around it. The metric is unchanged.
- **How `hs_data` was made (VERIFIED by reading `interhuman_to_holosoma.py`; its docstring says "UNTESTED first
  version"):** the first 22 SMPL-X body joints from GMR's `load_smplx_file`, `joints[:t:stride]` with stride 2
  (59.94 -> 29.97 fps) and `t` the shorter of the two people; world frame, Z-up, **no floor alignment, no axis
  flip, no resampling**; `height` is stored and holosoma later scales each file by robot height / height. The
  1137 command (from `omni_partner/meta.json`) had no `--shared-height`. So 264 raw frames -> 132 frames (raw 0, 2,
  ..., 262), which matches GMR's 263 native frames resampled with stride 2 (native 0, 2, ..., 262) if GMR dropped the
  last raw frame (GUESS: the lag-0 result for GMR supports it). I did not find any time offset in the converter or in
  `holosoma_fixed_retarget.py` by keyword search; the source of Omni's +3 lag is not known.
- **One command for all of it:** `evalkit verify-all --clip 1137 --runs-root ... --mjcf-gmr ... --mjcf-omni ... --out data/common`
  converts gmr and omni with their own MJCFs, prints the verification, the raw-qpos and raw-human alignment, the
  crosscheck against `metrics.json`, and the model comparison.
- **Cross-check with the existing `metrics.json`:** `evalkit crosscheck` prints that file's scalars verbatim next to
  this repo's foot metrics with every definition named, including rows that imitate "skating > 5 cm/s" and
  "penetration share over 1 cm". The existing file's "grounded" rule is not known, so grounded = z < 0.05 m is an
  assumption, labelled. No equivalence is claimed.
- **Not done yet:** the PD adapter (`pd_*/`, `physics_stats.json`) waits for step 7. `pos_h*_rescaled` (JPE) is not
  produced; JPE is reported as skipped.

### What is verified, and what is not
VERIFIED (ran, or read from a config file): the adapter code on a miniature MJCF built in the tests (quaternion order, FK
positions against hand-computed values, sole height from real foot geometry including a rolled ankle, stride and
frame mapping, refusal of frozen/hs_out/mismatched inputs, provenance round trip); the GMR and holosoma
keypoint targets quoted above.
NOT VERIFIED until you run `verify-adapter` on the lab machine: that the pkl files load with the numpy-only unpickler;
foot z min/median/max on real FK output; the real height ratio; the SMPL-X joint order and Z-up axis of
`global_joint_positions`; the frame-0 mapping and the Omni lag; the skating peak; which joints violate limits.

## Common input format
One npz per clip per method. Z-up, metres, radians.

| key | shape | note |
|---|---|---|
| `fps` | scalar | e.g. 59.94 |
| `link_names` | (J,) str | robot links, order matches `pos_r*` |
| `pos_r1`, `pos_r2` | (T,J,3) | robot link world positions |
| `qpos_r1`, `qpos_r2` | (T,7+n_dof) | `[:3]` base pos, `[3:7]` base quat **wxyz**, then joints |
| `pos_h1`, `pos_h2` | (T,Jh,3) | human reference joints |
| `contact_forces` | (T,2,3), optional | net robot-to-robot force per robot; floor forces excluded |
| `pos_h1_rescaled`, `pos_h2_rescaled` | (T,Jh,3), optional | human rescaled to robot bone lengths (JPE only) |
| `clip_id`, `method`, `robot`, `source` | str | `source` in {`reference`, `physics_output`} |
| `provenance` | JSON str, optional | how the clip was built: source files, stride, frame mapping, observations |

`source` must never be confused: physics metrics take a `reference` and a `physics_output`
clip (same robot, T, fps) and raise `SourceError` otherwise.

## Metrics (one flat list per stage)
Every metric carries four tags: **stage** (kinematic | physics), **unit** (`per_agent` | `pair`; not the value unit, which has its
own column), **scope** (`whole_clip` | `in_window`) and **source** required (`reference` | `physics_output`; kinematic metrics also run
on physics output, but on RAW adapter output with no floor snapping). The tables below are generated from `evalkit/metric_tags.py`
(`evalkit metrics-table --markdown`); a test keeps them equal. `report.json` records carry a `tags` field (`<scope>.<key>` -> tags),
`report.csv` a `tags` column (`stage=..;unit=..;scope=..;source=..`); every existing key is unchanged. All kinematic functions live
in `evalkit/metrics/kinematic.py` and `interaction.py` (arrays in, dict out; units are in the key names); in the result every
metric sits under `whole_clip` or `in_window`. Physics metrics are in `metrics/physics.py` and are not in `report.json` yet.

<!-- metrics:begin -->
**Stage: kinematic**

| metric | kind | unit | scope | source | value unit | definition | bad score means | status |
|---|---|---|---|---|---|---|---|---|
| `skating_duration_frac` | base | per_agent | whole_clip | reference | fraction, lower is better, target 0 | frames where a foot with h < 0.05 m moves horizontally faster than theta, divided by T | feet slide while planted: retargeting artefact. Compare across `theta_sweep`; a ranking that flips with theta is not robust | implemented |
| `skating_max_vel_cm_s` | base | per_agent | whole_clip | reference | cm/s | max horizontal foot speed over near-ground frames | rare but violent sliding that the duration hides. NaN means the foot was never near the ground | implemented |
| `skating_duration_per_stance_frac` | base | per_agent | whole_clip | reference | fraction, lower is better | second, optional denominator: skating frames / stance frames (stance = near-ground frames, or a supplied mask) | same as above; the PDF's `/T` version stays primary. Not claimed comparable to any paper's table | implemented |
| `foot_floor_penetration_duration_frac_{sole,pdf_literal}` | base | per_agent | whole_clip | reference | fraction, lower is better | frames where foot height (z - floor - offset) < 0, divided by T. `sole`: true per-frame sole z. `pdf_literal`: link origin as in the PDF | leg-length mismatch makes the foot sink | implemented |
| `penetration_duration_tol_1cm` | base | per_agent | whole_clip | reference | fraction, lower is better | frames where the true sole z is below -0.01 m (holosoma's penetration tolerance), divided by T; worse robot at the headline | the foot sinks more than 1 cm; ignores the sub-centimetre dips the tolerance-0 duration counts | implemented |
| `foot_sliding_holosoma_style, foot_sliding_holosoma_style_max_speed` | base | per_agent | whole_clip | reference | fraction, lower is better / cm/s | frames where the human foot's xy step is <= 0.01 m (planted) and the robot foot's step is > 0.01 m, divided by frames where either foot is planted; max sliding speed = robot step * fps | the robot foot moves while the human foot stays put. The robot side is the ankle link origin, not a toe | implemented |
| `foot_floor_penetration_max_depth_cm_{sole,pdf_literal}` | base | per_agent | whole_clip | reference | cm, lower is better | deepest sink, same two variants | worst-case floor clip | implemented |
| `inter_robot_penetration_max_depth_cm, _duration_frac, n_inter_robot_penetration_frames` | base | pair | whole_clip | reference | cm / fraction / frames | sphere-per-link overlap between robots (approximation). Overlap on exclusion set 1 (wrist_yaw x torso) is allowed up to `contact_tolerance_cm`; deeper counts with its full depth. Exclusion set 2 (+ rubber_hand x torso) is reported beside it (`inter_robot_penetration_exclusion_sets`); hand x head and hand x hand are always counted | robots interpenetrate | implemented |
| `inter_robot_penetration_*_unexcluded` | base | pair | whole_clip | reference | cm / fraction / frames | every link pair, no tolerance | what the number would be if intended contact counted too | implemented |
| `jerk_mean_m_s3, jerk_std_m_s3` | base | per_agent | whole_clip | reference | m/s^3, lower is better | mean/std of the norm of the third position difference over joints and frames, next to the human baseline | retargeting jitter. Compare against the human value, not against 0 | implemented |
| `contact_preservation_frac` | derived | pair | whole_clip | reference | fraction, higher is better, target 1 | recall at tau = 0.35 m: frames with robot distance < tau among frames with human distance < tau | robot misses contact the human made. NaN (with `n_contact_frames = 0`) if the human never touches | implemented |
| `awd_cross_m (primary), awd_full_m (PDF-literal)` | derived | pair | whole_clip | reference | m, lower is better | mean abs difference of pairwise keypoint distances between the two agents (see Deviations) | the robots are in the wrong spatial relationship | implemented |
| `f1.tau_* (precision, recall, f1, accuracy, n_contact_frames, n_frames)` | derived | pair | whole_clip | reference | fraction, higher is better | contact per frame at tau, y = human distance < tau, yhat = robot distance < tau, micro-averaged | low recall: robot misses contact; low precision: robot touches when it should not | implemented |
| `f1.tau_* (in window)` | derived | pair | in_window | reference | fraction | same, only frames inside the human contact windows | blind to false positives outside the window | implemented |
| `f1_wrist_pdf.tau_*` | derived | pair | whole_clip | reference | fraction | PDF wrist-to-wrist F1 over both hand pairs (for comparing old numbers); `f1_wrist_pdf_any_pair` = min over the four pairs | as above | implemented |
| `hand_gap.in_window, .hold (robot_mean_m, robot_max_m, abs_error_vs_human_mean_m)` | derived | pair | in_window | reference | m, lower is usually better | robot contact distance inside the human window and in its hold phase | hands do not meet | implemented |
| `success.*` | derived | pair | in_window | reference | bool | handshake / hug criterion on the robot (see Scenarios) | interaction did not succeed | implemented |
| `wrist_in_torso.robot, .human_baseline` | base | pair | in_window | reference | fraction | share of window frames with a wrist inside the partner's torso box (see Assumptions) | arms pass through the partner's body | implemented |
| `jpe_m` | base | per_agent | whole_clip | reference | m, lower is better | mean distance from each robot keypoint to the rescaled human; needs `pos_h*_rescaled` | robot pose deviates from its rescaled reference | implemented |
| `window_sensitivity` | base | pair | in_window | reference | - | window boundaries and success over a tau x k grid; says whether they are stable or flip | a flip means the window or success result depends on the trigger parameters | implemented |
| `hug_diagnostics (hand-to-hand gap, trigger sweeps)` | base | pair | in_window | reference | m / frames / s | human distances behind the hug trigger, trigger sweeps, alternative triggers, hand-to-hand gaps | diagnostic only; no headline | implemented |
| `reach_sanity` | base | pair | whole_clip | reference | bool / frames | reach scenarios: pass if no robot frame has a forbidden pair closer than the tau | robot touches when it should not | implemented |
| `observations (joint limits, near-constant joints)` | base | per_agent | whole_clip | reference | rad / counts | recorded, not corrected | see Adapters | implemented |

**Stage: physics**

| metric | kind | unit | scope | source | value unit | definition | bad score means | status |
|---|---|---|---|---|---|---|---|---|
| `global_position_error_m, global_yaw_error_rad` | base | per_agent | whole_clip | physics_output | m / rad, lower is better | PDF 3.3 on the root: mean position and absolute yaw error in world coordinates (reference vs physics output) | root drifts; 0 by construction for pd_pinned_root, so it raises PinnedRootError there | implemented |
| `fall (fell, first_fall_frame)` | derived | per_agent | whole_clip | physics_output | bool per clip | PDF 3.4: z error of anchor / end effector > 0.25 m or root rotation error > 0.8 rad on any frame | robot fell; a flag per clip, aggregated into the fall rate | implemented |
| `mutual_fell` | derived | pair | whole_clip | physics_output | bool per clip | PDF 5.2: either robot fell | at least one robot fell | implemented |
| `large_angle_ratio` | base | per_agent | whole_clip | physics_output | fraction, lower is better | PDF 3.5: fraction of joint-frames with /theta/ > 0.5 rad, floating base excluded | joints saturate at large angles | implemented |
| `contact_force_symmetry` | derived | pair | whole_clip | physics_output | not defined here | PDF 5.4 (symmetric contact in mocap should produce symmetric forces); needs `contact_forces` (T,2,3). Definition not implemented | n/a | not implemented (step 7) |
| `mpjpe, local_tracking_error` | base | per_agent | whole_clip | physics_output | m | not written | n/a | not implemented (step 7) |

**Derived metrics**

| derived metric | formula | base metrics | stage |
|---|---|---|---|
| contact label | per frame: y = d_human < tau, yhat = d_robot < tau | pair_contact_distance (human), pair_contact_distance (robot) | kinematic |
| precision / recall / F1 / accuracy | from TP, FP, FN, TN of the contact label (micro-averaged) | contact label | kinematic |
| contact preservation | recall at tau = 0.35 m | contact label (recall at 0.35) | kinematic |
| AWD (cross, full) | mean /D_robot - ratio * D_human/ over keypoint pairs | keypoint pair distances (robot), keypoint pair distances (human), height ratio | kinematic |
| hand gap error | mean /d_robot - d_human/ over window / hold frames | pair_contact_distance (human, robot), human contact window mask | kinematic |
| task success | handshake / hug criterion on the robot distance inside the window | pair_contact_distance (robot), human contact window mask | kinematic |
| fall rate | share of clips with a fall (z error > 0.25 m or rotation error > 0.8 rad on any frame) | root pose and link z (reference), root pose and link z (physics_output) | physics |
| mutual fall rate | share of clips where either robot fell | fall (robot 1), fall (robot 2) | physics |
| contact force symmetry | NOT IMPLEMENTED (PDF 5.4) | contact_forces (T,2,3) (physics_output) | physics |
<!-- metrics:end -->

Inputs: foot positions `(T,F,3)` chosen by `foot_links` in the robot config, link positions `(T,J,3)`, fps.

## Inputs
What a run reads (nothing is copied into the repo; paths come from flags or `configs/paths.yaml`):
- **Retargeted pkls:** `<runs_root>/<clip>/g1/<method>/p1.pkl`, `p2.pkl` (`fps, root_pos, root_rot` xyzw, `dof_pos`) and `meta.json`
  (read with a numpy-only unpickler; `hs_out` paths are refused).
- **Robot MJCF:** the model the retargeter itself used (`--mjcf-gmr`, `--mjcf-omni`); link positions come from MuJoCo FK on it.
- **Human joint-position npz:** `<runs_root>/<clip>/g1/omni/work/hs_data/<clip>_p{1,2}.npz`, key `global_joint_positions`
  (SMPL-X body joints, Z-up, unscaled; `--human-p1/--human-p2/--human-key` override).
- **Scenario:** `hug | handshake | dance | reach` (or a YAML path), chosen from `configs/clips.yaml` when `--scenario` is omitted.
- **`hand_gap` alias:** `quick` contains only the alias `hand_gap`, which resolves per scenario to the wrist-link gap (hug -> `hand_gap_wrist_min4_hug`,
  handshake -> `hand_gap_wrist_rr_handshake`; GUESS: wrist link rather than hand body as the default, change `alias_of` in the registry); the four explicit
  keys stay selectable. Keys that do not apply to the clip's scenario (the other scenario's hand gap, a metric outside the scenario's metric_scope)
  are skipped with no `not run` line; a key that applies and cannot run (e.g. a missing `rubber_hand` link, no contact window) still prints one.
- **Metric selection:** `--metrics` takes presets from `configs/metric_sets.yaml` (`quick` default, `feet`, `interaction`, `physics`,
  `full`) and/or registry keys; `evalkit list-metrics` and `evalkit cite --metrics ...` print the registry. A selected metric that cannot
  run is printed as `not run: <reason>` in the report (and on the console for `export-long`); it is never dropped silently. JSON and CSV
  always keep every computed key; the selection drives the SELECTED METRICS table, the references footer, `export-long` rows and which
  figure panels are drawn (`--only-selected` also shortens `report.txt`).

## Metric references
Generated from `configs/metric_registry.yaml` (`evalkit/registry.py`; a test keeps this table equal). Sources are **REPORTED from
`docs/metrics.pdf` and NOT checked against the papers**; no authors, years or page numbers are recorded. `origin`: `paper` = as in the
source, `adapted` = from a source with the deviation shown, `custom` = no paper (an inspiration may be named, never a paper). Every record
starts with `verified_against_paper: false`. **To mark a metric verified:** compare it with the paper, then in
`configs/metric_registry.yaml` set that record's `verified_against_paper: true`, add `verified_note: "<what was compared, by whom, when>"`
and update `deviation` to what you found; regenerate this table (`python -c "from evalkit.registry import references_markdown; print(references_markdown())"`
into the block below). `report.json` records carry `origin` and `verified` fields (`<scope>.<key>` -> value) and `report.csv` the same two columns.

<!-- references:begin -->
| key | origin | sources (REPORTED from docs/metrics.pdf) | deviation | verified | needs | stage | unit | scope | source required | status |
|---|---|---|---|---|---|---|---|---|---|---|
| `foot_skating_duration` | adapted | OmniRetarget Table II | theta is not specified in the PDF: default 0.2 m/s (GUESS) plus a sweep (0.05, 0.1, 0.2, 0.5) and a ranking check; near-ground foot height is the true per-frame sole z (link-origin PDF-literal version kept as a secondary key); normalised by T as in the PDF, not by OmniRetarget's desired foot-sticking length (REPORTED from an HTML summary of the paper, unchecked), so not comparable with its Table II; a frame skates if ANY foot does; the stance-frame denominator is an extra output | no | pkls, mjcf, human_npz | kinematic | per_agent | whole_clip | reference | implemented |
| `foot_skating_max_velocity` | adapted | OmniRetarget Table II | max horizontal foot speed over near-ground frames and all feet; near-ground uses the true sole z (see foot_skating_duration); NaN if the foot is never near the ground | no | pkls, mjcf, human_npz | kinematic | per_agent | whole_clip | reference | implemented |
| `foot_penetration_duration` | adapted | OmniRetarget Table II | foot-floor only (the PDF defines only foot-floor; inter-robot is a separate custom metric); primary foot height is the true per-frame sole z, the PDF link-origin height is the pdf_literal secondary key; scored on raw adapter output, floor at z = 0 (GUESS), no floor snap | no | pkls, mjcf, human_npz | kinematic | per_agent | whole_clip | reference | implemented |
| `foot_penetration_max_depth` | adapted | OmniRetarget Table II | same as foot_penetration_duration (true sole z primary, link origin secondary, foot-floor only) | no | pkls, mjcf, human_npz | kinematic | per_agent | whole_clip | reference | implemented |
| `penetration_duration_tol_1cm` | adapted | holosoma eval_retargeting.py, commit b633c2f, Apache-2.0 | holosoma counts a frame when a robot geom's signed distance to ground/object is below -0.01 m; here the same -0.01 m tolerance is applied to the true per-frame sole z of the worse robot, foot-floor only, so it is not holosoma's geometry test | no | pkls, mjcf | kinematic | per_agent | whole_clip | reference | implemented |
| `foot_sliding_holosoma_style` | adapted | holosoma eval_retargeting.py, commit b633c2f, Apache-2.0 | holosoma compares a robot toe-sphere link with a SMPL-H toe joint (step 0.01 m per frame, frame 0 not planted); here the robot side is the ankle_roll link origin (no toe link is emitted) and the human side the SMPL-X foot joint 10/11 (GUESS: joint order), same 0.01 m xy step per frame (about 0.3 m/s at 30 fps), worse robot at the headline; also reports the max sliding speed in cm/s | no | pkls, mjcf, human_npz | kinematic | per_agent | whole_clip | reference | implemented |
| `contact_preservation` | adapted | OmniRetarget Table II | implemented as recall at tau = 0.35 m on the scenario's contact distance (same TP/FN as the F1 recall); NaN with n_contact_frames = 0 when the human never touches instead of dividing by zero; the Table II definition itself is unchecked | no | pkls, mjcf, human_npz, scenario_pairs | kinematic | pair | whole_clip | reference | implemented |
| `jerk` | adapted | InterAgent Table 4; BeyondMimic Table 2 | mean and population std of the norm of the third position difference over joints and frames, reported next to the human mocap baseline; needs T >= 4 | no | pkls, mjcf, human_npz | kinematic | per_agent | whole_clip | reference | implemented |
| `jpe` | adapted | Beyond Mimicry Table 1 | needs the human skeleton rescaled to the robot bone lengths (pos_h*_rescaled), which no adapter produces yet: reported as skipped with a reason | no | pkls, mjcf, human_npz, rescaled_human | kinematic | per_agent | whole_clip | reference | implemented |
| `awd` | adapted | Beyond Mimicry Table 1 | two variants: awd_cross_m (primary) uses only the cross-agent NxN block with human distances scaled by the robot/human height ratio; awd_full_m is the PDF-literal (2N)x(2N) mean with within-agent blocks and zero diagonal, human unscaled. The height ratio is estimated once per clip on the reference variant (GUESS: head z minus lowest ankle z) | no | pkls, mjcf, human_npz | kinematic | pair | whole_clip | reference | implemented |
| `contact_prf1` | adapted | Beyond Mimicry Table 1 | contact is decided on the scenario's contact pairs (wrist-to-torso-box for hug, wrist-to-wrist for handshake), not a fixed pair; PDF section 4.3 does not say which wrist of each agent, so LL+RR (the f1_wrist_pdf default), LR+RL, all four pooled and min-over-four are all reported; micro-averaged over frames; tau 0.2 / 0.35 / 0.5 m; F1 and recall are NaN when there are no contact frames; cells with no contact frames or all frames are marked degenerate | no | pkls, mjcf, human_npz, scenario_pairs | kinematic | pair | whole_clip | reference | implemented |
| `contact_prf1_in_window` | adapted | Beyond Mimicry Table 1 | same as contact_prf1, restricted to frames inside the human contact windows; blind to false positives outside the window (an always-touching robot scores about 1.0) | no | pkls, mjcf, human_npz, scenario_pairs, contact_window | kinematic | pair | in_window | reference | implemented |
| `task_success` | adapted | Beyond Mimicry Table 3 | evaluated on the robot inside the human contact window; handshake std criterion as written (std of distance over distances already < 0.3 m) can never fail, so a position-std variant is also reported (not claimed to be the paper's); hug 0.45 m is reported to the torso-box surface and to the box centre (source definition unverified); thresholds are REPORTED via the PDF | no | pkls, mjcf, human_npz, scenario_pairs, contact_window | kinematic | pair | in_window | reference | implemented |
| `hand_gap` | custom | none (custom) | - | no | pkls, mjcf, human_npz, scenario_pairs, contact_window | kinematic | pair | in_window | reference | alias: hug -> hand_gap_wrist_min4_hug, handshake -> hand_gap_wrist_rr_handshake |
| `hand_gap_wrist_min4_hug` | custom | none (custom) | - | no | pkls, mjcf, human_npz, scenario_pairs, contact_window | kinematic | pair | in_window | reference | implemented |
| `hand_gap_wrist_rr_handshake` | custom | none (custom) | - | no | pkls, mjcf, human_npz, scenario_pairs, contact_window | kinematic | pair | in_window | reference | implemented |
| `hand_gap_handbody_min4_hug` | custom | none (custom) | - | no | pkls, mjcf, human_npz, scenario_pairs, contact_window, rubber_hand_link | kinematic | pair | in_window | reference | implemented |
| `hand_gap_handbody_rr_handshake` | custom | none (custom) | - | no | pkls, mjcf, human_npz, scenario_pairs, contact_window, rubber_hand_link | kinematic | pair | in_window | reference | implemented |
| `wrist_to_torso_box_distance` | custom | none (custom) | - | no | pkls, mjcf, human_npz, scenario_pairs, contact_window | kinematic | pair | in_window | reference | implemented |
| `wrist_in_torso_share` | custom | none (custom) | - | no | pkls, mjcf, human_npz, scenario_pairs, contact_window | kinematic | pair | in_window | reference | implemented |
| `true_sole_foot_height` | custom | none (custom) | - | no | pkls, mjcf | kinematic | per_agent | whole_clip | reference | implemented |
| `sphere_inter_robot_penetration` | custom | none (custom) | - | no | pkls, mjcf, scenario_pairs | kinematic | pair | whole_clip | reference | implemented |
| `baseline_f1` | custom | none (custom) | - | no | pkls, mjcf, human_npz, scenario_pairs | kinematic | pair | whole_clip | reference | implemented |
| `trigger_window_sweeps` | custom | none (custom) | - | no | human_npz, scenario_pairs | kinematic | pair | in_window | reference | implemented |
| `reach_sanity` | custom | none (custom) | - | no | pkls, mjcf, scenario_pairs | kinematic | pair | whole_clip | reference | implemented |
| `adapter_observations` | custom | none (custom) | - | no | pkls, mjcf | kinematic | per_agent | whole_clip | reference | implemented |
| `mpjpe` | paper | GMR Section D | - | no | reference_clip, physics_output_clip | physics | per_agent | whole_clip | physics_output | not implemented |
| `local_tracking_error` | paper | BeyondMimic Fig. 8A | - | no | reference_clip, physics_output_clip | physics | per_agent | whole_clip | physics_output | not implemented |
| `global_tracking_error` | adapted | BeyondMimic Fig. 8A | root position (m) and absolute yaw (rad) error in world coordinates only; raises PinnedRootError for PD runs whose root is pinned to the reference (0 by construction) | no | reference_clip, physics_output_clip | physics | per_agent | whole_clip | physics_output | implemented |
| `large_angle_ratio` | adapted | BeyondMimic Table 2 | shipped 0.5 rad threshold from the PDF, configurable as large_angle.threshold_rad and recorded with the result; not any MJCF's joint limits; floating base excluded; refuses reference data | no | physics_output_clip | physics | per_agent | whole_clip | physics_output | implemented |
| `fall_rate` | custom | none (custom) | - | no | reference_clip, physics_output_clip | physics | per_agent | whole_clip | physics_output | implemented |
| `mutual_fall_rate` | custom | none (custom) | - | no | reference_clip, physics_output_clip | physics | pair | whole_clip | physics_output | implemented |
| `contact_force_symmetry` | custom | none (custom) | - | no | physics_output_clip, contact_forces | physics | pair | whole_clip | physics_output | not implemented |
| `contact_force_profile` | paper | Beyond Mimicry Fig. 4C | - | no | physics_output_clip, contact_forces | physics | per_agent | whole_clip | physics_output | not implemented |
| `terrain_adaptation` | paper | OmniRetarget Table II | - | no | physics_output_clip, terrain_data | physics | per_agent | whole_clip | physics_output | not implemented |
| `object_displacement_error` | custom | none (custom) | - | no | physics_output_clip, object_pose | physics | per_agent | whole_clip | physics_output | not implemented |
<!-- references:end -->

## Viewing results
```
evalkit export-site --reports results/377 results/1137 --videos <video dir> --out site/ --index <your index.html>
cd site && python3 -m http.server 8000      # then open http://localhost:8000
```
`site/manifest.json` has `presets`, `registry` (per metric name: label, unit, better, origin, verified, source), and `clips`
(`{clip_id: {scenario, fps, frames, gap_definition, contact_definition, human: {gap_cm[], contact[]}, runs: [{id, method, stage, video,
source, source_file, fps, n_frames, frames: {gap_cm[], contact[], ctype[], overlap_cm[]}}], values: [{run, metric, value, degenerate}]}}`).
The humanoid (G1 only) is not written. Run id = `method/stage`, stage = `kinematic` or `pd_pinned_root`.
- **Values** come from `report.json` only (same headline rules as `export-long`; `--metrics`, default `full`); a metric that did not run
  has no entry and is printed as `not run: ...`; `degenerate` flags are kept.
- **Per-frame arrays** are computed at export time from the converted clips (`data/common/<clip>_<method>.npz`, read, never copied; run
  `evalkit report` first). `gap_cm`: hug = min over the four wrist pairs, handshake = right-right (wrist-link origins; human = wrist joint;
  not a palm point); other scenarios = the scenario's own contact distance; the manifest states which. `contact`: scenario contact
  distance < the scenario tau (the distance is to the partner's torso box surface for hug). `ctype`: category of the pair with the deepest
  sphere overlap that frame (`hand-hand`, `hand-torso`, `hand-head`, `other`, `none`); `overlap_cm`: that depth (0 if none); the sphere radii
  are ESTIMATES. Human arrays use the same gap and contact definitions. When variants have different frame counts (GMR vs Omni on 377
  and 2367 after `--trim-human-tail`), `clips[...].frames` and `human` come from the longest run and every run has its own `n_frames` and `fps`.
- **Videos** are mapped only by `configs/videos.yaml` (`videos: {<clip>: {<method/stage>: <path relative to --videos>}}`); nothing is
  matched by name, runs without an entry get `video: null` and are printed, mapped files (`.mp4 .webm .mov` only) are copied into
  `site/videos/`. No npz, pkl or raw data goes into `site/`, and `site/` is in `.gitignore`.
- **Licence:** InterHuman is CC BY-NC-SA (REPORTED by you). Videos and per-frame arrays derived from it are derived data: do NOT host
  the site publicly until Payam confirms this is allowed. `http.server` is local only.

## Scenario builder, overview page, live view (overnight additions)
All local only. Nothing here changes an existing metric; new keys are secondary.
- **Success type `distance_duration`** (`scenarios/windows.py`, `scenario.py`, `runner.py`): the scenario's contact pairs must be within `dist_m`
  for `min_frames` CONSECUTIVE in-window frames; `pairs: any|all` (per agent), `agents: any|all`. Result key `in_window.success.distance_duration`.
  `agents: all` needs every contact pair `symmetric: true`. Not yet run on a real robot clip, only synthetic ones.
- `evalkit new-scenario --from choices.json --out my.yaml`: validates, writes the YAML, prints the check command. Choices fields are the ones
  the builder page shows (`name, interaction, contact_pair, trigger_cm, trigger_min_frames, success{cm,min_frames,pairs,agents}, forbidden_pairs`).
- `evalkit check-scenarios --clips 377,1137 --scenario my.yaml`: try any scenario on the HUMAN clips (needs `data/common`).
- ONE definition: `evalkit/scenarios/builder_spec.json` (YAML template, sentence templates, options, limits), read by Python (`builder.py`) and
  the page (`evalkit/web/builder_core.js`); `tests/evaluator/test_builder_js.py` requires identical output under node.
- `evalkit export-site ... --runs-root <runs_fixed> --charts charts --composites <dir with .mp4 + .panels.json>` now also writes `builder.html`,
  `overview.html` (+ `overview_data.js`, `builder_spec.js`, `builder_presets.js`). `overview.html#det=377` opens a clip's drill-down.
- `python -m evalkit serve --site site/ [--port 8765]`: 127.0.0.1 only; `/api/validate` runs the human check for edited builder values.
- `make_composites2.py` (run in evalkit env; `OUT=<dir>`) writes a `.panels.json` next to each composite; page captions are derived from it.
- `docs/live_view_contract.md`: what the web view would send to the 3D viewer. Not connected.
- PD results are root-pinned: fall rate, mutual fall rate and global tracking error are not applicable (never 0). PD per-frame series are not exported.
- Not committed (live outside the repo): a PD table script (reads runs_fixed pd_*/physics_stats.json) and the demo page sources, kept on the lab machine.

## Report (step 6)
```
evalkit report --clip 1137 --methods gmr,omni,omni_partner,omni_sticking-off \
  --runs-root <runs_fixed folder> \
  --mjcf-gmr <GMR g1_mocap_29dof.xml> \
  --mjcf-omni <holosoma g1_29dof.xml> \
  --scenario hug --ratio-from gmr --out results/1137
```
(or `--clips a.npz b.npz ...` for converted clips). It converts each variant with its own MJCF, runs every variant under
every keypoint profile, prints labelled tables and observation lines, and writes `report.txt`, `report.json`,
`report.csv` (long format: one row per clip, variant, profile, scope and metric, with a unit column) and four figures
for the primary profile: `contact_timeline_<clip>.png` (TP/FP/FN/TN per frame, one row per variant, human window
shaded, `n_contact_frames` beside each row), `distance_vs_time_<clip>.png` (human and every variant, tau lines, window
shaded), `awd_heatmap_<clip>.png` (|D_robot - D_human| over the cross-agent keypoint pairs, one panel per variant) and
`grouped_bars.png` (rows = metrics, each with its own unit; columns = clips; bars = variants). `--theme dark`,
`--profiles`, `--height-ratio`, `--no-plots` are available.
- **F1 baselines (every F1 cell):** `value (n=contact/frames) [AT a / AA b / d x]`. AT = F1 of a robot that always touches on the same
  frames (`2 n_contact / (n_frames + n_contact)`), AA = F1 of one that never touches (0; NaN cells show no baseline), d = F1 minus the
  better of the two. Computed from the cell's own counts when printing; JSON/CSV F1 values are unchanged. The tiny-tau
  "F1 whole @ trigger tau" (e.g. tau 0.01 m) is a labelled diagnostic and is never a headline.
- **Hug hand-to-hand candidate trigger:** the human min over the four wrist pairs (wrist link origins), tau sweep 0.03-0.20 m x k 3/5/10
  (table H5: window start/end, closest time in window and in clip), plus candidate rows at tau 0.05 / 0.10 / 0.20 in H3 (window,
  in-window F1 on the hand-to-hand series, gap). The wrist-to-box rows and the scenario trigger are unchanged: no headline change.
  `hand_to_hand.whole_clip_and_closest.robot_closest_whole_clip` gives the robot's closest hand-to-hand gap over the clip.
- **Inter-robot penetration, two labelled exclusion sets** (`whole_clip.inter_robot_penetration_exclusion_sets`; table D, Q): set 1 =
  the scenario's contact pairs on the profile's wrist links x torso (anatomical: wrist_yaw x torso; this is the unchanged
  `inter_robot_penetration` headline); set 2 = set 1 + rubber_hand x torso. hand x head and hand x hand are in neither set and are
  counted in both (`always_counted`, with a flag proving it). The radii are still ESTIMATES.
- **Hand gap definitions (`hand_gap_definitions`, table HG, summary columns "HAND GAP"):** two labelled definitions side by side, per
  scenario: **wrist-link origin** (`*_wrist_yaw_link`; the config's wrist link if that link is absent) and **hand-body origin**
  (`*_rubber_hand`); hug = min over the four wrist pairs, handshake = right <-> right; other scenarios have none. The PDF wrist
  definition (wrist link, min over the PDF's LL and RR pairs) is kept as a SECONDARY row. **Neither is a palm point:** the rubber_hand
  origin is only 0.0415 m further along the wrist link x axis (VERIFIED in both MJCFs) and the palm centre is probably further out (not
  measured). The human side is always the human WRIST joint (there is no human hand body), so the hand-body error mixes two
  definitions; the gap with the hand body is not always smaller (1137 gmr: 0.210 m vs 0.157 m in window). No palm offset is applied.
  Not run (reason printed) when the clip has no `*_rubber_hand` link.
- **`evalkit export-long --report results/<clip>/report.json --out metrics_long.csv [--metrics quick]`:** columns `clip, variant, stage,
  metric, value, unit, better, degenerate, source` (unchanged, so plot_metrics.py still reads it); primary keypoint profile; default
  `--metrics quick`. Each hand-gap definition has its own metric key per scenario (`hand_gap_wrist_min4_hug`,
  `hand_gap_wrist_rr_handshake`, `hand_gap_handbody_min4_hug`, `hand_gap_handbody_rr_handshake`; cm, in-window robot mean), the others are
  `sole_penetration_max_depth` (cm, worse robot), `skating_duration_pdf`, `inter_robot_penetration_max_depth` (cm, set 1), `awd_cross`
  (m), `contact_f1_0.35` (`degenerate=1` where flagged), `wrist_in_torso_share`, and more (see the registry). `stage` = `pd_pinned_root`
  for PD runs else `kinematic`. Values are copied from report.json (only m -> cm for gaps). A selected metric that cannot run gets no row
  and one `not run: <key>: <reason>` line is printed. Chart footers and the report footer print each selected metric's definition text
  (registry field `definition`), e.g. for hand-gap keys the link, the pairs and "neither is a palm point". The old key `hand_to_hand_gap`
  no longer exists.
- **One summary table** (printed first, `SUMMARY`): per variant, the source, hand gap (in window), foot-floor penetration (max
  depth, true sole, worse robot), wrist-in-torso (in window), contact F1 at tau 0.2 / 0.35 / 0.5 for the whole clip AND inside the
  human window (each cell `value (n_contact_frames/n_frames)`), and the PDF wrist-to-wrist F1 at 0.2 m. `*_partner` variants are
  marked with a dagger: "partner variant, unverified" (REPORTED only: in `omni_partner`, p2 is retargeted with
  `holosoma_partner_retarget.py`; what that changes is not verified; nothing is known about `gmr_partner`). The CSV has
  `variant_note` and `source_file` columns.
- **Reproduction check** (`--expect-f1 METHOD@TAU=VALUE`, default `gmr@0.2=0.586`, the value REPORTED in the PDF; pass `''` to
  skip): prints the PDF-definition F1 (wrist-to-wrist, both hand pairs, whole clip, micro-averaged), the left-left and right-right
  pairs, the scenario-pair F1 and every keypoint profile, says REPRODUCES (to 3 decimals) / does NOT reproduce / NOT EVALUABLE
  (no human contact frames), and lists candidate reasons if not (GUESS, untested): a different clip or scenario, one hand pair
  or native 59.94 fps frames instead of the stride-resampled clip, a different wrist link, a different human source. Whether it
  reproduces depends on your data; nothing here has been run on 1137.
- **Slide numbers** (REPORTED by you): the slide values were typed by hand and do not match `runs_fixed` (Omni slide
  3.2 / 7.92 / 0.94 / 0.67 vs omni `metrics.json` 3.11 / 5.59 / 1.00 / 0.00). This repo reproduces none of them by design:
  it only prints what it computes. The meaning of each slide number is not known here.
- **Bars from the run JSON only.** `grouped_bars.png` is drawn from `report.json` (or the identical in-memory records), never
  from arrays or typed values; a test edits the JSON and checks the bar follows the file. Under each bar: the variant name and its
  source (the last three path parts of the run directory or file).
- **Nothing is typed in.** Every number in the tables, CSV and plots is computed from the converted clips; F1 is
  recomputed from the per-frame distances for every variant (tests compare it with an independent recomputation).
  `plot_two_person_1137.py` is not used. (VERIFIED by reading it: it hard-codes every bar, including F1, and its header
  says "from rt metrics output", which is false for the Omni bars.)
- **One fixed height ratio per comparison.** It is estimated once, on the reference variant (`--ratio-from`, default
  the first), with the default profile, and passed to every variant and profile of that clip, so AWD scaling and the
  robot torso-box depth do not differ between methods. Every output records the value and its source. (The per-clip
  estimate is kept in `meta.height_ratio_estimated_from_this_clip` for reference.)
- **Every row is labelled** with the keypoint profile, the scope (`whole_clip` / `in_window`), the variant and the
  height ratio. F1 cells show `value (n_contact_frames/n_frames)`. PD runs with a pinned root are labelled
  `[pd_pinned_root]` everywhere.
- **Foot metrics.** Headline = true per-frame sole z: max, median and mean depth over all frames (cm), and the share of
  frames deeper than 1 cm. Secondary, labelled: the duration at tolerance 0 (flagged `noise_level` when the max depth
  is under 0.2 cm, a GUESS threshold; REPORTED: Omni's max depth is 0.1 cm) and the PDF-literal link-origin variant,
  which is BLIND for a method whose soles sit at the floor (REPORTED: Omni reads 0 there).
- **Skating.** The PDF definition (duration / T; near ground, then horizontal speed above theta) stays primary, with foot
  height = the true sole z (as set in step 5; the link-origin version is a secondary key). Secondary, labelled
  diagnostics: (a) median and p95 horizontal speed of the near-ground foot-frames; (b) a strict variant that needs
  near-ground at both t and t+1; (c) skating after subtracting ONE constant per-clip floor offset (the median over
  frames of the lower foot's height), so the near-ground test is not confounded by feet that sit below the floor in
  every frame; (d) the peak (frame, foot, neighbours, and whether the high speeds are one frame or sustained).
- **Observation lines** (computed from the data, nothing fixed or removed): pinned joints and whether they sit at a
  limit, joints beyond their limits with the observed range, cross-model limit comparison (marked INFERRED), sustained
  vs one-frame skating peaks (sustained = at or above half the peak for 3+ consecutive frames, a GUESS), soles below the
  floor in all frames, the alignment result and the height-ratio source. REPORTED by you, to be reproduced by the data:
  GMR `left_hip_yaw` at its lower limit -1.57; Omni left hip yaw reaching about 2.5-2.76 rad (inferred from the limit
  arithmetic); GMR robot2 foot speeds sustained over several frames.
- **Joint-limit and large-angle metrics name their MJCF.** Joint-limit observations record `joint_limits_from` (the
  file used for FK, the retargeter's own model) and the share of joint-frames beyond the limits. `large_angle_ratio`
  (physics output only) records `mjcf_limits_used`: its default is the PDF's 0.5 rad threshold,
  not any MJCF's limits. `large_angle.threshold_rad` in a thresholds file changes the
  absolute-angle threshold; the scored value and its origin are recorded in the physics block.
- **Alignment** (right-wrist distance, robot vs human, lags -10..+10, raw and scale-normalised) is recorded in
  `meta.alignment` of every result with `data_shifted: false`. Nothing is shifted.

### PD trajectories: what the PD script must save (spec; the PD adapter is NOT written)
VERIFIED from your reading of `play_g1_mujoco_pd.py` (lines ~340-380) and `play_g1_mujoco_pd2.py`: the sim keeps the
simulated `qpos` in memory (`states[t]`) and writes only `physics_stats.json`; the PD runs **pin the root of both robots
to the reference at every substep** (`qpos[ad:ad+7] = ref`, `qvel` zeroed) and overwrite the saved root with the
reference, while the joints are PD-driven and robot-robot contact is real. So fall rate, mutual fall rate and global
tracking error are 0 by construction: `ClipData.root_pinned` (stored in the npz) makes those metrics raise
`PinnedRootError`, and every PD table row, CSV row and plot is labelled `[pd_pinned_root]`. A PD run needs these saved
per robot and clip, as one npz with the same frame rate as the reference (a free-base policy output, e.g. the Codance output you mention, UNVERIFIED, would be the first
source for which fall metrics are allowed; the adapter waits for that sample's inspection): `states` (T,36) from the simulator (before the
root is overwritten, if possible) and the reference R (T,36) it tracked, `root_pinned` (bool), the kp scale and the gain
set, the MJCF used and its joint limits (path plus the 29 lower/upper values), the simulation and control timesteps
(substeps per frame), and the robot-robot contact forces per frame (T,2,3), floor contacts excluded, preferably per
substep as well with the frame mapping; plus a fall/termination flag with the first terminal frame. The existing
`physics_stats.json` fields to keep: `frames_with_robot_contact`, `max_contact_force_n`, `max_depth_cm`,
`track_rms_rad_*`, `track_max_rad`, and `per_frame{n_contacts, force_n, depth_cm, track_rms, track_max}`. **Frame 0
carries a 3606 N force that is a likely pin-snap artifact (GUESS: the root is snapped to the reference at the first
substep); it is flagged and not removed.** Your Omni slide numbers (3.20 / 7.92 / 0.94 / 0.67) are not reproduced by
`metrics.json`, and the PD max depth is 3.42 cm vs 5.59 cm kinematic (REPORTED), so the PD bars cannot equal the
kinematic ones. Write no PD adapter until such a file exists.

## Command line
```
evalkit synth --out data/synthetic.npz
evalkit run --clip data/synthetic.npz --scenario handshake --out results/
```
`python -m evalkit ...` is equivalent. Options: `--robot-config`, `--floor-height`, `--theta`, `--tolerance-cm`.
The robot config is found by the clip's `robot` name in `configs/robots/`. Output: a table (rows labelled by
scope) and `results/<clip>_<method>_<scenario>.json`, which records source, robot, method, fps, floor height,
theta, the scenario trigger settings, F1 taus, tolerances, sole offset, height ratio and hand offsets.
No plots or CSV yet (step 6).

## Deviations from the PDF
Implemented (step 2):
- **Skating threshold theta.** The PDF leaves it unspecified. Default 0.2 m/s, configurable, plus a
  `theta_sweep` (0.05, 0.1, 0.2, 0.5 m/s) and a check of whether the method ranking holds across theta.
  Every output records `skating_theta_m_s`.
- **Skating normalisation differs from OmniRetarget.** REPORTED (from the arXiv 2509.26633v2 HTML,
  read through a page summariser, not the PDF): OmniRetarget normalises skating duration by the desired
  foot-sticking length, defines a stance foot as source horizontal velocity < 1 cm/s, and states no
  pass/fail speed threshold. The PDF normalises by T over near-ground frames. We follow the PDF, so our
  skating durations are not directly comparable to OmniRetarget Table II.
- **Stance-frame denominator (extra output).** `skating_duration_per_stance_frac` sits next to the PDF's
  duration / T, which stays primary. Its default stance is near-ground frames, not a velocity-based stance
  set; the README makes no claim of comparability with OmniRetarget Table II.
- **Foot height: the per-frame TRUE sole z is primary** (details under Report); the PDF's link-origin height is the second variant.**
  The adapter computes the sole z from the MJCF: the lowest collision-sphere bottom (centre z - radius) of each foot,
  with the real foot orientation. Penetration is reported as `*_sole` (primary) and `*_pdf_literal`; skating's
  near-ground test uses the sole z (primary) with a `pdf_literal` sub-result on the link origin. A fixed
  origin-to-sole offset is no longer used: you measured an origin-minus-sole median of 0.049-0.057 m and up to 0.13 m
  when the foot tilts, versus 0.035 m for a flat foot. A number set in `foot_sole_offset_m` only adds a labelled
  secondary `*_fixed_offset` key. Horizontal foot speed still uses the foot link origin x, y.
- **Inter-robot contact tolerance.** Overlap on the scenario's contact pairs is allowed up to
  `contact_tolerance_cm` (default 2.0, GUESS) and the unexcluded value is always returned alongside.
- **Handshake success std criterion.** The PDF says hand distance < 0.3 m and std < 0.15 m. Taken
  literally (std of distance over a run that is already < 0.3 m) the std test can never fail, because
  values in [0, 0.3) have population std < 0.15. It is implemented as written
  (`std_of: distance`), flagged in the output (`std_criterion_can_fail: false`), and
  `std_of: position` (spread of the hand midpoint) is available as a version that can fail.
  Check what Beyond Mimicry actually measures.
- **Several feet:** a frame skates or penetrates if ANY foot does. Max skating speed is over all feet.
- **Penetration is split** into foot-floor and inter-robot (the PDF defines only foot-floor); they are
  reported separately. Inter-robot uses one sphere per link origin (approximation, see Assumptions).
- **Contact preservation is NaN** (with `n_contact_frames = 0`) when the human never touches, instead of
  dividing by zero. It equals recall at tau = 0.35 (same TP and FN counts).
- **Jerk** is reported next to the human mocap jerk baseline, and needs T >= 4 (raises otherwise).
  Std is the population std.
- **Floor:** scored on raw adapter output; floor height and sole offset are recorded in every result.
  The floor must never be snapped before scoring.

- **Hug distance** is wrist to the partner's torso **box surface** (0 inside), not to a torso centre.
  The 0.45 m success threshold is applied to that distance.

Implemented (step 4):
- **AWD, two variants, both returned and labelled.** `awd_cross_m` (primary): cross-agent 7x7 block, human
  distances scaled by the robot/human height ratio. `awd_full_m` (PDF-literal): full 14x14 matrix mean,
  within-agent blocks and zero diagonal included, human unscaled. The matrices for the heatmap are
  returned on request.
- **F1 is whole-clip, micro-averaged (primary, as in the PDF)**, at tau in {0.2, 0.35, 0.5}, each entry with
  `n_contact_frames` (TP+FN) and `n_frames`. The in-window F1 is reported alongside. The in-window F1 cannot see
  false positives outside the human window, so an always-touching robot scores about 1.0 there: read it next to
  the whole-clip number. The scenario's pair distance defines contact; the PDF's wrist-to-wrist F1
  (left-left and right-right pairs, micro-averaged) is reported as `f1_wrist_pdf` for every scenario.
- **Hug 0.45 m: both definitions reported side by side**: distance to the torso box surface and to the torso
  box centre (success and hand gap). The source definition is unverified.
- **Handshake std: both versions reported**: `distance_std` (PDF-literal default, can never fail) and
  `position_std`. The position version is a labelled variant and is not claimed to be the Beyond Mimicry definition.
- **JPE** is skipped (with a reason in the output) when the adapter gives no rescaled human; the function itself
  raises.
- **JSON:** NaN is written as `null`.

## Assumptions
- Anchor orientation is read from `qpos[3:7]` (wxyz); no separate quaternion fields.
- Large angle ratio drops the 7 floating-base values of qpos.
- Per-clip fall rate is 0 or 1; it is a flag, not a rate. The CLI aggregates across clips/runs.
- **GUESS:** skating theta = 0.2 m/s. 0.05 m/s is likely too low because finite-difference noise at
  ~60 fps would flag planted frames. Check the sweep before trusting one value.
- **GUESS:** floor is at z = 0 (Z-up).
- VERIFIED (both MJCFs, mujoco): the foot contact spheres (4 in GMR's, 5 in holosoma's, which adds a toe sphere at
  x = 0.14 m) are 0.005 m radius at z = -0.03 m in the `*_ankle_roll_link` frame, and the foot MESH bottom is at
  -0.0354 m there, so the sphere-based sole matches the mesh to 0.4 mm for a flat foot (the mesh extends 1.6-2.2 cm
  past the heel and toe spheres, so a strongly pitched foot reads a few mm high). The true sole z is used as the
  primary foot height; zero-pose sole z is 0.0011 m with the pelvis at 0.793 m in both models. Whether the p1
  floor values in your `metrics.json` are origin- or sole-based is NOT known: `crosscheck` prints both next to them.
- **GUESS:** scenario trigger values (tau, k, margin; see each YAML). handshake: tau 0.35 m, k 5 frames,
  margin 0.05 m. hug: tau 0.30 m to the box surface, k 5, margin 0.05 m. The PDF/prompt give none.
- **GUESS:** hold = contact window minus the first and last 20% (`hold_trim_frac`, floored to frames).
  Phases per window: approach = previous window's end (or frame 0) to its start; contact = trimmed start;
  hold; release = trimmed end. Frames after the last window are label `none`.
- **GUESS:** torso box depth 0.20 m (front-back, human; scaled by the robot/human height ratio for
  robots), margin 0. Box width = shoulder distance, height = pelvis to the shoulder midpoint ("neck"
  is the shoulder midpoint on both human and robot so they match).
- **GUESS:** hug success `wrists: any`, `agents: any`; the other option is `both` for each.
- **GUESS:** human keypoint indices assume the SMPL-X body-joint order (pelvis 0, ankles 7/8, head 15,
  shoulders 16/17, elbows 18/19, wrists 20/21). Confirm for InterHuman in step 5.
- G1 keypoint links in `g1.yaml`: wrist / shoulder / elbow / pelvis match GMR's targets (VERIFIED from its config); head and ankle are a GUESS. See Adapters for the OmniRetarget profile.
- **GUESS:** reach sanity: pass if no robot frame has wrist-wrist or wrist-torso below 0.2 m.
- **GUESS:** inter-robot contact tolerance 2.0 cm.
- **GUESS:** height ratio = robot height / human height, each the median over frames of head z minus the
  lowest ankle z (robot `head_link` origin vs the SMPL-X head joint, ankle origins), averaged over both agents.
  Used for the AWD human scaling and the robot torso-box depth.
- **GUESS:** window sensitivity grid: tau in {0.2, 0.35, 0.5} m, k in {3, 5, 10} frames, plus the scenario's own
  cell as the reference; `k_end` follows `k` in the other cells. Configurable in `run_clip`.
- **Hand gap** = the robot contact distance (the scenario's min over pairs) inside the human window and in the
  hold phase, with the mean absolute difference from the UNSCALED human distance. It is a distance between
  wrist links, not palms.
- **Wrist-in-torso share** = fraction of in-window frames in which a wrist of either agent is inside the other
  agent's torso box (on or inside the surface). Box: origin at the pelvis, long axis pelvis -> shoulder
  midpoint, width = shoulder distance, depth = `torso_box.depth_m` (0.20 m, GUESS) times the height ratio for
  robots, every half-extent inflated by `margin_m` (default 0). Per-agent shares are also returned, and the
  human value is reported as a baseline. In-window only.
- **Palm vs wrist.** VERIFIED (MJCF): the `*_rubber_hand` body sits at (0.0415, 0.003, 0) in the `*_wrist_yaw_link`
  frame, so hand-to-hand distances measured at the wrist link are larger than palm-to-palm by roughly one hand
  length (the palm centre is probably further out than 4 cm; not measured). Default `hand_offset_m` is 0 (link
  origin). A non-zero offset needs the link orientation, which the common npz does not carry, so use an
  adapter that adds the palm as a link. AWD and the PDF wrist F1 never use the offset. Checked in step 5: the links
  match GMR's targets but not OmniRetarget's (see Adapters).
- **Human joint-order check** (`check_human_keypoints`) tests median-frame z order, shoulder width, limb lengths
  and "wrist farther from the shoulder than the elbow". The pelvis-distance version (wrist farther than
  elbow farther than shoulder) is not used because it fails for arms hanging down (the elbow is nearer the pelvis
  than the shoulder is). It cannot detect a left/right swap. Real InterHuman verification is step 5.
- `dance.yaml` is an untuned stub (`tuned: false`); every analysis of it carries a warning.
- Inter-robot penetration radii (`configs/robots/g1.yaml`): VERIFIED only for the shoulder pitch/roll
  links (MJCF cylinders, r = 0.03 m). Every other radius is an **ESTIMATE**. VERIFIED: 28 bodies have
  collision-enabled geoms, but most are meshes, and the only primitive geoms besides the shoulders are
  the 4 foot spheres of 5 mm radius (contact points, not body volumes). No radius was derived from the
  meshes. Treat inter-robot depth as an approximation.
- Inter-robot penetration counts intended contact unless the scenario's contact pairs are passed via
  `contact_link_pairs(...)` as `contact_pairs`; then the tolerance applies to them.

## InteractionBench page (Brian's results): source-checkout workflow
A research workflow run from a clone of this repository, not an installed product. `tools/ib_demo.py` checks the inputs, builds the reports, the
embedded Godot web viewer and the page, and serves it on 127.0.0.1 only. It is written to run the same way on macOS, Linux and Windows: every step
runs with the Python that runs the launcher, every program gets an argument list (no shell), so paths may contain spaces, and relative paths are
resolved from the folder you start it in (`--godot` once, to the absolute program the check ran).

**What has been verified, and what is only intended.**
- *Verified on macOS (one real integration run):* the official Godot 4.4.1 build and its single-threaded web template, one G1 handshake clip (377)
  with GMR and OmniRetarget references and PD and YAHMP outcomes (six replays), built by `tools/ib_demo.py` from work paths containing spaces, then
  played in a browser: the viewers follow the page's timeline, retargeter and controller can be changed, and the physics-only CSV download carries
  the right controller identities.
- *Intended, not yet verified:* Linux and Windows. The commands below for them follow the same code paths but have not been run end to end there.
  The cross-platform workflow `.github/workflows/portable-checks.yml` checks synthetic fixtures on Linux, macOS and Windows; consult the branch's
  GitHub Actions results for its current status. These checks do not build Godot or run a browser, and do not qualify native web exports.
- *Not provided by the repository:* the licensed and private inputs below (motion imports, model folders, outcomes) and Godot 4.4.1 with its export
  templates, which you fetch separately. A source install alone does not build the page.

The scope is the one already reviewed: two actors that share one compatible G1 model, an SMPL-22 human import, completed or terminated
`interactionbench.outcome.sqlite.v3` outcomes, the clips listed in `configs/demo.yaml`. One working scene is not a qualified reusable platform: other
robots, mixed embodiments, scene objects and external effects need their own adapter work.

**Inputs you provide (private, never in git).** None of these ship with the repository:
- `manifest.json`: `{"retargeters": [...], "controllers": [...], "missing": {id: reason}, "runs": [{"clip", "retargeter", "import", "model", "outcomes": [...]}]}`.
  Relative paths are relative to the manifest's folder. Names of the retargeter and controllers are read from the runs' own metadata (`tools/ib_manifest.py`).
  A complete example with fake values is `docs/manifest.example.json`. No tool in this repository writes a manifest: it is written by hand, one entry
  per clip and retargeter, listing the folders that InteractionBench's workflow produced (its motion import, the staged model folder, and one saved
  outcome per controller). `tools/ib_demo.py check` then verifies each entry from the recorded hashes (reference, model bundle, import, outcome
  database) and names the first mismatch, so a wrong entry is reported before anything is built.
- per run: the import folder (`joint-motion.json`, `import-receipt.json`), the model folder exactly as staged (the MJCF and its mesh files: its
  identity is InteractionBench's bundle digest over every file in the folder, so an extra `.DS_Store` or a line-ending conversion changes it), and
  one outcome folder per controller (`run.sqlite3` and the `reference.json` it ran).
- an InteractionBench checkout (read only); `third_party/ib_viewer/viewer.patch` must apply to its `integrations/godot/viewer.gd` exactly.
- Godot **4.4.1-stable** (macOS: `Godot.app`; Windows: the `_console.exe`) and `web_nothreads_release.zip` from the 4.4.1 export templates. Godot's
  template manager installs them under `~/.local/share/godot/export_templates/4.4.1.stable/` (Linux), `~/Library/Application Support/Godot/export_templates/4.4.1.stable/`
  (macOS) or `%APPDATA%\Godot\export_templates\4.4.1.stable\` (Windows); the launcher does not search there, you pass the file. Other versions and the
  thread-enabled template are refused.

macOS (verified as above) / Linux (intended, not yet verified end to end):
```
python3 -m venv .venv && .venv/bin/python -m pip install -e ".[ib-web]"
.venv/bin/python tools/ib_demo.py check --manifest "<runs folder>/manifest.json" --work "<work folder>" --ib-repo "<InteractionBench checkout>" \
    --godot /Applications/Godot.app --web-template "$HOME/Library/Application Support/Godot/export_templates/4.4.1.stable/web_nothreads_release.zip"
.venv/bin/python tools/ib_demo.py build ...same arguments... --serve --port 8766      # then open http://127.0.0.1:8766/index.html
.venv/bin/python tools/ib_demo.py serve --site "<work folder>/build/<stamp>/page"       # a page built earlier: no Godot, MuJoCo or checkout needed
```
Windows (PowerShell; intended, not yet verified end to end):
```
py -3.12 -m venv .venv; .venv\Scripts\python -m pip install -e ".[ib-web]"
.venv\Scripts\python tools\ib_demo.py check --manifest "D:\ib runs\manifest.json" --work "D:\ib runs" --ib-repo "D:\src\InteractionBench" `
    --godot "C:\Godot\Godot_v4.4.1-stable_win64_console.exe" --web-template "$env:APPDATA\Godot\export_templates\4.4.1.stable\web_nothreads_release.zip"
.venv\Scripts\python tools\ib_demo.py build ...same arguments... --serve --port 8766
.venv\Scripts\python tools\ib_demo.py serve --site "D:\ib runs\build\<stamp>\page"
```
**Running the tests.** The full suite needs the `dev` and `ib-web` extras, Node.js (the page's JavaScript is run under `node`), and Playwright with
Chrome (the browser tests). Tests that need something missing skip with a reason; the browser tests and the tests on real runs are skipped unless their
settings are given. Settings (all required for the tests that use them; there are no defaults): `IB_RUNS` (the folder holding `manifest.json`, the run
folders and `reports/<clip>/report.json`), `IB_REPO` and `GODOT` (an InteractionBench checkout and the Godot 4.4.1 program, for the viewer-line tests),
`IB_LINES_PAGE` (the URL of a served page) and `IB_CHROME` (the Chrome program) for the browser tests, `HOLOSOMA_G1_XML` and `GMR_G1_XML` (two G1 MJCFs).
```
python3 -m venv .venv && .venv/bin/python -m pip install -e ".[dev,ib-web]"     # pytest, mujoco, trimesh, scipy
.venv/bin/python -m pip install playwright                                         # browser tests only (Chrome itself is installed separately)
# Node.js 20 or newer: https://nodejs.org (or your package manager); check with `node --version`
.venv/bin/python -m pytest -q -rs                                                  # -rs prints why each test was skipped
IB_LINES_PAGE=http://127.0.0.1:<port>/index.html IB_CHROME=<Chrome program> IB_RUNS=<runs folder> .venv/bin/python -m pytest -q tests/evaluator/test_rules_to_viewer_browser.py
```

To only serve built pages, `pip install -e .` is enough. `check` lists every problem and writes nothing (no work folder, no output); `build` runs the same
checks before writing anything. Outputs: `<work>/common`, `<work>/reports/<clip>`, `<work>/build/<stamp>/{viewer3d,page,*.log}` (or `--out`).
`tools/build_ib_demo.sh` is kept as a legacy macOS/Linux wrapper (inputs as environment variables, no defaults under a home folder), and
`tools/build_ib_viewer3d.py --templates-home` still accepts the old XDG template layout.

**What the evaluator refuses or reports as unavailable** (`evalkit/adapters/ib.py`, `ib_outcome.py`, `evalkit/ib_physics.py`):
- *Lineage.* The reference, model, human import and each outcome must carry matching recorded identities: every actor's `model_sha256` and the
  provenance `targets` equal the model's bundle digest (not the XML file hash); the reference's `provenance.source.sha256` equals the import's
  `joint-motion.json`, which the import receipt lists among its outputs; each outcome's manifest records this `reference_sha256`, the same model bundle
  for both actors and (when recorded) this `source_sha256`. A missing identity is refused as unverified, a different one as a mismatch. Clips converted
  before this check carry no bundle digest: convert them again.
- *Coverage.* A kept frame is observed when the outcome's nearest sampled state lies within half its sampling interval of the frame (nearest-neighbour
  quantisation); sampling gaps and sampling coarser than the frame rate are refused. The same half-interval tolerance applies at the end of a run: a
  frame up to half an interval AFTER the last sampled state is observed and uses that state (for example a frame at 0.1001 s against a last state at
  0.1000 s with 5 ms sampling); frames further past it are not observed. An outcome that ends before its reference (`terminated` or shorter) is
  measured by `evalkit report` on the frames it observed, with the not-observed frames counted and marked; its last pose is never repeated beyond
  that tolerance. The page and the viewer show whole clips, so they REFUSE such an outcome with its coverage in the message (remove it from the
  manifest or list it under `missing`); this is the smallest honest behaviour for the current full-clip UI. A replay's `execution_status` is the outcome's own.
- *Outcome schema.* Only `interactionbench.outcome.sqlite.v3` databases are read; another schema is refused by the lineage check (`check`, and
  `build` before anything is written).
- *Human provenance.* Read from each run's `import-receipt.json`, never assumed. A receipt that marks the SMPL-X step as a stand-in (the word
  "stand-in" in the add-on's name or module, or in its `blender` record) is labelled a stand-in, provisional; one that names the add-on (`addon.module`
  or `addon.name`) is labelled with that name as recorded, which is not a check that the licensed add-on was used, so nothing is called final; one
  that names no add-on is labelled unknown (`smplx_stand_in: null` in the provenance). On the page each viewer, its caption and each physics card
  carry their own run's label; the banner states one source when every run agrees and otherwise lists which run is which.
- *Contacts.* Counted per tick from the contact rows, separately from the net forces: cancelling forces at two body pairs are still contact, a robot
  touching itself is never robot-robot contact. Net forces are reported under their own `*_net_force_*` names. With `contact_observation:
  interval_endpoint` the counts are declared lower bounds.
- *Effort.* Reported only when the simulation declares `effort_receipts: per_tick` (missing receipts are then refused as inconsistent); with
  `none` or no declaration it is "not available" with the reason, never 0 N m or 0 %.

## Physics metrics (partial, step 7 completes them)
`evalkit/metrics/physics.py`: `global_tracking_error`, `fall_check`, `mutual_fall_check` (PDF 3.3, 3.4, 5.2) take a
reference and a physics-output clip; they raise `SourceError` for the wrong source and `PinnedRootError` when
`sim.root_pinned` is true. `large_angle_ratio` (PDF 3.5) refuses reference data and names the limits it uses. Per clip a
fall is 0 or 1: a flag, not a rate. MPJPE, local tracking error and the PD adapter are not written.

## Not implemented (from the framework)
Object displacement error, contact force profile, terrain adaptation, high-five and wave
success criteria.

## Data and licensing
`.gitignore` also covers root-level `*.txt`, `cross.txt`, `vgmr.txt`, `vomni.txt`, `*verify*.txt`, `report*.txt`, `report.csv` and
`report.json` (result dumps), besides `data/`, `results/`, `*.npz`, `*.pkl` and SMPL-X files.
InterHuman data, SMPL-X files and derived npz/pkl are never committed (`.gitignore`).
Copy `configs/paths.example.yaml` to `configs/paths.yaml` and edit.
