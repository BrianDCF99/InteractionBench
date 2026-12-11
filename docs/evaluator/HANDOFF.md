> Upstream handoff retained from `papaya830/evaluation-metrics` `v1.handoff`
> (`cb234b908e4677ad204c33e7db40420b3a6b2fc8`). Its checkout paths and packaging discussion
> describe that separate repository. For the integrated InteractionBench commands, use
> [the evaluation guide](../evaluation.md) and [current branch status](BRANCH_STATUS.md).

# Handoff: interaction-eval and the InteractionBench results page

Branch `v1.handoff`. Everything described here is provisional; see "Known limits". Nothing in this file or in the branch contains motion data, reports, build output or machine-specific paths. Labels used: VERIFIED (run and observed), REPORTED (stated by a file or a person), GUESS.

## What the tool does

`evalkit` computes metrics for two-person humanoid interaction retargeting from converted clips, and writes tables, JSON/CSV reports and a local web page.

- **Kinematic metrics** (hand gap, success, average workspace distance, sole penetration, foot skating, window and phase logic) from a retargeter's reference trajectory, using scenario files (`evalkit/scenarios/*.yaml`) that are computed on the human clip and applied to the robot.
- **Physics metrics** from InteractionBench outcomes (`run.sqlite3` plus the `reference.json` it ran): fall time, tracking error, interaction metrics with "after a fall" marks, contact counts, effort when declared. Several outcomes (PD, YAHMP) per clip are matched to a reference by hash.
- **Threshold ownership.** Every threshold carries a basis (guess, reported, observed, calibrated) and an origin (shipped default with file and hash, or a user value and where it came from), recorded in `report.json`. The reader's own pass/fail targets are shown beside the tool's default verdict, and the default never colours, orders or counts runs.
- **Web page** (`tools/ib_demo.py`): tabs Library, Rules, Viewer, Results. The Viewer embeds Brian's Godot viewer (patched, `third_party/ib_viewer/viewer.patch`) per run, with a neutral 3D hand-gap line, a shared timeline and charts. The Results tab exports CSV and JSON.
- **Command line:** `python -m evalkit --help` lists the commands (`convert-ib`, `report`, `summary`, `serve`, and others); `README.md` documents them.

## Build and open the page from a fresh clone

Source-checkout workflow, as in the README section "InteractionBench page (Brian's results)". Inputs that are not in the repository: a `manifest.json` with the runs (schema in the README), an InteractionBench checkout (read only), Godot 4.4.1-stable and its `web_nothreads_release.zip` template.

```
git clone --branch v1.handoff <repository> interaction-eval && cd interaction-eval
python3 -m venv .venv && .venv/bin/python -m pip install -e ".[dev,ib-web]"
.venv/bin/python tools/ib_demo.py check --manifest <manifest.json> --work <work folder> --ib-repo <InteractionBench checkout> \
    --godot <Godot 4.4.1 program> --web-template <web_nothreads_release.zip>
.venv/bin/python tools/ib_demo.py build <same arguments> --serve --port <free port>
# open http://127.0.0.1:<port>/index.html  (the Rules page ends with "Next: open in Viewer")
.venv/bin/python tools/ib_demo.py serve --site <work folder>/build/<stamp>/page      # a page built earlier needs only the base install
```
`check` writes nothing; `build` runs the same checks first. Serving binds 127.0.0.1 only.

**Tested in a fresh clone and a new venv (VERIFIED, Linux, Python 3.13):** `pip install -e ".[dev,ib-web]"`, `check` (all checks passed), `build --serve` (page served, `index.html` returned 200). The full test suite also ran from the clone's source tree.

**What needed knowledge that was not in the repository, and what was done about it.**
1. The private inputs themselves. The README gave the `manifest.json` schema but no example; `docs/manifest.example.json` (fake values) and a note on how a real one is produced are now in the repository. Producing the import and outcome folders still needs Brian's InteractionBench workflow, which is documented there, not here.
2. `[dev]` and `[ib-web]` together are needed for the full test suite; Node.js (JS tests) and Playwright with Chrome (browser tests) are needed too. The README now states this with the install commands ("Running the tests").
3. Godot's export template location is documented per platform; the launcher does not search for it.

## Branch history

Stack, oldest first (each branch contains the one before it):

| branch | tip | adds |
|---|---|---|
| `origin/v1.brian` | `b202df9` | kinematic adapter, physics section, Brian's results page, manifest-driven build |
| `v1.brian` (local) | `e7c8c2c` | the portable workflow and evidence validation (`198e473`, `e7c8c2c`, "PR 2") on top of `b202df9` |
| `v1.validation` | `481872c` | independent recomputation tests, frame counts and window golden numbers, wrist-versus-palm tests, hand-gap measurement point and success margin |
| `v1.thresholds` | `91e10ac` | threshold basis and origin, the reader's pass/fail line, selectable fall rule and thresholds file |
| `v1.viewer-lines` | `8737963` | the distance line in the embedded Godot viewer |
| `v1.viewer-lines-fix` = `v1.handoff` | `8b0c878` | Play can no longer step the frame below 0 (it stopped the animation loop); browser tests from the Rules button to the Viewer |

Verified: `git merge-base --is-ancestor` holds for `v1.brian`, `v1.validation`, `v1.thresholds` and `v1.viewer-lines` against this branch. The local `v1.brian` is ahead of `origin/v1.brian` by the two portable-workflow commits. Commit messages carry no attribution lines (checked on every commit since `origin/v1.brian`). The changes since `origin/v1.brian` touch 73 files and add no data files, build output, replays, `report.json`, `.npz`, `.pkl` or `.sqlite3`.

## What is tested

- **Suite:** 679 tests collected. With the `dev` and `ib-web` extras, Node and Playwright, and every setting given (`IB_RUNS`, `IB_REPO`, `GODOT`, `IB_LINES_PAGE`, `IB_CHROME` and a served page): 678 passed, 1 skipped (VERIFIED); the skipped test needs `HOLOSOMA_G1_XML` and `GMR_G1_XML`. With no settings, in the `ib-web` environment: 643 passed, 19 skipped; in a base environment with `dev` only (no `ib-web`, no Playwright): 640 passed, 20 skipped. Every skip prints its reason (`pytest -rs`).
- **Browser tests** (`tests/test_rules_to_viewer_browser.py`, `tests/test_viewer_lines_browser.py`), run against a built page: the Rules button opens the Viewer; frame counters in the captions, slider and status agree and are never negative; the distance line is on at the first, window-start and worst frame; Play moves robots, chart cursor and line; the line's endpoints equal the wrist poses recomputed with numpy from the same reference and outcome files. They passed against a page built from this branch's code.
- **Independent recomputation** (`tests/independent_ib.py`, `tests/test_independent_ib.py`): hand gap, fall time by rule A and MPJPE are recomputed from `run.sqlite3` and `reference.json` without evalkit's code. Small made-up fixtures run everywhere. The eight real runs are checked when the local run folder exists (`IB_RUNS`). They ran in the full run above, and the recomputed fall times reproduce the saved reports (VERIFIED).
- **Other:** rule A against the PDF's rule C, kinematic invariance (shift, yaw, units, fps, stride), frame-count and window golden numbers, wrist-versus-palm direction of effect, threshold ownership, fall-rule page behaviour, portable build and patch application with stand-in Godot, and the Results export under Node.
- **Not tested:** Windows and macOS runs of this branch (the CI file covers synthetic fixtures only; README states what was verified on macOS); real WebGL hardware (browser tests use software rendering); building the Godot viewer in CI.
- **Environment note:** three tests in `tests/test_portable_build.py` need `trimesh` and `scipy` (the `ib-web` extra) and skip with a reason when either is missing.

## Known limits

**Provisional results.**
- **Stand-in human.** The human reference is an SMPL-X extraction made with the Python `smplx` package instead of the Blender add-on, which was not installed. Every run's import receipt marks it, and the page labels each viewer, caption and physics card "stand-in, provisional". Hand gaps, success and any human-relative value change when the Blender import is redone. The first step is to redo the import with the add-on and compare.
- **Metric definitions not checked against the papers.** Definitions follow `docs/metrics.pdf`; departures are listed in the README. The handshake success rule (hands under 30 cm for 10 consecutive window frames) is reported from the PDF. The hug rule's source definition is unverified (two variants are reported). Leniency values (0, 5, 10 cm) are mostly guesses, and each threshold is marked guess, reported, observed or calibrated on the page and in `report.json`. No metric has been compared against a published number.
- **Fall rules.** Rule A is the one InteractionBench's documentation uses: pelvis below 0.45 m for at least 0.2 s, time taken at the start of that stretch (frame = ceil(time x fps)). The PDF's rule C (anchor or end-effector height error above 0.25 m, or root rotation error above 0.8 rad) is also computed, and a fall rule can be chosen on the Rules page. Rule A flags a robot that is commanded to crouch below 0.45 m (a test fixture shows this). 0.45 m and 0.2 s are not calibrated here.

**Measurement limits.**
- In all eight runs at least one robot falls (first falls 0.255 to 1.305 s by rule A). Physics hand gaps are therefore mostly measured at or after a fall, and are marked "after a fall". Success on a physics output is "not available", because the detectors estimate robot height from head and feet, which is undefined for a fallen robot.
- No robot-robot contact occurs in any run, so contact-force symmetry has nothing to measure. The staged G1 has no rubber-hand bodies, so the hand gap is measured at the wrist origin (the palm point derived from the model's palm site is available as an alternative). The point used is recorded in each report.
- Run lengths differ by clip and retargeter (see `docs/frame_counts.md`); the shared timeline covers the longest run and each viewer says its own window.
- The page shows whole clips only: an outcome that ends before its reference is refused with its coverage. Replays are baked into the viewer build, so a new clip needs a rebuild; there is no human pane.
- The scope is two actors sharing one compatible G1 model and the clips in `configs/demo.yaml`; other robots, mixed embodiments and objects need adapter work.

## Questions for Brian

1. **Fall times.** Brian's `docs/scope.md` lists the first low-pelvis time per robot for four runs (941 ticks at 5 ms). The document does not name the clip; the comparison assumes clip 377 (UNVERIFIED). Times in seconds, rule A on both sides, differences are this tool minus `docs/scope.md`:

   | retargeter | controller | robot 1: this tool / scope.md / diff | robot 2: this tool / scope.md / diff |
   |---|---|---|---|
   | GMR | PD | 0.610 / 0.625 / -0.015 | 0.875 / 0.535 / +0.340 |
   | GMR | YAHMP | 0.505 / 0.585 / -0.080 | no fall / no fall / n/a |
   | OmniRetarget | PD | 0.490 / 0.485 / +0.005 | 0.690 / 0.615 / +0.075 |
   | OmniRetarget | YAHMP | 0.945 / 1.110 / -0.165 | 1.405 / 2.410 / -1.005 |

   The tool's own rule-A recompute, written independently of evalkit and run on the same eight runs, reproduces the times this tool reports (VERIFIED), so the differences are not an arithmetic difference in rule A. Possible causes are not established: different runs or run versions (YAHMP in particular), a different time convention (this tool reports the start of the low stretch), a different mapping of `person1`/`person2` to robot 1/2, or a different clip. Which of these applies is a question for Brian; he can also say whether the numbers in `docs/scope.md` were produced from the same saved outcomes. His document also gives torso-on-floor times for one run; this tool reports the same criterion per robot in `report.json`.
2. **Is 0.45 m for 0.2 s a rule Brian stands behind?** `docs/scope.md` calls the criteria "diagnostic criteria chosen for this investigation", not a validated benchmark. The tool uses them as the default fall rule and labels them so; if a calibrated rule exists, it can replace the default in `configs/thresholds.yaml`.
3. **Publish failure on NFS.** `import-motion` stops at its last step with `Cannot publish ... [Errno 22] Invalid argument` on a network file system, because `publish_directory` uses `renameat2` with `RENAME_NOREPLACE`, which NFS does not support. The workaround so far was importing on local disk. Would a fallback (a link then unlink, or a lock directory) be acceptable?
4. **Viewer patch upstream.** `third_party/ib_viewer/viewer.patch` adds a web build, a frame-seek bridge (`window.ibViewer.seek`), the measure line (`setMeasure`, `measureInfo`) and replay selection. It must apply exactly to `integrations/godot/viewer.gd`. Should it be taken upstream, and in what form?
5. Smaller: a human reference built from joint positions; whether falls are expected in these runs.

## Handoff tasks

### Package the evaluator as an installable extra

Facts only; no code was changed for this list.

**What the wheel is missing (VERIFIED: a wheel was built from this branch and listed).** It contains `evalkit/` with `evalkit/scenarios/*.yaml`, `evalkit/scenarios/builder_spec.json` and `evalkit/web/*.html|*.js`. It does not contain `configs/`, `web/metrics_prototype/`, `web/presets/`, `web/demo_page.js`, `tools/` or `third_party/`. `pyproject.toml` declares package data only for `evalkit.scenarios` and `evalkit.web`, and packages are found with `include = ["evalkit*"]`. There is no `MANIFEST.in`.

**Modules that locate `configs/` relative to the source tree** (path built from `__file__`):
- `evalkit/registry.py` (`CONFIG_DIR`)
- `evalkit/summary.py` (`configs/metric_groups.yaml`)
- `evalkit/library.py` (`ROOT`; user types in `configs/user/`)
- `evalkit/viewer_options.py` (`configs/viewer_options.yaml`)
- `evalkit/data_sources.py` (`configs/data_sources.yaml`)
- `evalkit/thresholds.py` (`configs/thresholds.yaml`; the origin label stored in reports is the path relative to the source root and the file's sha256)
- `evalkit/robot_config.py` (looks in the working directory's `configs/robots`, then the source tree's)
- `evalkit/scenarios/scenario.py` (`DEFAULT_CLIPS_CONFIG`, `configs/clips.yaml`, two levels above the module)

Defaults relative to the working directory instead: `evalkit/cli.py` (`configs/paths.yaml`, `configs/clips.yaml`, `configs/videos.yaml`, `data/common`), `evalkit/site.py` (`configs/videos.yaml`, `data/common`), `evalkit/export_summary.py` (`configs/clips.yaml`). Files in `configs/`: `clips.yaml`, `data_sources.yaml`, `demo.yaml`, `interaction_types.yaml`, `metric_groups.yaml`, `metric_registry.yaml`, `metric_sets.yaml`, `paths.example.yaml`, `thresholds.yaml`, `viewer_options.yaml`, `videos.yaml`, `robots/`.

**Written into the source tree.** `configs/user/` (the Library page's saved interaction types and scenario copies, `evalkit/library.py`) and `site/applied/<timestamp>/` (reports run by the Apply endpoint, `evalkit/serve.py`, `APPLIED_ROOT`; the endpoint starts `python -m evalkit report` with the same interpreter). Both folders are gitignored. In an installed package these paths fall inside site-packages.

**Outside the package.**
- `tools/`: `ib_demo.py` (check, build, serve), `ib_godot.py`, `ib_manifest.py`, `build_ib_data.py`, `build_ib_viewer3d.py`, `build_ib_page.py`, `build_metrics_page.py`, `build_viewer3d.py`, `build_demo.py`, `build_demo_viewer.sh`, `build_ib_demo.sh`, `export_gap_curves.py`, `render_demo_frames.py`. Each locates the repository root from its own file and reads `web/`, `configs/`, `evalkit/web`, `evalkit/scenarios` or `third_party/ib_viewer` from it. `evalkit` itself does not import from `tools/` or `third_party/`.
- `web/metrics_prototype/` (the page's HTML, CSS and JS), `web/presets/`, `web/demo_page.js`: read by `build_metrics_page.py`, `build_demo.py`, `export_gap_curves.py`.
- `third_party/ib_viewer/` (`viewer.patch`, `visuals.py`, licence and notice): used by the viewer build.

**Extras each command needs.**
- Base install (`numpy`, `pyyaml`, `matplotlib`; matplotlib is imported at module level by `evalkit/plots.py`): `evalkit` commands that read converted clips and write reports; `python tools/ib_demo.py serve` and `python -m evalkit serve` for a built page.
- `mujoco` (the `fk` extra): anything that computes forward kinematics on an MJCF through `evalkit/adapters/fk.py` (lazy import, raises an adapter error without it). The conversion and model-check commands (`convert`, `convert-ib`, `verify-adapter`, `compare-models` and the commands that call them) use it; the exact list has not been traced exhaustively.
- `ib-web` (`mujoco`, `trimesh>=4.8.3,<5`, `scipy>=1.10`): `tools/ib_demo.py check|build`, `build_ib_viewer3d.py`, `build_viewer3d.py`, `render_demo_frames.py` (which also imports PIL, not listed in any extra).
- Not in any extra: Godot 4.4.1 and its web template (all viewer builds), an InteractionBench checkout (read only), Node.js (JS tests), Playwright and Chrome (browser tests), PIL (`render_demo_frames.py`).
- `dev` (`pytest>=8`): the test suite.

**Not decided.** Whether the page build stays a source-checkout workflow, with only the evaluator packaged, or the tools and the page assets are packaged too; where user types and applied reports are written once the tree is read-only; whether `configs/` moves into the package.
