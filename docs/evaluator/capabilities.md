# Evaluator capability matrix

The evaluator (`papaya830/evaluation-metrics` `v1.handoff` at `cb234b9`) is part of the `interactionbench`
distribution: the `evalkit` package with its configurations, scenarios, web pages, tools and
third-party viewer files is installed with the wheel, and its optional dependencies are the
`evaluation-core`, `evaluation`, `evaluation-web` and `evaluation-video` extras (see the
[evaluation guide](../evaluation.md#evaluate-an-outcome) for which operation needs which). The machine-readable record of where
each of the 186 tracked files went is [`migration-map.json`](migration-map.json); the executable
checks are in [`tests/test_migration.py`](../../tests/test_migration.py). The evaluator's own guide
is kept as the upstream reference in [README.md](README.md); its install commands and `tools/`
paths describe the evaluator's own repository. In InteractionBench, paths that start with
`configs/`, `web/` or `tools/` name package data of the installed `evalkit`
(`python -m evalkit.tools.NAME`, `evalkit-tool NAME`), and installation is described in the
[evaluation guide](../evaluation.md#evaluate-an-outcome).

Status words: **integrated** means reachable through an installed entry point and covered by
tests; **inherited** means the evaluator itself documents the behavior as unavailable.

Unavailable and unimplemented behavior remains **open work**, including inherited behavior.
Neither a passing regression that asserts a disabled control nor a note about a prototype
completes that feature. See the [open functionality list](OPEN_WORK.md).

## Entry points

| Entry point | What it is |
| --- | --- |
| `evalkit COMMAND` (`python -m evalkit`, `interactionbench metrics COMMAND`) | The evaluator's 19 commands, unchanged. Without the `evaluation-core` extra it says what to install (`evalkit.entry`). |
| `evalkit-tool NAME` (`python -m evalkit.tools.NAME`) | The evaluator's tools (formerly `tools/*.py`, `plot_metrics.py`, `make_composites2.py`). `--print-path SCRIPT` locates the two bash wrappers. Each tool checks only what its operation needs (`evalkit.entry.tool_requirements`): `make-composites` the `evaluation-video` extra, `ib-demo serve` the core without MuJoCo or trimesh, `ib-demo check`/`build` their own complete checks; help, `--print-path` and `ib-godot` nothing. |
| `interactionbench evaluate OUTCOME --config FILE` and `interactionbench.evaluation.evaluate()` | The integrated evaluation of one finalized Outcome ([evaluation guide](../evaluation.md#evaluate-an-outcome)). |
| `interactionbench run SETUP --evaluate --evaluation-config FILE` and `run_and_evaluate()` | Run a trial, then evaluate its finalized, closed Outcome once. |
| `interactionbench results --runs DIR [--runs DIR ...] [--open]` | The local results server (below). |
| `interactionbench web-viewer --godot GODOT --web-template ZIP` | Build the generic browser 3D viewer once. |

## Commands

| Command | Purpose | Tests | Status |
| --- | --- | --- | --- |
| `evalkit run` | score one clip | `tests/evaluator/test_cli.py`, `test_report.py` | integrated |
| `evalkit convert` | convert a GMR or OmniRetarget method directory (pickles + MJCF) to the common npz | `test_adapters.py` | integrated |
| `evalkit convert-ib` | convert an InteractionBench `reference.json` with its human import to the common npz | `test_ib_adapter.py`, `tests/test_evaluation.py` | integrated (also inside `evaluate`) |
| `evalkit verify-adapter` | foot heights, keypoint geometry, alignment, observations | `test_adapters.py` | integrated |
| `evalkit report` | tables, observations, JSON, CSV and plots for variants of a clip; `--ib-outcome` adds the physics section | `test_report.py`, `test_ib_physics.py`, `tests/test_evaluation.py` | integrated (also inside `evaluate`) |
| `evalkit compare-models` | compare two MJCF models: joint ranges, body origins | `test_adapters.py` | integrated |
| `evalkit verify-all` | convert + verify + crosscheck both legacy methods, then compare models | `test_adapters.py` | integrated |
| `evalkit crosscheck` | an existing metrics.json beside the evaluator's foot metrics | `test_adapters.py` | integrated |
| `evalkit export-long` | headline metrics as the long CSV of `plot-metrics` | `test_summary.py`, `tests/test_evaluation.py` | integrated (also inside `evaluate`: `metrics_long.csv`) |
| `evalkit export-summary` | one filtered CSV from several report.json files | `test_summary.py` | integrated |
| `evalkit check-scenarios` | scenario trigger and success detector on the human reference | `test_scenario.py` | integrated (also behind `api/validate`) |
| `evalkit summary` | terminal summary of report.json files; `--rules FILE` adds the reader's passing targets, `--curves FILE...` (each clip's `gap_curves.json`; also repeatable) supplies the stored frame curves for share-of-window targets, worst frames and hard limits, and `--targets-report NEW_FILE` writes the records with `passing_targets` exactly as the page's Full results export | `test_summary.py`, `test_rules.py`, `test_passing_target_parity.py`, `tests/test_share_target_browser.py` (Chrome) | integrated (also inside `evaluate`: `summary.txt`, `summary.json`) |
| `evalkit new-scenario` | validate scenario-builder choices and write the scenario YAML | `test_builder.py` | integrated (also behind `api/apply`) |
| `evalkit serve` | the legacy static-site server with `/api/validate`, `/api/apply`, `/api/types` | `test_serve.py`, `test_apply.py`, `test_library.py` | integrated |
| `evalkit export-site` | manifest.json, videos and `index.html` for the static results viewer, the overview and the builder files | `test_site.py`, `test_overview.py`, `tests/test_results_server.py` | integrated (also `/sets/NAME/site/`) |
| `evalkit list-metrics` | the registry: key, stage, unit, scope, origin, sources, needs, verified status | `test_registry.py` | integrated |
| `evalkit cite` | source and deviation text for selected metrics | `test_registry.py` | integrated |
| `evalkit metrics-table` | flat metric list per stage and the derived-metrics table | `test_registry.py` | integrated |
| `evalkit synth` | a synthetic two-person clip | `test_cli.py` | integrated |

## Tools

| Tool | Purpose | Tests | Status |
| --- | --- | --- | --- |
| `evalkit-tool build-demo` | the demo page (baked replay frames) | `test_physics_export_page.py` | integrated |
| `evalkit-tool build-ib-data` | convert references and write one report per clip from a runs manifest (`--scenario`, `--clips-config` added so any clip ID works) | `tests/test_evaluator_tools.py` | integrated |
| `evalkit-tool build-ib-page` | the InteractionBench results page from a manifest, reports and a viewer build | `test_ib_page.py`, `test_physics_export_page.py` | integrated |
| `evalkit-tool build-ib-viewer3d` | the embedded Godot web viewer with a manifest's replays packed in | `test_portable_build.py` | integrated (needs Godot 4.4.1 and the web template to run a build) |
| `evalkit-tool build-metrics-page` | the four-tab metrics page from report.json files | `test_metrics_page.py`, `test_apply.py` | integrated |
| `evalkit-tool build-viewer3d` | the embedded Godot web viewer for one converted clip | `test_portable_build.py` | integrated (needs Godot 4.4.1 and the web template to run a build) |
| `evalkit-tool export-gap-curves` | per-frame hand-gap curves of a handshake or hug report | `test_hug_gap_curve.py`, `test_metrics_page.py`, `tests/test_evaluation_integrity.py` | integrated (also inside `evaluate`: `gap_curves.json`) |
| `evalkit-tool ib-demo` | check, build and serve the InteractionBench page (portable launcher) | `test_portable_build.py` | integrated |
| `evalkit-tool ib-godot` | dry-run `viewer.patch` against a Godot project | `test_portable_build.py`, `tests/test_web_runtime.py` | integrated |
| `evalkit-tool make-composites` | labelled 2x2 / side-by-side video composites with ffmpeg | `tests/test_evaluator_tools.py` | integrated |
| `evalkit-tool plot-metrics` | slide-style charts from a long-format CSV (a blank, unavailable value is never drawn: its slot says "not available", a metric without any finite value is a marked panel, the figure counts them, and the panels/grouped value CSVs keep it blank) | `tests/test_evaluator_tools.py` | integrated |
| `evalkit-tool render-demo-frames` | JPEG replay frames and wrist overlays (MuJoCo off-screen) | `tests/test_evaluator_tools.py` | integrated (any two-robot model; EGL forced only on headless Linux) |
| `build_demo_viewer.sh`, `build_ib_demo.sh` | the legacy bash wrappers, package data | `tests/test_evaluator_tools.py` (syntax, location) | integrated |

## Library features

| Feature | Module | Status |
| --- | --- | --- |
| Adapters: GMR, OmniRetarget, common npz, InteractionBench reference and outcome, forward kinematics, model checks, crosscheck, diagnostics | `evalkit.adapters` | integrated |
| Scenario definitions, windows, builder spec and builder | `evalkit.scenarios` | integrated |
| Metric registry, presets, groups, selection, citations | `evalkit.registry`, `evalkit.selection`, `evalkit.metric_tags` | integrated |
| Kinematic, interaction, counting and physics metrics | `evalkit.metrics` | integrated |
| InteractionBench physics section (fall, tracking, contacts and forces, effort receipts, coverage) | `evalkit.ib_physics` | integrated |
| Reports (txt, json, csv, hug human CSVs) and figures | `evalkit.report`, `evalkit.report_workflow`, `evalkit.plots` | integrated |
| Rules (pass/fail lines), library of interaction types, data sources, viewer options | `evalkit.rules`, `evalkit.library`, `evalkit.data_sources`, `evalkit.viewer_options` | integrated |
| Page data, static site, overview, builder site | `evalkit.page_data`, `evalkit.site`, `evalkit.overview_site`, `evalkit.builder_site` | integrated |
| [Document versions](VERSIONS.md) of report records, physics blocks, curves and page data: stamped by every writer, checked by every reader in Python and in the page; unstamped legacy data is read as before; another schema or a newer version is refused with both versions named | `evalkit.schemas`, `evalkit/web/schema_core.js` | integrated (`tests/evaluator/test_schema_version_parity.py`, `test_schema_version_readers.py`, `tests/test_results_server.py`, `tests/test_schema_version_browser.py` in Chrome) |
| Hug diagnostics, observations, keypoints, geometry, synthetic clips | `evalkit.hugdiag`, `evalkit.observations`, `evalkit.keypoints`, `evalkit.geometry`, `evalkit.synthetic` | integrated |

## Metrics the evaluator does not implement (inherited)

The generic registry has 36 metrics; 30 are implemented and six carry `status: not_implemented`
in the evaluator itself. They are not migration omissions, and no definition was invented for
them:

| Registry key | Generic registry | InteractionBench physics section (`--ib-outcome`, `evaluate`) |
| --- | --- | --- |
| `mpjpe` | not_implemented | measured separately: `tracking.*.mpjpe_m` against the reference, all frames and before the first fall |
| `local_tracking_error` | not_implemented | measured separately: `tracking.*.local_position_error_m` |
| `contact_force_symmetry` | not_implemented | `not_available` when no robot-robot contact, `not_computed` when contact exists (the definition is not implemented) |
| `contact_force_profile` | not_implemented | `not_available`: needs a human force reference |
| `terrain_adaptation` | not_implemented | `not_available`: needs uneven terrain with a terrain-aware reference |
| `object_displacement_error` | not_implemented | `not_available`: needs a manipulated object with a reference pose |

The physics section also reports fall times, global position and yaw error, joint-angle RMS,
floor and robot-robot contact counts and net forces, and joint effort when the simulation
declared per-tick receipts (otherwise `not_available`, never zero).

## Pages and the results server

`interactionbench results` serves the evaluator's pages for saved Outcomes (see the
[evaluation guide](../evaluation.md#browse-results)). The pages' controls act on real data from the
server, except the inherited prototype controls listed [below](#inherited-prototype-controls):

| Page or route | Source | Tests | Status |
| --- | --- | --- | --- |
| Run catalogue `/` (runs, execution states, coverage, evaluations, files, replays, evaluate buttons) | `interactionbench/evaluation/web/results.*` | `tests/test_results_server.py` (HTTP and node DOM) | integrated |
| Four-tab page `/sets/NAME/`: **Library** (interaction types, your types through `api/types`, clips), **Rules** (metric selection, pass/fail lines, the scenario: pairs, trigger, leniency, trim, success rule, metrics), **Viewer** (human mocap frames with the hand-gap overlay, kinematic reference and physics runs in the 3D viewer or rendered frames, one timeline, flagged and worst frames), **Results** (charts of the chosen metrics, physics comparison, Export) | `evalkit/web/metrics_prototype`, `demo_page.js` | `tests/evaluator/test_metrics_page.py`, `test_results_page.py`, `test_viewer_page.py`, `test_rules_page.py`, `test_apply.py`, `tests/test_results_server.py`, `tests/test_report_export.py` (Full results by evaluation identity), `tests/test_timeline_coverage.py` (a run's end on the shared timeline), `tests/evaluator/test_full_results_export.py`, `tests/test_web_runtime.py` and `tests/test_browser_results.py` (Chrome: downloads, PNG charts, a shorter pane) | integrated |
| **Rules: Apply to clip** (`api/apply` with the Rules tab's scenario document): every evaluation of the clip computed again with the scenario, as `evaluate` computed it (each method's report with its own profiles, options and height ratio; each physics run's section read again from its Outcome with its verified model; the per-frame curves); the Viewer, Results charts and every export follow, with a banner, until Reset; a run that cannot be computed again fails the Apply with the reason | `interactionbench.evaluation.applying`, `server.py`, `44_rules_lines.js`, `50_define.js` (`appliedState`, `postApply`) | `tests/test_results_server.py::test_rules_apply_recomputes_every_run_of_the_clip`, `::test_apply_fails_clearly_when_a_physics_run_cannot_be_computed_again`, `::test_the_rules_tab_apply_drives_viewer_results_and_export` (the page's own controls against the server), `tests/test_web_runtime.py::test_the_rules_tab_applies_a_scenario_in_the_browser` (Chrome) | integrated (new in the integration) |
| Scenario builder `/sets/NAME/builder.html` with `api/validate` on the set's human clips | `evalkit/web/builder.html`, `builder_core.js` | `test_builder_js.py`, `test_builder_site.py`, `tests/test_results_server.py` | integrated |
| Static results site `/sets/NAME/site/` (`manifest.json`, the evaluation viewer `index.html`, the scenario builder with its checks sent to `/sets/NAME/api/validate`, nested files such as `charts/` and `videos/`), **Overview** `/sets/NAME/site/overview.html` | `evalkit.site`, `evalkit.overview_site`, `evalkit.builder_site`, `evalkit/web/index.html`, `overview.html` | `test_site.py`, `test_overview.py`, `tests/test_results_server.py` (HTTP and node DOM) | integrated; the overview's method columns, names, colours, physics runs (controller and run), per-frame series and key metrics are the set's; its Live tab is the set's working note (the `run --viewer` command and links); legacy exports keep the GMR/OmniRetarget columns and add any other scored method |
| Browser 3D viewer `/sets/NAME/viewer3d/` | one Godot 4.4.1 web build (`interactionbench web-viewer`), replays, model meshes and saved-scene assets from `/sets/NAME/viewer3d/data/` | `tests/test_web_runtime.py` (patches, manifests, stale builds; real build and headless Chrome under the `godot` marker, including a saved scene with a GLB asset), `tests/test_evaluation_scenes.py` | integrated |
| JSON: `/api/runs`, `/api/runs/RUN`, `/api/runs/RUN/evaluations/EVAL`, `/api/sets`, `/api/configs`, `/api/jobs`; files: `/api/runs/RUN/replay.json`, `/api/runs/RUN/evaluations/EVAL/files/NAME`; `POST /api/evaluate` | `interactionbench.evaluation.server` | `tests/test_results_server.py` | integrated |
| Demo page and the InteractionBench page (baked builds) | `build-demo`, `build-ib-page`, `ib-demo` | `test_physics_export_page.py`, `test_ib_page.py`, `test_portable_build.py` | integrated (offline builds) |

## Inherited prototype controls

The evaluator ships some controls and settings as design prototypes or with values it marks as
guesses. They are kept as shipped (every original capability stays) and are **not** production
operations; the table says what each does today and what works instead. Settings that are
implemented definitions with guessed values are told apart from controls that do nothing.

| Control or setting | Where | What it does today | What works instead |
| --- | --- | --- | --- |
| `dance` scenario | `evalkit/scenarios/dance.yaml` (Library type Dance) | an implemented scenario the evaluator marks `tuned: false`, "every value is a placeholder", no success task: windows and metrics are computed with guessed numbers | a scenario of your own (`scenario:` in the evaluation config, or the Rules tab and Apply) |
| `high_five` interaction type | `configs/interaction_types.yaml` (`stub: true`) | listed in the Library with "No clips yet" and no metrics; it has no scenario file | add your own type based on a scenario (Library, `api/types`) |
| Guessed scenario numbers (trigger, leniency 0 and 10 cm, trim, the shipped handshake/hug/reach values, the hug gap flag threshold, Strict/Medium/Lenient lines) | scenarios, `configs/demo.yaml`, Rules steps 2 and 6 | implemented settings whose values the evaluator labels GUESS; none is calibrated | your own values in the Rules tab, applied with Apply |
| **Share of the window** ("At least a share of the window", step 3) and `share_of_window` pass/fail lines | Rules tab, rules engine | The success choice is implemented as `distance_share`: saved, validated, scored through Apply and exported with frame counts. Existing scenarios retain their previous rule until this mode is selected. A `share_of_window` passing target counts the window frames of the run's complete stored curve, identically in Python (`evalkit summary --curves`, `--targets-report`) and the page; a missing, malformed or incomplete curve keeps it "not evaluated", and a hard limit still fails on the worst window frame. | `tests/test_share_window_rule.py`, `tests/test_share_window_browser.py`, `tests/evaluator/test_passing_target_parity.py`, `tests/test_share_target_browser.py`; [active checklist](IMPLEMENTATION_CHECKLIST.md) |
| **Your metrics** (step 5) | Rules tab | definitions matched to the evaluator's metrics and exported in a metrics file; evalkit does not compute them | the metric bank (step 4) |
| Physical metric pills | Rules tab, step 4 | disabled: physics is measured for every physics run and shown in its card, not chosen here | the physics cards and the Results physics table |
| **Add your own clip** (disabled, "to do: design later") | Library, clips of a source | nothing | a new clip enters a set by importing the motion, running a trial and evaluating it (`interactionbench import-motion`, `retarget-setup`, `run --evaluate` or `evaluate`) |
| Data source **Other** form (nothing is saved) | standalone metrics prototype only (hidden on the results server's pages) | shows the fields a source would need | the read-only source list of `configs/data_sources.yaml` and the set's own source |
| Define tab (`#define`, hidden from the tab bar): tolerance x forearm length, "stay close to the reference", overlap depth, body parts outside the three v1 pairs, share of the window, the frames-in-a-row field, "Reference passes / Mismatched pair fails: pending", the schema 2 rule preview | `50_define.js` | preview only, never sent; its **Apply rule** sends the v1 parts it can express (a fixed limit with the report's trigger) to `api/apply`, which on the results server computes the clip again like the Rules tab | the Rules tab and Apply |
| Viewer: **Policy** (example names), **Keep all viewers on the same frame** (always on), video placeholders | standalone metrics prototype | placeholders (the results page shows real runs, the hand-gap line and a Physics run choice instead) | the results page's Viewer |
| Results: **Human mocap values** export box | Export panel | disabled: the reports hold no per-metric human values | none |
| **Model-drafted scenario (NOT CONNECTED)** slot | scenario builder | pasting a drafted choices JSON loads it into the form for review; no model is called | the builder itself, its checks on the human clip, and the Rules tab's Apply |
| **Live view (not connected)** tab | overview of a legacy `export-site` (no set data) | describes the message a live viewer would get; its button is disabled | the overview of an evaluation set, whose Live tab is replaced by a working note (`interactionbench run SETUP --run-id RUN_ID --viewer godot --registry integrations/godot/viewers.toml`, links to the set's 3D replays and the run catalogue) |
| Rules "finding it again with yours needs a rerun, which is not connected yet" and the "preview only: not applied yet" chips | standalone metrics prototype and demo builds (no results server) | the page writes the scenario file only | on the results page these say "Apply" and the chips show whether it was applied |

## Defects corrected during the integration

| Defect | Regression test |
| --- | --- |
| `fall_check` indexed the simulated clip with the reference's link order, so a reordered simulation reported a fall at frame 0 | `tests/evaluator/test_report.py::test_fall_check_indexes_each_clip_by_its_own_link_order` |
| `render_demo_frames` forced `MUJOCO_GL=egl` (invalid on macOS and Windows) and assumed 36 coordinates per robot | `tests/test_evaluation_integrity.py`, `tests/test_evaluator_tools.py` |
| `build_ib_data` accepted only the packaged demo clip IDs | `tests/test_evaluator_tools.py` |
| Clips-catalogue scenario files were read relative to the current folder; the evaluation identity did not cover the scenario file a catalogue names | `tests/test_evaluation_integrity.py` |
| Physics "not available" reasons named one dataset | (text only) |
| `evalkit` failed with a traceback without its extras | `tests/test_evaluation_integrity.py` |
| Integration review: a set name with CR/LF reached the redirect's `Location` header | `tests/test_results_server.py::test_path_components_with_control_characters_never_reach_a_header` |
| Integration review: a regular `attempt.json` beside a linked `run.sqlite3` (or linked reference or journal) was listed and read | `tests/test_results_server.py::test_an_outcome_with_any_linked_file_is_never_listed_or_read` |
| Integration review: one structurally damaged evaluation record broke the whole run list | `tests/test_results_server.py::test_one_damaged_evaluation_record_is_reported_alone` |
| Integration review: identical page reads rebuilt the page, and every frame request re-hashed every output of the set | `tests/test_results_server.py::test_identical_page_reads_reuse_one_page_and_real_changes_rebuild_it`, `::test_a_frame_request_reads_only_that_frame` |
| Integration review: the static site's builder called absent root endpoints; nested site files were refused | `tests/test_results_server.py::test_the_static_site_builder_checks_clips_through_this_set`, `::test_nested_static_site_files_are_served_and_checked` |
| Integration review: the set overview showed empty GMR/OmniRetarget columns instead of the set's methods | `tests/test_results_server.py::test_the_overview_shows_the_sets_own_methods_and_controllers`, `::test_the_overview_page_renders_the_sets_methods` |
| Integration review: browser replays dropped the trial's saved scene and assets | `tests/test_evaluation_scenes.py`, `tests/test_web_runtime.py::test_the_runtime_shows_a_replay_in_its_saved_scene` |
| Integration review: malformed runtime manifests raised or were accepted; stale builds of another viewer version were served | `tests/test_web_runtime.py::test_malformed_manifests_are_refused_in_both_modes`, `::test_builds_of_another_viewer_version_are_never_served` |
| Integration review: the mesh export group was a shared module setting | `tests/test_evaluation_integrity.py::test_mesh_groups_belong_to_each_export_even_when_exports_run_at_once` |
| Integration review: an explicit `make-composites --composite` that was not made exited 0 | `tests/test_evaluation_integrity.py::test_an_explicit_composite_that_is_not_made_fails` |
| Integration review: tool dependency checks demanded MuJoCo/trimesh for `ib-demo serve` and YAML/matplotlib for video composites | `tests/test_evaluation_integrity.py::test_serving_a_built_page_needs_no_simulator_or_web_build_tools`, `::test_video_composites_need_only_the_video_extra` and neighbours |
| Integration review: an Outcome folder named `scene`, `replay` or `evaluations` was never listed | `tests/test_results_server.py::test_an_outcome_folder_may_have_any_name` |
| Integration review: the shared timeline went below frame 0 when an animation timestamp was older than Play (a stale queued frame), and the readout formatted a sample that did not exist (`fmt` of `undefined`), stopping playback; quick Pause/Play started a second loop | `tests/test_results_server.py::test_the_shared_timeline_stays_on_real_frames_whatever_the_animation_clock_does`, `tests/test_web_runtime.py::test_the_results_page_drives_every_viewer_with_one_timeline` (Chrome) |
| Integration review: two references of one method sharing their first six hex digits became one column (one was dropped), and a generated column could equal a method's name | `tests/test_results_server.py::test_references_sharing_a_prefix_and_look_alike_methods_keep_their_own_columns`, `::test_column_ids_stay_distinct_whatever_a_method_is_called` |
| Integration review: Apply was reachable only from the hidden define route, ran a kinematic-only report with one height ratio for every method and showed the stored physics and old gap-curve windows beside it | `tests/test_results_server.py::test_rules_apply_recomputes_every_run_of_the_clip`, `::test_the_rules_tab_apply_drives_viewer_results_and_export`, `::test_apply_fails_clearly_when_a_physics_run_cannot_be_computed_again`, `tests/test_web_runtime.py::test_the_rules_tab_applies_a_scenario_in_the_browser`, `tests/evaluator/test_apply.py` |
| Integration review: an explicit `MUJOCO_GL` the platform lacks (or a MuJoCo native library that does not load) raised a traceback from `evaluate`, `run --evaluate` and `results` | `tests/test_evaluation_integrity.py::test_evaluation_preflight_reports_an_unusable_backend_without_a_traceback`, `::test_evaluation_preflight_reports_a_native_library_that_does_not_load` |
| Integration review: a record with a malformed nested field (`results.viewer.frames = {"invalid": 1}`) passed validation and took the whole set page down | `tests/test_results_server.py::test_a_record_with_a_malformed_nested_field_is_left_out_with_a_visible_reason`, `::test_absent_and_unavailable_result_blocks_are_legitimate`, `::test_a_consistent_but_malformed_output_is_left_out_not_fatal` |
| Integration review: a record edited in place (same ID and time) kept the cached page and its old labels | `tests/test_results_server.py::test_an_edited_record_rebuilds_the_page_even_with_the_same_id_and_time` |
| Integration review: the overview's live note named a command line the CLI does not accept | `tests/test_results_server.py::test_the_live_view_note_names_a_command_that_runs` |
| Integration review: the evaluated-scene Godot tests ran in no CI job, and the source archive was built but not verified | `tests/test_workflows.py::test_every_godot_test_file_runs_in_a_ci_gate` |
| Integration review: a result computed without trimesh (no model meshes) was reused after the `evaluation-web` extra was installed, and after dependency upgrades; the identity held the code digest only | `tests/test_evaluation_integrity.py::test_a_result_made_without_an_optional_extra_is_not_reused_once_it_is_installed` |
| Integration review: a method was labelled with its method ID (`IB_OMNI`) when the reference records the retargeter as `identity.name` | `tests/test_evaluation_sets.py::test_columns_are_named_after_the_recorded_retargeter_identity`, `::test_column_labels_read_the_recorded_name_then_the_identity_then_the_method` |
| Integration review: Apply exported every evaluation's curves with the first evaluation's robot profile, so evaluations with other profiles lost all curves | `tests/test_evaluation_sets.py::test_apply_exports_every_evaluations_curves_with_its_own_robot_profile` |
| Integration review: a set's combined curves kept one scaled-human series, so the Viewer compared every run with the first evaluation's height ratio | `tests/test_evaluation_sets.py::test_every_curve_keeps_its_own_evaluations_scaled_human`, `::test_the_viewer_compares_each_run_with_its_own_scaled_human`, `tests/test_web_runtime.py::test_the_viewer_reads_each_runs_own_scaled_human_in_the_browser` (Chrome) |
| Integration review: the static site rebuilt each record's scenario from the packaged file of its name (a custom scenario file failed; a custom definition under a built-in name was replaced) and used one robot profile for every method | `tests/test_evaluation_sets.py::test_the_static_site_uses_each_evaluations_kept_custom_scenario_and_profile`, `::test_the_static_site_keeps_a_changed_definition_under_a_built_in_name` |
| `plot_metrics.py` (inherited): a blank (unavailable) value in the long CSV became NaN and every layout passed it to the axis range (`Axis limits cannot be NaN or Inf`) | `tests/test_evaluator_tools.py::test_plot_metrics_marks_unavailable_values_in_every_layout` |

## Not verified here

Ordinary hosted browser tests run Chrome headless with SwiftShader on synthetic runs; the
Godot tests use the pinned 4.4.1 build. Asset-gated tests and separate private QA runs also
exercise real motions, G1 meshes, Blender, controllers and scenes. Manual interactive checks
have covered macOS, but not Linux or Windows. Automated CI does not substitute for those
remaining platform checks or validate scientific definitions.

## Imported handoff additions

Threshold bases and origins, A/C/custom fall rules, success closest/count/margin details,
wrist/palm measurement metadata and the neutral 3D line are included. On the results server,
Rules Apply recomputes the chosen fall rule and exports each run's scored definitions. Terminal
runs are discovered automatically; Library keeps actual set clips. Mixed-rate panes use common
time, retain native samples and stop measurements at their own last sample.

`large_angle.threshold_rad` now accepts a configured positive finite angle and reaches the
measured physics ratio, saved settings, Apply and exports; the shipped default remains 0.5 rad.
Older snapshots without the new optional entry remain readable. The regression is
`tests/test_large_angle_configuration.py`. Scientific definitions remain provisional as
described in the upstream handoff and metric documents, and the open work above remains open.
