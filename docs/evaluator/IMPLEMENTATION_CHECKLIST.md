# Integration implementation checklist

**NOT READY TO MERGE.** Checked means implemented and verified, not merely described.
Progress: **4 of 30 groups verified**. The prior UI pass is verified separately.

Current task: **UPSTREAM-03**, the next item whose contract is already defined (by upstream `799c0dc`), then UPSTREAM-04. RULE-02, RULE-03 and RULE-04 wait for the decisions recorded under them.

## Work to complete

- [ ] **METRIC-01**: Connect physics metrics to the report command.
  - Finish when: Define reference/output pairing in the reporting interface, connect each supported physics metric, and verify report, summary, selection and export results against independent calculations. Preserve pinned-root guards.
- [ ] **METRIC-02**: Implement contact-force symmetry.
  - Finish when: Establish the measured quantity and contact grouping, implement it, and test asymmetric and symmetric contact cases. A no-contact reason is not an implementation.
- [ ] **METRIC-03**: Compare robot and human contact forces.
  - Finish when: Provide a compatible human force reference and an agreed comparison definition, then implement and test it.
- [ ] **METRIC-04**: Measure terrain adaptation.
  - Finish when: Define the terrain-aware reference, inputs and score, implement the metric, and test uneven terrain.
- [ ] **METRIC-05**: Measure object motion and manipulation success.
  - Finish when: Provide object identities, observed/reference poses and the task definition, connect simulation/output support, and independently verify the score.
- [ ] **METRIC-06**: Complete local tracking measurements.
  - Finish when: Establish the complete comparison contract and implement and verify the missing components.
- [x] **SCORE-01**: Compute interaction success for physics runs, including falls.
  - Finish when: Use a justified reference/normalization contract for physics outputs and test standing, fallen and partial runs without inventing post-coverage data.
  - [x] SCORE-01.a: Compute existing success criteria from observed physics positions with fixed reference normalization.
  - [x] SCORE-01.b: Preserve unknown verdicts and full denominators for incomplete windows.
  - [x] SCORE-01.c: Verify reports, page readouts, downloaded exports, actual runs and installed artifacts.
  - Verified: 86fcb7917f260bb53eed79477f154539a12f61be:1956checkout +1778own-installed-sdist tests,0warnings/0skips; all21hostedCIjobs49160208808; four fresh GMR/Omni xPD/YAHMP trials and96 independent success comparisons across8profile blocks; actualChrome readouts/downloadedCSV; full/partial/empty/fallen/no-task modes checked. Configured criteria only; SCIENCE-01 remainsOPEN.
- [x] **RULE-01**: Save and score the share-of-window rule.
  - Finish when: Add a validated backend rule, connect Apply, reports, flags and every export, and test the window denominator and boundary cases.
  - [x] RULE-01.a: Validate and compute the share rule with independent boundary tests.
  - [x] RULE-01.b: Connect Rules save/import, Apply, reports, curves/flags and settings exports.
  - [x] RULE-01.c: Verify actual browser controls and downloaded files; account for physics-success dependency SCORE-01.
  - [x] RULE-01.d: Reconcile share passing-target evaluation from stored curves in Python and the browser; missing curves must stay explicitly unavailable.
  - Verified: 265759f40dfe152903cc8a56ed61934499cef71a: 1946 checkout + 1788 own-installed-sdist tests passed, 0 failed, 0 warnings, synthetic inputs only (33/13 skips, each a private or external asset gate; 0 tests removed); 607 generated and boundary cases equal an independent calculation in Python and the page core, field for field; actual Chrome Full results and Metrics summary downloads equal `evalkit summary --targets-report` on each evaluation's own files (kinematic and three physics viewers) and stay not evaluated without curves; fresh wheel-only, evaluation-core and extracted-source installs; all 21 hosted CI jobs 49216686557. Real-data and manual Linux/Windows acceptance were not repeated for this item.
- [ ] **RULE-02**: Execute supported user-defined metrics safely.
  - Finish when: Define a safe computation/input contract, implement execution and provenance, and independently verify results. Matching an existing metric is a separate working feature.
  - Needs decision: which computations a user definition may express (for example, a fixed set of operations over existing per-frame series) and their inputs.
- [ ] **RULE-03**: Complete the unfinished scenario-definition controls.
  - Finish when: Connect each accepted definition to the scenario format, backend computation, validation and export, with meaningful end-to-end tests.
  - Needs decision: which Define-page definitions are accepted (reference-relative tolerance, overlap depth, more body pairs, richer hold rules, reference/mismatched-pair checks), each with its formula.
- [ ] **RULE-04**: Make physics metric selection work.
  - Finish when: Implement and verify selection across computation, display and export, or obtain an explicit product decision changing the supported interface.
  - Needs decision: whether deselecting a physics metric skips computing it (changing evaluation identity and reuse) or only removes it from display and exports.
- [ ] **LIBRARY-01**: Import and persist new clips and sources.
  - Finish when: Implement validated source/clip persistence and a usable import/run/evaluation workflow, then verify that the resulting clip can actually be selected and replayed.
- [ ] **VIEWER-01**: Support independent playback and real policy/media choices.
  - Finish when: Implement and verify independent playback and actual policy/media data, or obtain an explicit product decision changing the supported interface. A disabled checkbox is not a working toggle.
- [ ] **EXPORT-01**: Export defined human baseline metrics.
  - Finish when: Compute or provide defined human baseline values and verify downloaded exports against them.
- [ ] **BUILDER-01**: Connect model-generated scenarios with validation and review.
  - Finish when: Specify a provider/configuration and review/validation workflow, implement it, and test valid and invalid generated scenarios.
- [ ] **LIVE-01**: Connect the browser live-trial workflow.
  - Finish when: Define and implement the intended live control/connection workflow and test actual live behavior. Native live viewing already works.
- [ ] **SCENARIO-01**: Complete High-five and Dance task definitions.
  - Finish when: Supply and implement task definitions and test real positive/negative cases. Merely listing the interaction type is insufficient.
- [ ] **SCIENCE-01**: Validate scientific definitions and calibrate thresholds.
  - Finish when: Complete source-by-source definition review and an independent reference dataset/calibration protocol. Numeric parity with the same implementation does not establish scientific validity.
- [ ] **STORAGE-01**: Support safe import publication on affected filesystems.
  - Finish when: Implement an agreed publication strategy preserving no-overwrite and partial-output guarantees and verify it on an actual affected filesystem. No NFS environment has been qualified here.
- [ ] **PLATFORM-01**: Complete manual Linux and Windows acceptance.
  - Finish when: Exercise native live-to-replay and browser interactions/downloads on those platforms. Hosted automated CI is separate evidence.
- [ ] **NATIVE-01**: Find and fix the intermittent native-scene failure.
  - Finish when: Reproduce the failure, capture its cause, fix it with a regression and verify unchanged assertions and timeouts. A passing retry does not close it.
- [ ] **INSTALL-01**: Verify clean optional solver installations.
  - Finish when: Verify clean supported solver installations independently. Borrowing existing QA dependencies does not establish a clean installation.
  - State: OPEN_UNVERIFIED
- [ ] **DEFERRED-OMOMO**: Single-actor OMOMO replay: keep separately deferred.
  - Finish when: Obtain separate scope approval, then implement and verify the single-actor workflow from trial to browser replay.
  - State: DEFERRED_NOT_IMPLEMENTED
- [ ] **RENDER-01**: Complete CPU rendering parity with OpenGL.
  - Finish when: Implement and visually verify textures, transparency, reflections and cast shadows on CPU if parity is required. Geometry-only validation does not close it.
  - State: OPEN_NOT_IMPLEMENTED
- [x] **MAINT-01**: Fix deprecated browser-test connection management.
  - Finish when: Use the supported connection context; verify real Chrome startup, evaluation, close and initialization-failure cleanup, with deprecation warnings treated as errors and no warning suppression.
  - Verified: Context-managed CDP socket and setup-failure cleanup; tests/test_browser_navigation.py plus43 actual Chrome/Godot checks passed with deprecation warnings as errors; Ruff/format checked. Red/green logs kept outside GitHub. Full frozen source suite now1768passed with zero warnings.
- [ ] **UPSTREAM-01**: Connect the separately installed evaluator plugin.
  - Finish when: Discover the evaluator entry point and implement all seven methods through the saved-run workflow. Preserve every imported capability, CLI and tool; resolve the shared evalkit namespace without overwriting files.
- [x] **UPSTREAM-02**: Adopt compatible versioned report formats.
  - Finish when: Validate report, physics, curve and page-data versions; keep supported saved results readable and reject unsupported formats safely. Test all producers and consumers.
  - Verified: e6e008d3eaffed39c621c3a27424ed8577fb33ed: 2019 checkout + 1861 own-installed-sdist tests passed, 0 failed, 0 warnings, synthetic inputs only (33/13 skips, each a private or external asset gate; 0 tests removed, 73 added). Every writer stamps the upstream ids and versions ([document versions](VERSIONS.md)); `evalkit` readers, tools, the results server, Apply and the page check them. Unstamped legacy results give identical tables, pages and exports. Newer, foreign and malformed stamps are refused with both versions named, without a traceback and before writing. Python and `schema_core.js` agree on every generated case. Actual Chrome: refusal on every route, legacy page equal to current, Apply refused by the server and by the page. Fresh wheel-only, evaluation-core and extracted-source installs; all 21 hosted CI jobs 49261861140 (the macOS installed-evaluator job was rerun after its first attempt never received a runner). The plugin's `schemas()` listing waits for UPSTREAM-01. Real-data and manual Linux/Windows acceptance were not repeated for this item.
- [ ] **UPSTREAM-03**: Support suggested limits and explicit reader adoption.
  - Finish when: Validate suggestions and explicit adoption; preserve values, units, source and basis through configuration, identity/cache, scoring, Apply, page data and every settings export.
- [ ] **UPSTREAM-04**: Complete failure feedback and neutral fall display.
  - Finish when: Match Python/browser first crossing, worst value, time, physics verdicts, visual marks and exports. Show neutral fall state until a reader selects a rule; retain existing fall configurations.
- [ ] **UPSTREAM-05**: Reconcile upstream regressions and qualify the combined runtime.
  - Finish when: Retain original regressions, reconcile the new upstream tests, rebuild the combined runtime and verify installed wheel/source, synthetic and real browser/native workflows plus hosted platforms.

## Resume rules

- Complete one behavior, run its regressions and relevant broader checks, then update its checkbox and evidence. Partial slices stay unchecked.
- Preserve every existing evaluator/InteractionBench capability and regression. Do not weaken assertions, hide controls or replace implementation with documentation.
- Items needing definitions, assets or real platform/filesystem evidence stay unchecked with the exact dependency recorded.
- Use the isolated review branch. Do not merge main or YAHMP. Keep private inputs and internal QA notes outside GitHub.
- Rebuild and test final installed artifacts before release; earlier passing checkpoints do not qualify later changes.
