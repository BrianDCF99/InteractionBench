# NOT READY TO MERGE INTO MAIN

Review branch: `codex/integrated-evaluation-results`

Base: `main` at `c5a12faf6160fb44ef0d88616393bd0aacd69777`

This is the evaluator/results integration review branch. It has not been merged into main or the separate YAHMP/importer work. No release or public wheel has been published. A wheel here is a local installation and verification artifact.

**All-functionality acceptance remains open.** The [open work list](OPEN_WORK.md) includes unfinished metrics, controls, storage support and verification. Inherited prototypes are unfinished work, not completed features. Earlier passing test counts establish only the tested paths.

## What is implemented

- `papaya830/evaluation-metrics` `v1.handoff` at `cb234b908e4677ad204c33e7db40420b3a6b2fc8`: all 186 mapped files' implemented capabilities, 19 commands, 12 tools and the original regression tests.
- Evaluation after a trial finishes, versioned saved results, native live-to-replay, a run catalogue and the Library, Rules, Viewer and Results pages.
- Real saved-run browser replay with model meshes and scene assets, shared timing, editable scoring rules, comparisons and CSV/JSON/PNG/ZIP exports.
- Portable installed resources, optional extras, safe file discovery, per-run scoring/provenance, mixed-rate coverage and refreshed run discovery that retains drafts and viewer selections.

The [capability map](capabilities.md) lists the imported functions, commands, tools, controls and regression coverage. The [evaluation guide](../evaluation.md) explains installation and running it.

## Verification

Validation includes Linux/macOS/Windows CI, wheel and extracted-source installs, minimal extras, real GMR/Omni × PD/YAHMP handshake and hug data, numeric parity, manual native/browser controls and actual downloaded exports. The test extra includes Playwright for the original evaluator's browser regressions; it uses the configured Chrome executable.

See the [distribution workflow](https://github.com/BrianDCF99/InteractionBench/actions/workflows/verify.yml) for exact commits and hosted results. The implementation checkpoint `d9572fb` passed all 21 hosted jobs and all 1,893 checkout tests with the external assets and Docker enabled. Full installed-source testing then identified a missing browser-test dependency, which is now declared and checked during wheel CI.

Private motions, models, policies and QA reports are kept outside GitHub.

## Limits and review before merge

The evaluator still requires two compatible actors and a supported human reference. Other models/input formats may need adapters and profiles. The single-actor OMOMO browser-replay idea remains deferred.

Scientific definitions and thresholds retain the upstream's provisional status. The six generic metric prototypes and inherited UI prototypes are listed explicitly in the capability map. Successful execution does not establish successful interaction or a controller that handles arbitrary motions. Object manipulation success is not measured.

The CPU replay fallback is validated on rigid G1 geometry and supported primitives/meshes. It uses flat RGB lighting without textures, alpha blending, reflections or cast shadows. OpenGL remains preferred.

A fresh clone can run the included synthetic examples/tests after installing the needed extras. Real trials need separately obtained motion/model/policy assets and plugins. Browser 3D needs Godot 4.4.1 and its web template; native viewing needs Godot. Review the implementation and scientific limits before merging. Keep this branch separate from main until that review is complete.

## Results interface update

The run catalogue and evaluation workspace now use labelled circled help, shorter explanations, contextual navigation, per-run replay links and collapsed file/scoring previews. The interface keeps missing-data states, failures, scientific caveats and unfinished controls visible. Long run labels, phone layouts, dark-mode form contrast and rejected-evaluation recovery have dedicated regressions. [Short website guide](UI_GUIDE.md).

The newer upstream `v1.plugin` release is reviewed separately in [the comparison](UPSTREAM_UPDATE.md). Its [document versions](VERSIONS.md) are adopted. Its external plugin API, suggested-limit adoption and fuller feedback have not been migrated into this branch. Neither change completes those tasks or the earlier open-work list.
