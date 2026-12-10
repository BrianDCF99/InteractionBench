# NOT READY TO MERGE INTO MAIN

Branch: `codex/integrated-evaluation-results`
Base: `main` at `c5a12faf6160fb44ef0d88616393bd0aacd69777`
Status: work-in-progress review snapshot. Publishing this branch does not approve a merge or release.

## Implemented in this snapshot

- Evaluator code, configurations, tools and website resources included in the InteractionBench package.
- Evaluation of finalized outcomes, including `run --evaluate`.
- Local saved-run catalogue and the evaluator's Library, Rules, Viewer and Results pages.
- Native live-to-saved-replay handoff and a reusable browser replay runtime with saved scenes/assets.
- Original evaluator commands, legacy adapters and regression coverage from the imported revision.

## Required before merge

- Correct Results settings exports: a kept custom scenario can export packaged defaults, and an unapplied Rules draft can replace the scored settings.
- Correct the end-of-coverage boundary for recordings with different frame rates; a last value can remain current briefly after its recording ends.
- Keep actual source clips and custom evaluated types when Library refreshes or saves types; the refresh currently restores demo catalogue entries.
- Discover terminal-launched completed trials automatically in the open catalogue. Manual Refresh/reload works; automatic refresh currently follows only server-submitted evaluation jobs.
- Incorporate and reconcile the newer evaluator `v1.handoff` work. This snapshot imports `papaya830/evaluation-metrics` at `e7c8c2c63f65c5235831c17cc8cbf770af298421`, not the newer handoff at `cb234b908e4677ad204c33e7db40420b3a6b2fc8`. Pending additions include threshold basis/origin, selectable fall rules, success details, wrist/palm measurement metadata, the 3D measurement line and the additional regression tests. Existing integration fixes must be preserved.
- Repeat final tests on the corrected source, finish manual browser/Rules/export/other-page checks and verify hosted macOS/Linux/Windows CI.
- Complete manual native Godot UI acceptance. Automated native checks passed; they do not substitute for manual UI verification.

## Verification of the current code checkpoint

On macOS, before this documentation-only publication change:

| Check | Result |
| --- | --- |
| Complete checkout suite | 1,612 passed; 25 external-asset/Docker cases deselected; 12 CDP deprecation warnings |
| Extracted source archive, installed own wheel | 1,454 passed; 5 external-asset/Docker cases deselected; 12 CDP deprecation warnings |
| Ruff, formatting, fresh mypy | Passed; mypy checked 68 source files |
| Original imported coverage | All 167 mapped files, 408 original test functions and 1,263 assertions retained |
| Installed interfaces | All 19 evaluator commands and 12 tool interfaces exercised; core-only and minimal page/video installs checked |
| Numeric parity with imported evaluator | 14,008 synthetic and 16,868 real report numeric/Boolean values plus 223,792 FK/NPZ values matched at 1e-12 |
| Real prepared-reference trials | Four GMR/Omni × PD/YAHMP runs completed; this does not establish interaction success |
| Native/browser replay | Automated real native live-to-replay and synthetic Godot/Chrome checks passed; bounded manual browser replay/scene/download checks performed |
| Actual downloaded bundle | ZIP CRC, CSV values, selected evaluation identities, full report values and six PNGs checked |

Passing these checks does not resolve the known bugs above. Final acceptance remains incomplete. The new `v1.handoff` comparison was read-only; its features are not claimed as imported or fully tested here.

## What a fresh clone can run

Install core and the needed optional extras using the repository's installation and [evaluation guide](../evaluation.md). Synthetic fixtures and asset-free regression tests are included. Real trials require separately supplied motions/import receipts, compatible robot models, controller policies and their plugins; these private inputs and local QA outputs are not included in this branch.

Browser 3D replay additionally needs a viewer runtime built with Godot 4.4.1 and its web export template. Native viewing needs Godot. A wheel is an installation/test artifact; no wheel or package-registry release is published by this branch push.

The evaluated workflow currently requires two compatible actors and the supported human reference representation. A single-actor OMOMO run can be simulated/saved and listed, but is not supported by this evaluator; a standalone browser replay entry independent of evaluation has not been implemented. Object manipulation success is not measured. Other embodiments or input formats can require adapters and profiles, not just configuration changes.

This branch is separate from the motion-importer/YAHMP work. That work is not included by publishing this snapshot. Do not merge this branch into `main` until the required work and review are complete.
