# NOT READY TO MERGE INTO MAIN

Branch: `codex/integrated-evaluation-results`
Base: `main` at `c5a12faf6160fb44ef0d88616393bd0aacd69777`
Status: work-in-progress review snapshot. Publishing this branch does not approve a merge or release.

## Current working tree

The evaluator and four-tab UI are integrated into InteractionBench. The local update imports
`papaya830/evaluation-metrics` `v1.handoff` at `cb234b908e4677ad204c33e7db40420b3a6b2fc8`:
186 mapped files, 19 commands and 12 tools. It adds threshold basis/origin, selectable fall rules,
success details, wrist/palm metadata and the neutral 3D measurement line.

The update also implements per-run scoring definitions and exports, set-specific Library refresh
and saved custom types, automatic discovery of terminal-launched runs, strict mixed-rate coverage
and exact native-frame seeks, canonical Windows JSON output and browser navigation synchronization.

This is a **work-in-progress review branch under verification**. A push updates that review
branch only. Nothing is merged into main.

## Verification and remaining work

- Ruff and formatting pass; mypy passes on 70 sources.
- 14,374 synthetic numeric/Boolean values match the new upstream oracle.
- Targeted real HTTP and Chrome checks cover Library persistence, custom fall-rule Apply,
  retained/heterogeneous scoring exports, external-run discovery with preserved drafts/panes,
  3D measurements and a real downloaded 30/25 fps flagged-frame CSV.
- The latest complete local checkpoint passed 1,823 checkout tests and 1,665 extracted-source
  tests, including real Godot/Chrome checks. Later Windows data-redaction and test-fixture
  follow-ups have targeted coverage; their final full-suite/installed verification remains pending.
- All 51 original external native/browser checks passed using real handshake and hug references
  and eight newly evaluated GMR/Omni × PD/YAHMP outcomes. No stable interaction is qualified.
- Four fresh installed handshake trials matched upstream on 17,362 report numeric/Boolean
  values and 223,792 FK/array values. Automated real native live-to-replay passed again.
- Manual Chrome Guest checks covered four hug panes, synchronized playback/pause, rule C Apply,
  corrected fall-rule summary and Reset. A real 23-file ZIP passed CRC/readability checks;
  its six full-report records matched 22,242 numeric/Boolean values from their own applied runs.
- Hosted native Godot, installed evaluator, browser and minimal-extra jobs pass on their
  configured platforms. The Mac and Windows wheel suites still fail: many checks require
  MuJoCo thumbnail rendering unavailable on those hosted runners; additional Windows path,
  shell-fixture and concurrent-removal failures need final resolution/verification. Tests have
  not been excluded or relaxed to report a pass. See the branch's latest Actions run.
- The Windows native handoff test now passes with nonblocking output capture. Its 20-second
  connection requirement has not been relaxed.
- Final package, minimal-extra, privacy/inventory, full-suite and hosted CI acceptance is
  incomplete. This branch remains **not ready to merge**.
- Manual native Godot UI acceptance remains blocked by the computer-use app selection failure.
  Automated native live-to-replay checks do not substitute for that manual check.

All 19 command and 12 tool interfaces were exercised on an earlier imported-handoff artifact;
later changes do not constitute a fresh execution of every tool. Successful execution does not
establish successful interaction or controller support for arbitrary motions.

## What a fresh clone can run

Install core and the needed optional extras using the repository's installation and [evaluation guide](../evaluation.md). Synthetic fixtures and asset-free regression tests are included. Real trials require separately supplied motions/import receipts, compatible robot models, controller policies and their plugins; these private inputs and local QA outputs are not included in this branch.

Browser 3D replay additionally needs a viewer runtime built with Godot 4.4.1 and its web export template. Native viewing needs Godot. A wheel is an installation/test artifact; no wheel or package-registry release is published by this branch push.

The evaluated workflow currently requires two compatible actors and the supported human reference representation. A single-actor OMOMO run can be simulated/saved and listed, but is not supported by this evaluator; a standalone browser replay entry independent of evaluation has not been implemented. Object manipulation success is not measured. Other embodiments or input formats can require adapters and profiles, not just configuration changes.

This branch is separate from the motion-importer/YAHMP work. That work is not included by publishing this snapshot. Do not merge this branch into `main` until the required work and review are complete.
