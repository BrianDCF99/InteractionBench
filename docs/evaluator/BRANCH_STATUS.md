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
- The latest complete local checkpoint passed 1,839 checkout tests and 1,681 extracted-source
  tests against its own wheel, including real Godot/Chrome checks. A forced CPU-rendering run
  passed all 1,792 asset-free tests. No selected tests skipped. The subsequent concurrent-output
  deletion fix is included in this checkpoint. Later refresh/diagnostic changes have focused
  Chrome and regression coverage; their full reruns remain pending.
- All 51 original external native/browser checks passed using real handshake and hug references
  and eight newly evaluated GMR/Omni × PD/YAHMP outcomes. No stable interaction is qualified.
- Four fresh installed handshake trials matched upstream on 17,362 report numeric/Boolean
  values and 223,792 FK/array values. Automated real native live-to-replay passed again.
- Manual Chrome Guest checks covered four hug panes, synchronized playback/pause, rule C Apply,
  corrected fall-rule summary and Reset. A real 23-file ZIP passed CRC/readability checks;
  its six full-report records matched 22,242 numeric/Boolean values from their own applied runs.
- A CPU fallback now renders actual MuJoCo primitives and compiled mesh geometry when an
  OpenGL driver is unavailable. OpenGL remains preferred. The fallback uses flat RGB lighting;
  textures, transparency, reflections and cast shadows are not reproduced. A real G1 evaluation
  produced all 132 human and robot frames in 476 seconds with immutable saved inputs.
- Hosted native Godot, installed evaluator, browser, minimal-extra, Linux wheel/source and
  both Mac wheel jobs pass at the latest checkpoint. Mac Python 3.13 exposed one race between
  containment checks and hashing while an owner removes a run; this is now fixed with a
  deterministic regression and hosted confirmation. A Windows test's large JSON argument now
  travels through stdin with unchanged data and assertions. Windows full acceptance is pending:
  Python 3.13 reproduced the existing 20-second scenario-validation timeout. Local worker-stack
  diagnostics were added to locate the block. Profiling then found repeated filesystem root
  resolution during report redaction: the same local four-run page profile dropped from 14.8 to
  1.13 seconds after resolving roots once per document. Four real reports redact byte-for-byte
  identically, and roots are resolved again for each new document. The Windows timeout still
  needs hosted confirmation; its limit has not changed. Tests have
  not been excluded or relaxed to report a pass. See the latest Actions run.
- Automatic discovery now reuses initial page-load normalization for the actual set's methods,
  physics modes and library. It retains a pane's evaluation identity across catalogue key/name
  changes and refreshes the footer/banner. The previous behavior could restore generic registry
  options or leave a stale physics key. Actual Chrome regressions and a manual real four-run to
  one-run server reconfiguration cover the correction.
- Standalone CSV, JSON and PNG files were saved through native Chrome Guest. The JSON matched
  7,200 numeric/Boolean values from its own saved report; the chart's full title and source label
  were visually checked. These supplement the earlier ZIP-member checks.
- The Windows native handoff test now passes with nonblocking output capture. Its 20-second
  connection requirement has not been relaxed.
- Final package, minimal-extra, privacy/inventory, full-suite and hosted CI acceptance is
  incomplete. This branch remains **not ready to merge**.
- Manual native Godot acceptance passed using an isolated copy of the official app: a real
  PD trial switched from live viewing to its 942-frame saved replay with the nested scene intact.
  Pause, seek, stop at the end and Loop were exercised through the visible controls.

All 19 command and 12 tool interfaces were exercised on an earlier imported-handoff artifact;
later changes do not constitute a fresh execution of every tool. Successful execution does not
establish successful interaction or controller support for arbitrary motions.

## What a fresh clone can run

Install core and the needed optional extras using the repository's installation and [evaluation guide](../evaluation.md). Synthetic fixtures and asset-free regression tests are included. Real trials require separately supplied motions/import receipts, compatible robot models, controller policies and their plugins; these private inputs and local QA outputs are not included in this branch.

Browser 3D replay additionally needs a viewer runtime built with Godot 4.4.1 and its web export template. Native viewing needs Godot. A wheel is an installation/test artifact; no wheel or package-registry release is published by this branch push.

The evaluated workflow currently requires two compatible actors and the supported human reference representation. A single-actor OMOMO run can be simulated/saved and listed, but is not supported by this evaluator; a standalone browser replay entry independent of evaluation has not been implemented. Object manipulation success is not measured. Other embodiments or input formats can require adapters and profiles, not just configuration changes.

This branch is separate from the motion-importer/YAHMP work. That work is not included by publishing this snapshot. Do not merge this branch into `main` until the required work and review are complete.
