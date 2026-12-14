# Open functionality work

**This integration is not feature complete. Passing regression suites does not complete the items below.**

Use [the active implementation checklist](IMPLEMENTATION_CHECKLIST.md) for current completion states and verification. The table below preserves the original functionality-audit scope.

These items remain open whether they originated in InteractionBench, the evaluator, or the integration. Describing an unavailable feature, retaining a placeholder, or testing that a button is disabled does not implement that feature. The capability map records existing behavior; this list records unfinished work.

## Verified since this audit

- **MAINT-01:** browser test connections use supported context management, including setup-failure cleanup. Real Chrome/Godot and full-suite checks passed without suppressing warnings.
- **SCORE-01:** configured interaction criteria now run on observed physics positions with fixed reference normalization. Fallen poses work; incomplete windows keep unknown full verdicts. Checkpoint `86fcb79` passed 1,956 checkout and 1,778 installed-source tests, all 21 hosted CI jobs, four fresh real G1 trials and 96 independent success comparisons. Scientific definition/calibration work remains open.
- **RULE-01:** the share-of-window success rule and share-of-window passing targets are saved, scored and exported. Python (`evalkit summary --curves`, `--targets-report`) and the page give identical passing targets from the same stored curve; a missing or incomplete curve stays not evaluated. Verified with synthetic inputs, actual Chrome downloads, installed artifacts and hosted CI; real-data and manual Linux/Windows acceptance were not repeated for this item.
- **UPSTREAM-02:** report records, physics blocks, curves and page data carry the upstream schema ids and versions. Every reader, including the page, reads unstamped legacy results as before and refuses another schema or a newer version with both versions named ([document versions](VERSIONS.md)). Checkpoint `e6e008d` passed the checkout, installed-source, Chrome and hosted CI checks.

The table below preserves the original audit scope. Use the active checklist for the current state of each item.

| ID | Unfinished behavior | Required before closing |
| --- | --- | --- |
| METRIC-01 | Generic `evalkit report` does not dispatch physics metrics even for a `physics_output` clip. MPJPE and local position error have separate working functions and InteractionBench physics output, but their generic registry entries remain `not_implemented`. | Define reference/output pairing in the reporting interface, connect each supported physics metric, and verify report, summary, selection and export results against independent calculations. Preserve pinned-root guards. |
| METRIC-02 | Contact-force symmetry has no implemented definition when robot contact exists. | Establish the measured quantity and contact grouping, implement it, and test asymmetric and symmetric contact cases. A no-contact reason is not an implementation. |
| METRIC-03 | Contact-force profile comparison is missing. | Provide a compatible human force reference and an agreed comparison definition, then implement and test it. |
| METRIC-04 | Terrain adaptation is missing. | Define the terrain-aware reference, inputs and score, implement the metric, and test uneven terrain. |
| METRIC-05 | Object displacement error is missing; object manipulation success is not measured. | Provide object identities, observed/reference poses and the task definition, connect simulation/output support, and independently verify the score. |
| METRIC-06 | Local tracking computes the position component only; orientation, velocity and angular-velocity components described by the source are absent. | Establish the complete comparison contract and implement and verify the missing components. |
| SCORE-01 | The physics interaction success block is unavailable because its detector estimates robot height from the current pose, which can fail after a fall. | Use a justified reference/normalization contract for physics outputs and test standing, fallen and partial runs without inventing post-coverage data. |
| RULE-01 | The Rules page's share-of-window choice is not saved or scored. | Add a validated backend rule, connect Apply, reports, flags and every export, and test the window denominator and boundary cases. |
| RULE-02 | Uploaded user metric definitions are matched/exported; arbitrary new metrics are not executed. | Define a safe computation/input contract, implement execution and provenance, and independently verify results. Matching an existing metric is a separate working feature. |
| RULE-03 | The hidden Define page contains unimplemented reference-relative tolerances, overlap depth, additional body pairs, richer hold rules and pending reference/mismatched-pair checks. | Connect each accepted definition to the scenario format, backend computation, validation and export, with meaningful end-to-end tests. |
| RULE-04 | Physics metric selection pills are disabled. Existing physics runs are measured automatically; those controls do not select which physics metrics execute. | Implement and verify selection across computation, display and export, or obtain an explicit product decision changing the supported interface. |
| LIBRARY-01 | Add your own clip is disabled. The Other-source form does not persist a source. | Implement validated source/clip persistence and a usable import/run/evaluation workflow, then verify that the resulting clip can actually be selected and replayed. |
| VIEWER-01 | Independent viewer clocks are not implemented; the synchronization checkbox is fixed on. Standalone policy names and some video slots are examples. | Implement and verify independent playback and actual policy/media data, or obtain an explicit product decision changing the supported interface. A disabled checkbox is not a working toggle. |
| EXPORT-01 | The human metric values export is disabled because the reports do not supply those values. | Compute or provide defined human baseline values and verify downloaded exports against them. |
| BUILDER-01 | The model-drafted scenario slot makes no model call. | Specify a provider/configuration and review/validation workflow, implement it, and test valid and invalid generated scenarios. |
| LIVE-01 | The standalone legacy Overview Live button is unconnected. The results server provides a launch note and saved replay links, not browser control of a live trial. | Define and implement the intended live control/connection workflow and test actual live behavior. Native live viewing already works. |
| SCENARIO-01 | High-five has no scenario; Dance uses placeholder values and no success task. | Supply and implement task definitions and test real positive/negative cases. Merely listing the interaction type is insufficient. |
| SCIENCE-01 | Metric definitions have not been validated against the cited papers' published numbers; several thresholds are guesses and the fall rule is not calibrated. | Complete source-by-source definition review and an independent reference dataset/calibration protocol. Numeric parity with the same implementation does not establish scientific validity. |
| STORAGE-01 | Publishing an import on a filesystem without native atomic no-replace directory rename can fail. The upstream handoff reports this on NFS. | Implement an agreed publication strategy preserving no-overwrite and partial-output guarantees and verify it on an actual affected filesystem. No NFS environment has been qualified here. |
| PLATFORM-01 | Manual interactive UI acceptance has not been performed on Linux or Windows. | Exercise native live-to-replay and browser interactions/downloads on those platforms. Hosted automated CI is separate evidence. |

The single-actor OMOMO browser replay proposal remains separately deferred. It is not implemented or counted as a completed feature. Additional robots, mixed embodiments and arbitrary controller/motion combinations are not qualified by the current two-actor G1 examples; new combinations require their own adapter/model/controller and end-to-end checks.

The CPU fallback has flat RGB rendering rather than texture, transparency, reflection or shadow parity with OpenGL. Full visual parity remains unimplemented; the tested geometry fallback does not complete that work.

## Corrected during the functionality audit

`large_angle.threshold_rad` was advertised as configurable but rejected by the loader and ignored by physics scoring. It now reaches scoring, stored settings and identity, Apply and exported definitions. The default remains 0.5 rad, and older saved threshold snapshots remain readable. Regression coverage is in `tests/test_large_angle_configuration.py`. This correction does not close any other item above.

Evaluations finishing in one second could also be shown in folder-name order, selecting an older result. New timestamps retain microseconds, and equal legacy timestamps use record write time as the tie breaker. `tests/test_evaluation_ordering.py` reproduces the legacy tie deterministically and checks the public catalogue and set snapshot.

The retained `evalkit serve` server also had incorrect HEAD bodies, malformed/duplicate request-length handling, cross-origin mutation acceptance, external static-link exposure and raw private error details. The server now validates those requests, contains files and indexes to its selected site, and returns masked errors with local diagnostic IDs. Original operations remain covered alongside `tests/test_legacy_server_contract.py`; static links to files inside the selected site remain usable.

A native live-scene test failed during the concurrent audit run, and that checkout run hit its existing 1200-second outer limit before final failure details were printed. An isolated diagnostic run passed, which does not close the failure. Full native/run diagnostics and current artifact/CI acceptance remain required; this is open verification work.
