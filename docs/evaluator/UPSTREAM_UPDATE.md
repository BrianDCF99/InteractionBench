# New evaluator release compared with this integration

Reviewed `papaya830/evaluation-metrics` **v1.plugin / v0.1.0-rc1**, commit `9ec697b`, against imported `v1.handoff`, `cb234b9`: **14 commits**. Rechecked on 2026-12-13: every upstream branch is contained in `9ec697b`; there are no newer commits.

| New work in papaya830/evaluation-metrics | BrianDCF99/InteractionBench |
| --- | --- |
| Packaged configs, tools and pages | Already implemented independently. |
| Separately installed evaluator plugin with seven API methods | Not integrated. Our saved-run workflow calls the imported evaluator. |
| Version stamps for reports, physics, curves and page data | Adopted with the same identifiers and versions ([document versions](VERSIONS.md)). Every writer stamps them; every reader in Python and in the page checks them. Legacy unstamped data is read as before, and newer or foreign data is refused with the versions named. The plugin's `schemas()` listing waits for the plugin (UPSTREAM-01). |
| Suggested limits, explicit adoption and provenance | Missing. The Apply key list still needs suggested_limits support throughout scoring and exports. |
| First limit crossing, failure feedback, matching physics verdicts and exports | `evalkit summary --curves` and `--targets-report` now match the page for share-of-window targets, worst frames and hard limits. First-crossing fields, physics-run limit verdicts, fail banners/marks and the matching exports are not imported (UPSTREAM-04). |
| Neutral fall display until the reader chooses a rule | Different presentation; needs reconciliation with our existing A/C/custom rule workflow. |
| New plugin, schema, feedback and installation tests | Not imported into this integration's regression suite. |

The latest upstream viewer.patch and our current runtime.patch both apply in sequence to a disposable viewer project. The reported hunk conflict did not reproduce. This patch check alone does not qualify an updated runtime build.

Both packages currently supply the `evalkit` Python namespace. Adopting the external package needs a controlled migration, preserving saved inputs, scenes, partial-run coverage, profiles, normalization, caching, Apply and exports. Installing both distributions together is not that migration. A private wheel build does not publish a wheel.

The previous [open-work list](OPEN_WORK.md) remains open. The new release does not complete the missing scientific metrics, prototype controls, live browser connection or platform qualification listed there. Licensing/NOTICE confirmation was reported as pending in the developer's message; this review does not establish clearance.
