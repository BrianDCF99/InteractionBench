# Document versions

The evaluator's four kinds of output data each carry their own schema and version. They are written as the first two keys, `schema` and `schema_version`:

| Data | Where it is stamped | Current schema |
| --- | --- | --- |
| Report | every record of `report.json` | `interaction-eval.report.v1` |
| Physics | each block of a record's `result.physics_ib` | `interaction-eval.physics-ib.v1` |
| Curves | `gap_curves.json`, and every combined curve document a page or Apply builds | `interaction-eval.gap-curves.v1` |
| Page data | the data a results page embeds (`data.js`) and each Apply answer | `interaction-eval.page-data.v1` |

These identifiers and versions are the upstream evaluator's (`papaya830/evaluation-metrics` `71e1f42`, `873e6fa`). Rules files keep their own `rules_version: 1`.

- **Writers stamp the current version:**
  - `evalkit report` and `interactionbench evaluate`
  - Apply
  - `evalkit-tool export-gap-curves`
  - the page builders
  - the results server
- **Readers check the version before using the data:**
  - `evalkit summary`, `export-long`, `export-summary` and `export-site`
  - the plot tools, the page builders and the curve export
  - the results server, for saved evaluations and for Apply job outputs
  - the page, for its own data when it loads and for each Apply answer
- **Data without either key** was written before versions existed and is read as before. Saved evaluations do not need to be computed again; both kinds give the same tables, exports and pages.
- **Refused data:** another schema, a stamp with only one of the two keys, a malformed version, or a version newer than this evaluator reads. The message names the data and both versions, for example `report.json: report data is schema version 2; this evaluator reads up to version 1`.
  - Commands and tools exit with that message, without a traceback. `evalkit summary`, `export-long`, `export-summary` and `export-site`, the page builders and the curve export refuse before they write anything.
  - The results server leaves that evaluation out of the set, gives the reason, and shows the others.
  - A page shows the reason instead of any result, on every tab.
  - Apply fails with the reason and applies nothing.
- **When a version changes:** only when a key is renamed or removed. Added keys keep the version. Exports that add keys keep each record's own stamp, so a legacy record stays legacy. These exports are the page's **Full results (report.json)** with `passing_targets` and `evalkit summary --targets-report`.

The separately installed evaluator plugin's `schemas()` listing is not integrated ([implementation checklist](IMPLEMENTATION_CHECKLIST.md), UPSTREAM-01).
