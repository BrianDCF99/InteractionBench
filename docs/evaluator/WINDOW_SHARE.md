# Share of the interaction window

In **Rules → How long it holds**, choose **At least a share of the window**, set the percentage and distance, then press **Apply**. Export keeps these values and the resulting frame counts.

This is a reader-defined rule, not a calibrated scientific default. Existing scenarios keep their previous rule until this mode is selected.

```yaml
success:
  type: distance_share
  dist_m: 0.25
  share_of_window: 0.7
  pairs: any
  agents: any
```

- `0.7` means 70% of the human contact-window frames, across all windows. Frames need not be consecutive.
- A frame qualifies when the selected pair/agent distances are strictly below `dist_m`. `any` and `all` are applied per frame.
- The required count rounds up. For example, 70% of 21 frames requires 15 qualifying frames. Decimal fractions are counted without floating-point rounding drift.
- Missing distances remain in the denominator and do not qualify. An empty window cannot succeed.
- `distance_share` and consecutive `min_frames` are separate modes. A share scenario containing `min_frames` is rejected.
- The full report records the requested fraction, observed fraction, required count, actual count and window size. Those values also reach page data and exported scenario settings.

## Passing targets on a measured metric

A rules file can separately ask that a metric meets its target for a percentage of its native-frame window. Here `share_of_window.value` is a percentage, and `at_most` includes values equal to the target (`at_least` does too). This differs from the scenario success rule's strict distance comparison and fractional setting above.

```yaml
rules_version: 1
interaction_type: handshake
rules:
  - id: gap
    metric: hand_gap_wrist_rr_handshake
    must_be: at_most
    value: {value: 25, unit: cm, source: guess}
    share_of_window: {value: 70, unit: percent, source: guess}
```

Import this file in Rules, or use it with the evaluation's own files:

```sh
evalkit summary report.json --rules rules.yaml --curves gap_curves.json
evalkit summary report.json --rules rules.yaml --curves gap_curves.json \
    --targets-report report_with_targets.json
```

`--targets-report` writes a new file holding the report records, each with the added key `passing_targets`. These are the same values as the page's **Full results (report.json)** download for that evaluation. The command never overwrites a file and never changes its inputs.

- Give one curve document per clip: `--curves a.json b.json` or repeat `--curves`. Duplicate documents for the same clip are rejected.
- The share counts frames of the run's complete stored window. A missing, malformed or incomplete curve stays **not evaluated**, with no value or worst frame; no samples are filled in or clipped.
- The percentage is compared as the decimal written in the file: 2 of 3 frames do not meet `66.66666666666667`, and 1 of 1,000 frames meets `0.1`.
- A hard limit fails when the worst window frame is past it, overriding the passing percentage. Without a valid curve, a whole-clip target's hard limit is checked on its whole-clip value.
- Exports include the requested share and `value_unit`: `percent` for a share, or the metric's unit when a hard-limit failure reports a distance. The terminal summary labels them the same way, for example `met (75% of window)` and `fails (100 cm at frame 3; hard limit 80 cm)`.
- The Viewer summary and the **Metrics summary (CSV)** show the whole line, for example `at most 20 cm, for at least 70% of the window; fails past 30 cm`. A line that cannot be evaluated is marked **not evaluated**, with its reason, rather than "no line".

The complete integration remains unfinished. [The implementation checklist](IMPLEMENTATION_CHECKLIST.md) tracks verification and the other open work.
