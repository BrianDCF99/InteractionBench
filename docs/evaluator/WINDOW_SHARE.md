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

Import this file in Rules, or use it with exported curves:

```sh
evalkit summary report.json --rules rules.yaml --curves gap_curves.json
```

Repeat `--curves` for different clips. Duplicate documents for the same clip are rejected. A missing, malformed or incomplete window stays **not evaluated**; no samples are filled in. A hard-limit breach overrides the passing percentage. Downloaded full reports include the requested share and `value_unit`, distinguishing a percentage from a failing value in the metric's units.

The complete integration remains unfinished. [The implementation checklist](IMPLEMENTATION_CHECKLIST.md) tracks verification and the other open work.
