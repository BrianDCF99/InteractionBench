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

The complete integration remains unfinished. [The implementation checklist](IMPLEMENTATION_CHECKLIST.md) tracks physics-success coverage and passing-target parity separately; this rule does not make those items complete.
