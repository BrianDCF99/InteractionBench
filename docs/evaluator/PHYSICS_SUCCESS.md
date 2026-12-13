# Interaction success on physics runs

The evaluator applies the existing scenario criteria to the recorded robot positions. It uses the same fixed reference height ratio as the kinematic evaluation; it does not estimate height from a fallen pose.

| State | Meaning |
| --- | --- |
| Available | Every human interaction-window frame has an observed physics sample. Each criterion has a Boolean result. |
| Partial | Some window frames are missing. The full-window verdict is `null`, with observed-only results labelled separately. |
| Not available | There is no human interaction window to score. |
| Not applicable | The scenario defines no success task. |

For a share rule, the full window remains the denominator. Missing samples are never filled or silently removed. Reports retain full, observed and missing counts.

Success is separate from the fall verdict. Measurements after a fall remain included and labelled; passing a distance criterion does not establish a fall-free interaction.

The physics cards show the criterion results. Physics CSV exports use `1`/`0` for measured Boolean results and an empty value with a reason for unknown results. The full JSON report keeps all definitions and coverage fields. Older saved unavailable blocks remain readable; re-evaluate them to compute the new results.

Implementation checkpoint `86fcb79` passed the complete checkout and installed-source suites, hosted Mac/Linux/Windows checks and four fresh real G1 trials with independent metric comparisons. [The checklist](IMPLEMENTATION_CHECKLIST.md) records the evidence and remaining work. This does not qualify arbitrary controllers, models or motions, or calibrate scientific thresholds.
