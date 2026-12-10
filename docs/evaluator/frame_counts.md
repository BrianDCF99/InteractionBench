# Frame counts of clip 377 (checked 2026-12-03)

The runs of one clip do not have the same number of frames.

| run | frames | rate | interaction window [start, end) | where it comes from (VERIFIED) |
|---|---|---|---|---|
| human reference | 142 | 29.97 fps | – | the gap curve (`tools/export_gap_curves.py`) has 142 human values |
| GMR | 141 | 29.97 fps | [68, 141): 2.27 to 4.70 s, 73 frames | imported run, 282 frames at 59.94 fps (`runs_fixed/377/g1/gmr/meta.json`); evalkit keeps every 2nd frame |
| OmniRetarget | 142 | 30.0 fps | [68, 142): 2.27 to 4.73 s, 74 frames | produced at 30.0 fps, 142 frames (`runs_fixed/377/g1/omni/meta.json`) |

So "141" is right for GMR and "142" is right for OmniRetarget and the human. `configs/clips.yaml` used to say 142 for the whole clip.
`report.json` stores each run's own `meta.n_frames`, `meta.fps` and `scenario.windows`; the report header shown by `evalkit summary` is the first run's (GMR).

What the web page does about it
- `evalkit/page_data.py` copies each run's own frame count, rate and window into the page data (`run_frames`).
- The Viewer's timeline covers the longest shown run ("of 142 frames" when GMR and OmniRetarget are both shown) and says each viewer's own window.
- Flagged frames and the worst frame use the picked viewer's own window. Before this, they used the first viewer's, which left OmniRetarget's last frame (141) out of its search. On clip 377 the result did not change (its gap at frame 141 is 15 cm, below the 30 cm line), so only the text and the timeline length changed.
- Times use each run's own rate where a run is named (the flagged-frames CSV); the shared timeline shows time at the first run's rate (29.97 fps), which is 0.1% off for OmniRetarget.

Not decided here: whether the GMR run should be re-exported with 284 frames so all runs match, and how "frame t of the robot vs frame t of the human" should be aligned when the counts differ (the gap-curve exporter assumes frame 0 aligns).
