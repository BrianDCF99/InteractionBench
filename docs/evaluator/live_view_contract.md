# Live view contract (DRAFT, nothing implemented)

Status: the web view's **Live view** tab is marked *not connected*. No adapter exists and nothing is sent. This file says what the
web view would send to Brian's viewer and what it would need back, so both sides can agree before anyone writes code.

## What the viewer reads (REPORTED by Brian)
- A recording is `run.sqlite3` plus `reference.json`.
- Time is in **nanoseconds**.
- `body_poses` rows are `[x, y, z, qw, qx, qy, qz]`, **Z-up, metres**.

## What the web view would send
One request per "open in live viewer" click, computed from the contact window that `check-scenarios` finds on the human:

```json
{ "clip_id": "377", "start_ns": 2266666667, "end_ns": 4733333333 }
```

- `clip_id`: the InterHuman clip id (string), as in `configs/clips.yaml`.
- `start_ns`, `end_ns`: first frame of the window and the exclusive end, converted with `ns = round(frame / fps * 1e9)`
  (fps = the clip's fps; 30 for the converted clips). Clips with several windows (dance 2367) would send one request per window, or the
  user picks one. Clips with no window (reach) send nothing.
- Optional later: `methods` (`["gmr","omni"]`) and `stage` (`kinematic` or `pd_pinned_root`) to choose which recording to show.

## What the web view would need back
1. **Accept or reject**, with a reason (unknown clip id, no recording for that clip).
2. **A way to show the result**: either the viewer opens itself at `start_ns` and loops to `end_ns`, or it returns a URL the tab can embed.
3. **Clip time to recording time.** Open question: does recording time 0 equal clip frame 0? If the recording has an offset or a different
   rate, the viewer must return it (`recording_t0_ns`, `rate`) or the request must carry it. Without this the window can be off.
4. **Which recordings exist** per clip (and per method/stage), so the overview can show them like it shows videos today.
5. Which **frame rate** the recording was sampled at (the evaluation clips are about 30 fps; PD runs may differ).

## Not covered / unverified
- Nothing here was tested against the viewer; the recording format is as Brian described it, not checked against files.
- No transport is chosen (local HTTP, file hand-off, CLI). Any server must bind to 127.0.0.1.
- The evaluation data is not converted to `run.sqlite3`; that adapter does not exist.
