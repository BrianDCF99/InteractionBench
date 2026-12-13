# Using the results website

1. **Compare results:** open an evaluation set.
2. **Viewer:** choose runs, play or scrub, then inspect a metric.
3. **Rules:** edit scoring and press **Apply to clip** to recompute it.
4. **Results:** inspect charts and choose **Export**.

A circled **!** explains the nearby component. Hover, focus it with the keyboard, or click. Escape or **Close help** dismisses it. **All runs** returns to the catalogue. Use **Files and reports** for saved downloads; **More tools** opens the static results site, Overview and scenario builder.

Execution **completed** means the trial finished. It does not mean the interaction succeeded. Unavailable features and provisional measurements remain labelled.

## Start the server

From your InteractionBench checkout, with its environment activated:

```sh
python -m pip install -e '.[evaluation-web]'
interactionbench results --runs YOUR_RUNS_FOLDER --port 8793 --open
```

Open **http://127.0.0.1:8793/** if the browser does not open. Add `--runs` again for another folder. Add `--evaluation-config YOUR_CONFIG.json` to enable evaluation from the website. For real 3D replay, also pass `--web-viewer YOUR_BUILT_RUNTIME`; see [the evaluation guide](../evaluation.md). Saved rendered frames can be viewed without that runtime.

Restart the server after updating its installed code, then reload the browser. New terminal-launched evaluations are discovered while the page is open. A fresh clone must obtain its own motions, models and controller assets; those private/licensed inputs and built Godot runtime are not bundled.

This branch is still [not ready to merge](BRANCH_STATUS.md). [Unfinished functionality](OPEN_WORK.md) remains open.
