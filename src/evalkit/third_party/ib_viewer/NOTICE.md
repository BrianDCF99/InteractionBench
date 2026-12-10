# ib_viewer: InteractionBench's Godot pose viewer, embedded

`LICENSE` is the MIT licence of InteractionBench, Copyright (c) 2026 Brian Del Carpio. The viewer is his code
(`integrations/godot/` at commit c5a12fa); keep this notice with any copy or build of it.

What is here (source only; the built web viewer and all motion data stay out of git, in `site/`):
- `viewer.patch`: our changes to `integrations/godot/viewer.gd`: `--start-frame N`; in the web export the replay and mesh come from
  the package (`res://<name>.json` picked with the URL parameter `?replay=<name>`, default `replay`; optional `?caption=<text>`; `res://g1.bin`); a closer camera that refits to the two robots at every frame until the user zooms; his playback row is hidden; a small JavaScript bridge
  (`window.ibViewer.seek(frame)`, `.play(bool)`, `.currentFrame`, and `postMessage` `ib-ready` / `ib-frame` to the host page).
- `visuals.py`: his mesh exporter with the mesh group as a variable (the GMR G1 uses group 1).
- Build: `tools/ib_demo.py` (the portable launcher; see README "InteractionBench page"), which runs `tools/build_ib_viewer3d.py`; the older single-clip
  `tools/build_viewer3d.py` also works. Both apply `viewer.patch` with the strict Python applier of `tools/ib_godot.py` to a COPY of
  the Godot project (`viewer_source`: the one installed with the package, `interactionbench/godot`; with `--ib-repo`, a checkout's
  `src/interactionbench/godot/`, or `integrations/godot/` in releases before the evaluator integration; no Unix `patch`, and the
  source is never written) and pin Godot 4.4.1 with the single-threaded web template.
