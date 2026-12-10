"""A synthetic trial in a saved static scene, evaluated, for checking scene replays by hand.

    python tests/manual_scene_replay.py WORKDIR

Writes the trial (two small humanoids, a physical crate and a visual scene with one generated GLB
asset and a coloured floor) below WORKDIR, runs and evaluates it, and prints how to look at it:
the native viewer on the evaluated replays and the results server, whose 3D panes must show the
same scene (the GLB room and the crate), never the built-in floor. Needs the `evaluation` extra;
the browser panes need a browser viewer build (`interactionbench web-viewer`). Everything is
generated: no licensed data.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_evaluation_scenes import scene_trial  # noqa: E402

from interactionbench.evaluation import evaluate  # noqa: E402


def main() -> None:
    work = Path(sys.argv[1]).resolve()
    paths, outcome = scene_trial(work / "scene trial", "scene-check")
    result = evaluate(outcome, paths["config"])
    viewer = result.record["results"]["viewer"]
    print(json.dumps({"evaluation": result.status, "scene": viewer["scene"]}, indent=1))
    replays = result.directory / "viewer"
    print("\nNative viewer (Godot 4.4.1) on the evaluated replays:")
    for kind in ("kinematic", "physics"):
        print(
            f"  godot --path \"$(python -c 'from interactionbench.viewer_project import "
            f'prepared_project; print(prepared_project())\')" -- --source "{replays / kind}.json"'
        )
    print("\nResults server (3D panes: Viewer tab of the set page):")
    print(f'  interactionbench results --runs "{paths["runs"]}" --open')


if __name__ == "__main__":
    main()
