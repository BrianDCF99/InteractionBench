"""A trial run in a saved static scene keeps that scene in its evaluated replays.

The evaluation's browser replays (`viewer/kinematic.json`, `viewer/physics.json`) are
`interactionbench.replay.v2` documents with the Outcome's verified scene and copies of its asset
files (`viewer/scene.assets/`), listed with their SHA-256 in the evaluation record. The results
server serves each asset beside its replay (`data/NAME.assets/FILE`), checked against the record;
the native Godot viewer opens the evaluated replay in its scene. The browser runtime (with Godot and
Chrome) is tested in `test_web_runtime.py`.
"""

import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("yaml")
pytest.importorskip("matplotlib")
pytest.importorskip("mujoco")

from evaluation_fixtures import write_trial  # noqa: E402
from scene_fixtures import (  # noqa: E402
    box,
    glb_bytes,
    physical_document,
    room_asset,
    scene_folder,
    visual_document,
    with_scene,
)

from interactionbench.evaluation import evaluate  # noqa: E402
from interactionbench.evaluation.server import HTTPError, ResultsApp  # noqa: E402
from interactionbench.execution import run_attempt  # noqa: E402

SET = "handshake-mini"
PROJECT = Path(__file__).resolve().parents[1] / "src" / "interactionbench" / "godot"


def scene_trial(base: Path, run_id: str = "scene") -> tuple[dict[str, Path], Path]:
    """A synthetic trial whose setup selects a physical scene (a crate away from the robots) and
    a visual scene with one GLB asset; returns the trial inputs and its finalized Outcome."""
    paths = write_trial(base)
    block = scene_folder(
        paths["setup"].parent,
        physical=physical_document(objects=[box("crate", [3.0, 3.0, 0.2], [0.2, 0.2, 0.2])]),
        visual=visual_document(assets=[room_asset()]),
        glb=glb_bytes(),
    )
    outcome, result = run_attempt(with_scene(paths["setup"], block), run_id)
    assert result["status"] == "completed", result
    return paths, outcome


@pytest.fixture(scope="module")
def evaluated(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    base = tmp_path_factory.mktemp("scenes") / "study with spaces"
    paths, outcome = scene_trial(base / "trial")
    result = evaluate(outcome, paths["config"])
    assert result.status == "completed", result.reason
    return {**paths, "outcome": outcome, "result": result}


def _identity(document: dict[str, Any]) -> str:
    return "|".join(str((document.get(p) or {}).get("sha256")) for p in ("physical", "visual"))


def test_evaluated_replays_keep_the_saved_scene_and_its_verified_assets(evaluated):
    folder = evaluated["result"].directory
    record = evaluated["result"].record
    saved = json.loads((evaluated["outcome"] / "scene" / "scene.json").read_text())
    viewer = record["results"]["viewer"]
    assert viewer["scene"]["status"] == "available" and viewer["scene"]["assets"] == "scene.assets"
    assert viewer["scene"]["visual_sha256"] == saved["visual"]["sha256"]
    for kind in ("kinematic", "physics"):
        replay = json.loads((folder / "viewer" / f"{kind}.json").read_text())
        assert replay["schema"] == "interactionbench.replay.v2"
        assert replay["scene"] == saved and replay["scene_assets"] == "scene.assets"
        assert len(replay["frames"]) == viewer[kind]["frames"]
    asset = folder / "viewer" / "scene.assets" / "room" / "room.glb"
    assert asset.read_bytes() == glb_bytes()
    listed = record["outputs"]["viewer/scene.assets/room/room.glb"]
    assert listed["sha256"] == hashlib.sha256(glb_bytes()).hexdigest()
    # the Outcome itself is never written
    assert not (evaluated["outcome"] / "replay").exists()


def _fake_web_build(folder: Path) -> Path:
    from interactionbench.evaluation import web_runtime

    folder.mkdir(parents=True)
    files = {}
    for name in ("index.html", "index.js", "index.wasm", "index.pck"):
        (folder / name).write_bytes(name.encode())
        files[name] = hashlib.sha256(name.encode()).hexdigest()
    identity = {
        **web_runtime.installed_identity(),
        "template_sha256": "0" * 64,
        "godot": "4.4.1.stable.official",
    }
    identity["build_id"] = web_runtime.identity_digest(identity)
    (folder / "runtime.json").write_text(
        json.dumps({"schema": web_runtime.SCHEMA, "identity": identity, "files": files})
    )
    return folder


def test_the_server_serves_each_replay_with_its_scene_assets(evaluated, tmp_path: Path):
    root = tmp_path / "copy of runs"
    shutil.copytree(evaluated["outcome"], root / "scene")
    app = ResultsApp([root], state=tmp_path / "state", web_viewer=_fake_web_build(tmp_path / "b"))
    try:
        page = app.page(SET)
        assert set(page.assets) == set(page.replays) and len(page.replays) == 2
        for name in page.replays:
            response = app.handle("GET", f"/sets/{SET}/viewer3d/data/{name}.json", None)
            replay = json.loads(response.body)
            assert replay["schema"] == "interactionbench.replay.v2" and replay["scene"]
            asset = app.handle(
                "GET", f"/sets/{SET}/viewer3d/data/{name}.assets/room/room.glb", None
            )
            assert asset.status == 200 and asset.body == glb_bytes()
            assert asset.content_type == "model/gltf-binary"
            for bad in ("room/absent.glb", "../viewer/model.glb", "room/../room/room.glb"):
                with pytest.raises(HTTPError) as error:
                    app.handle("GET", f"/sets/{SET}/viewer3d/data/{name}.assets/{bad}", None)
                assert error.value.status in (400, 404)
        # a copied asset changed after the evaluation is never served
        copy = next((root / "scene" / "evaluations").glob(f"{SET}-*"))
        (copy / "viewer" / "scene.assets" / "room" / "room.glb").write_bytes(b"tampered")
        name = next(iter(page.replays))
        with pytest.raises(HTTPError) as error:
            app.handle("GET", f"/sets/{SET}/viewer3d/data/{name}.assets/room/room.glb", None)
        assert error.value.status == 409
    finally:
        app.close()


def test_a_saved_scene_that_cannot_be_verified_gives_no_replay(tmp_path: Path):
    """The evaluation still completes, but no replay is made in a world other than the trial's:
    the record says why."""
    paths, outcome = scene_trial(tmp_path / "trial", "tampered")
    (outcome / "scene" / "assets" / "room" / "room.glb").write_bytes(b"not the asset")
    result = evaluate(outcome, paths["config"])
    assert result.status == "completed", result.reason
    viewer = result.record["results"]["viewer"]
    for part in ("scene", "kinematic", "physics", "model"):
        assert viewer[part]["status"] == "not_available"
        assert "saved scene cannot be verified" in viewer[part]["reason"]
    assert not (result.directory / "viewer" / "kinematic.json").exists()


SCENE_PROBE = """extends SceneTree

func _initialize() -> void:
	var viewer = load("res://viewer.tscn").instantiate()
	root.add_child.call_deferred(viewer)
	for unused in range(200):
		if not viewer.frames.is_empty() or not viewer.scene_error.is_empty():
			break
		await create_timer(0.025).timeout
	print("SCENE=" + JSON.stringify({
		"frames": viewer.frames.size(),
		"identity": viewer.scene_identity,
		"error": viewer.scene_error,
		"nodes": viewer.scene_nodes.keys(),
	}))
	quit(0)
"""


@pytest.mark.godot
@pytest.mark.parametrize("kind", ["kinematic", "physics"])
def test_the_native_viewer_opens_an_evaluated_replay_in_its_scene(
    evaluated, tmp_path: Path, kind: str
):
    godot = os.environ.get("GODOT") or shutil.which("godot")
    if not godot:
        pytest.skip("Godot desktop executable is unavailable")
    probe = tmp_path / "scene_probe.gd"
    probe.write_text(SCENE_PROBE)
    replay = evaluated["result"].directory / "viewer" / f"{kind}.json"
    done = subprocess.run(
        [godot, "--headless", "--path", str(PROJECT), "--script", str(probe), "--",
         "--source", str(replay), "--markers"],
        capture_output=True, text=True, timeout=120,
    )  # fmt: skip
    assert done.returncode == 0, done.stdout + done.stderr
    line = next(t for t in done.stdout.splitlines() if t.startswith("SCENE="))
    state = json.loads(line.removeprefix("SCENE="))
    document = json.loads(replay.read_text())
    assert state["error"] == "" and state["frames"] == len(document["frames"])
    assert state["identity"] == _identity(document["scene"]) != "default"
    assert "asset:room" in state["nodes"] and "physical:crate" in state["nodes"]
