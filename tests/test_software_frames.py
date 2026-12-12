"""A researcher without an OpenGL driver still gets real replay images and overlays."""

import json

import numpy as np
import pytest
import yaml
from evaluation_fixtures import write_trial
from PIL import Image

from evalkit.io import load_npz
from evalkit.rendering import renderer
from evalkit.robot_config import load_robot_config
from interactionbench.evaluation import evaluate
from interactionbench.evaluation.frames import render_clip
from interactionbench.execution import run_attempt


def test_actual_clip_renders_and_keeps_its_overlays_when_opengl_is_unavailable(
    tmp_path, monkeypatch
):
    import mujoco

    monkeypatch.setenv("IB_REPLAY_RENDERER", "auto")
    paths = write_trial(tmp_path / "trial")
    document = yaml.safe_load(paths["config"].read_text())
    document["options"] = {"plots": False, "frames": False}
    paths["config"].write_text(json.dumps(document))
    outcome, _ = run_attempt(paths["setup"], "software")
    evaluation = evaluate(outcome, paths["config"])
    assert evaluation.status == "completed", evaluation.reason
    clip = load_npz(next((evaluation.directory / "common").glob("*.npz")))
    robot = load_robot_config(evaluation.directory / "inputs/robot.yaml")

    def no_graphics(*args, **kwargs):
        raise RuntimeError("public regression: no graphics driver")

    monkeypatch.setattr(mujoco, "Renderer", no_graphics)
    output = tmp_path / "frames"
    result = render_clip(clip, paths["model"], robot, output, "fixture")
    assert result["status"] == "available", result
    assert result["renderer"]["backend"] == "software"
    assert "no graphics driver" in result["renderer"]["fallback_reason"]
    overlay = json.loads((output / "overlay.json").read_text())
    for pane in ("human", "kinematic"):
        images = sorted((output / pane).glob("*.jpg"))
        assert len(images) == clip.n_frames
        assert len(overlay[pane]["wrists"]) == clip.n_frames
        # Both people return to their starting pose; compare to the interaction,
        # not the last frame (which correctly matches the first).
        first, middle = (np.asarray(Image.open(images[k])) for k in (0, len(images) // 2))
        assert first.shape == (270, 480, 3)
        assert first.reshape(-1, 3).std(axis=0).max() > 1
        assert not np.array_equal(first, middle)


@pytest.mark.parametrize(
    "kind,size",
    [
        ("sphere", "0.2"),
        ("ellipsoid", "0.2 0.3 0.4"),
        ("capsule", "0.2 0.3"),
        ("cylinder", "0.2 0.3"),
        ("box", "0.2 0.3 0.4"),
    ],
)
def test_software_primitives_keep_the_nearest_surface_and_actual_color(monkeypatch, kind, size):
    import mujoco

    monkeypatch.setenv("IB_REPLAY_RENDERER", "software")
    model = mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><geom type="box" size="0.2 0.4 0.4" rgba="0 0 1 1"/>'
        f'<geom type="{kind}" size="{size}" pos="0.6 0 0" rgba="1 0 0 1"/>'
        "</worldbody></mujoco>"
    )
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    camera = mujoco.MjvCamera()
    camera.distance, camera.azimuth, camera.elevation = 3, 180, 0
    image = renderer(model, 120, 160)
    image.update_scene(data, camera)
    pixels = image.render()
    assert pixels.shape == (120, 160, 3)
    center = pixels[60, 80]
    assert center[0] > 70 and center[1] == center[2] == 0


@pytest.mark.parametrize("hull", [False, True])
def test_software_mesh_uses_compiled_vertices_and_handles_the_camera_plane(monkeypatch, hull):
    import mujoco

    monkeypatch.setenv("IB_REPLAY_RENDERER", "software")
    model = mujoco.MjModel.from_xml_string(
        '<mujoco><asset><mesh name="other" vertex="0 0 0 .01 0 0 0 .01 0 0 0 .01"/>'
        '<mesh name="tetra" '
        'vertex="0.5 -0.4 -0.4  0.5 0.4 -0.4  0.5 0 0.4  0.9 0 0"/>'
        '</asset><worldbody><geom type="mesh" mesh="tetra" rgba="1 0 0 1"/>'
        "</worldbody></mujoco>"
    )
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    camera = mujoco.MjvCamera()
    camera.distance, camera.azimuth, camera.elevation = 3, 180, 0
    image = renderer(model, 120, 160)
    assert model.geom_dataid[0] == 1  # mjvGeom.dataid is 2, not the model mesh index.
    image.option.flags[mujoco.mjtVisFlag.mjVIS_CONVEXHULL] = hull
    image.update_scene(data, camera)
    assert image.render()[60, 80, 0] > 70
    # Camera inside the mesh: triangles cross its plane. Real clipped surfaces
    # must be rendered, rather than failing or drawing an invented marker.
    camera.distance = 0.7
    image.update_scene(data, camera)
    pixels = image.render()
    assert np.count_nonzero(pixels[..., 0] > 70) > 20


def test_renderer_choice_is_part_of_saved_evaluation_identity(monkeypatch):
    from interactionbench.evaluation.artifacts import runtime_identity

    monkeypatch.setenv("IB_REPLAY_RENDERER", "software")
    software = runtime_identity()
    monkeypatch.setenv("IB_REPLAY_RENDERER", "opengl")
    native = runtime_identity()
    assert software["replay_renderer"] == "software"
    assert native["replay_renderer"] == "opengl"
    assert software != native


def test_a_frame_backend_failure_does_not_fail_scoring_or_publish_partial_frames(
    tmp_path, monkeypatch
):
    from evalkit.rendering import SoftwareRenderer

    monkeypatch.setenv("IB_REPLAY_RENDERER", "software")
    paths = write_trial(tmp_path / "trial")
    document = yaml.safe_load(paths["config"].read_text())
    document["options"] = {"plots": False, "frames": True}
    paths["config"].write_text(json.dumps(document))
    original = SoftwareRenderer.render
    calls = 0

    def broken_after_a_frame(self):
        nonlocal calls
        calls += 1
        if calls > 1:
            raise ValueError("public synthetic renderer failure")
        return original(self)

    monkeypatch.setattr(SoftwareRenderer, "render", broken_after_a_frame)
    outcome, _ = run_attempt(paths["setup"], "render-failure")
    result = evaluate(outcome, paths["config"])
    assert result.status == "completed", result.reason
    assert (result.directory / "report.json").is_file()
    assert result.record["results"]["frames"]["status"] == "not_available"
    assert "public synthetic renderer failure" in result.record["results"]["frames"]["reason"]
    assert not (result.directory / "frames").exists()
