"""Rendered replay frames of an evaluated clip: the human pane and the kinematic robot pane.

The results page shows the human motion and the retargeted (kinematic) robots as JPEG frames with
the hand gap drawn on them, exactly as the evaluator's demo page does
(`evalkit.tools.render_demo_frames`). This module is the same renderer for any robot model: the
evaluated model is placed twice in one MuJoCo scene, the robots are posed from the clip's
`qpos_r1`/`qpos_r2` and the people are drawn as stick figures from `pos_h1`/`pos_h2` (the SMPL
22-joint tree). One fixed camera per clip, centred between the robots, serves both panes.

`overlay.json` holds, for every frame, the pixel positions of the four wrists
[agent 1 left, agent 1 right, agent 2 left, agent 2 right] in that camera, so the page can draw
the hand-gap line on the frame. Robot wrists come from the robot profile's `left_wrist` and
`right_wrist` keypoint links, human wrists from the evaluator's human keypoint map.

OpenGL is preferred. Without a usable graphics context a CPU renderer uses the same compiled
model geometry, recorded poses and camera; its flat material lighting and backend are recorded.
An optional visualization failure leaves the report usable and publishes no partial frame set.
"""

from pathlib import Path
from typing import Any, cast

SIZE = (480, 270)
CAMERA = {"distance": 3.0, "azimuth": 180.0, "elevation": -8.0, "lookat_z": 0.75}
HUMAN_PARENT = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19]
HUMAN_RGBA = ([0.35, 0.35, 0.38, 1.0], [0.6, 0.6, 0.64, 1.0])
JPEG_QUALITY = 82


def _two_robot_model(model_xml: Path) -> Any:
    import mujoco

    spec = mujoco.MjSpec.from_file(str(model_xml))
    spec.attach(
        mujoco.MjSpec.from_file(str(model_xml)), prefix="r2_", frame=spec.worldbody.add_frame()
    )
    spec.visual.global_.offwidth = max(SIZE[0], 640)
    spec.visual.global_.offheight = max(SIZE[1], 480)
    return spec.compile()


def _projector(renderer: Any, model: Any, data: Any, camera: Any) -> Any:
    import numpy as np

    renderer.update_scene(data, camera=camera)
    cam = renderer.scene.camera[0]
    pos, forward, up = np.array(cam.pos), np.array(cam.forward), np.array(cam.up)
    right = np.cross(forward, up)
    width, height = SIZE
    focal = (height / 2) / np.tan(np.radians(model.vis.global_.fovy) / 2)

    def project(points: Any) -> Any:
        d = np.asarray(points, dtype=float) - pos
        x, y, z = d @ right, d @ up, d @ forward
        return np.stack([width / 2 + focal * x / z, height / 2 - focal * y / z], axis=-1)

    return project


def _bones(scene: Any, joints: Any, rgba: list[float]) -> None:
    import mujoco
    import numpy as np

    for child, parent in enumerate(HUMAN_PARENT):
        if parent < 0 or scene.ngeom >= scene.maxgeom or child >= len(joints):
            continue
        geom = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(
            geom,
            mujoco.mjtGeom.mjGEOM_CAPSULE,
            np.zeros(3),
            np.zeros(3),
            np.zeros(9),
            np.array(rgba, dtype=np.float32),
        )
        mujoco.mjv_connector(
            geom, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.03, joints[parent], joints[child]
        )
        scene.ngeom += 1


def render_clip(clip: Any, model_xml: Path, robot: Any, out: Path, method: str) -> dict[str, Any]:
    """Publish a complete frame set, or keep scoring available with a frame-only reason."""
    import os
    import shutil
    import tempfile

    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{out.name}-", dir=out.parent) as temporary:
        staging = Path(temporary)
        try:
            result = _render_clip(clip, model_xml, robot, staging, method)
        except Exception as error:  # Optional visualization must not invalidate scoring.
            return {
                "status": "not_available",
                "reason": f"Replay frames could not be rendered ({type(error).__name__}: {error})",
            }
        if result["status"] == "available":
            if out.exists():
                shutil.copytree(staging, out, dirs_exist_ok=True)
            else:
                os.replace(staging, out)
            result["folder"] = out.name
        return result


def _render_clip(clip: Any, model_xml: Path, robot: Any, out: Path, method: str) -> dict[str, Any]:
    """Render `out/human/NNNN.jpg` and `out/kinematic/NNNN.jpg` for a converted clip and write
    `out/frames.json` and `out/overlay.json`. Returns the frames block of the evaluation record."""
    try:
        import mujoco
        import numpy as np
        from PIL import Image

        from evalkit.keypoints import DEFAULT_HUMAN_KEYPOINTS
        from evalkit.rendering import renderer as make_renderer
    except ImportError as error:
        return {"status": "not_available", "reason": f"{error.name} is not installed"}
    try:
        model = _two_robot_model(model_xml)
        renderer = cast(Any, make_renderer)(model, SIZE[1], SIZE[0])
    except Exception as error:  # noqa: BLE001 - no OpenGL context is a normal, reported outcome
        from evalkit.gl_backend import backend_hint

        return {
            "status": "not_available",
            "reason": "MuJoCo cannot render off screen here "
            f"({type(error).__name__}: {error}); {backend_hint()}",
        }
    try:
        free = [
            int(model.jnt_qposadr[j])
            for j in range(model.njnt)
            if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE
        ]
        width = model.nq // 2
        if len(free) != 2 or clip.qpos_r1.shape[1] != width or clip.qpos_r2.shape[1] != width:
            return {
                "status": "not_available",
                "reason": "the clip's configurations do not match two copies of the model "
                f"({clip.qpos_r1.shape[1]} values for {width} coordinates)",
            }
        data = mujoco.MjData(model)
        camera = mujoco.MjvCamera()
        camera.distance, camera.azimuth = CAMERA["distance"], CAMERA["azimuth"]
        camera.elevation = CAMERA["elevation"]
        middle = (clip.qpos_r1[:, :2].mean(0) + clip.qpos_r2[:, :2].mean(0)) / 2
        camera.lookat[:] = [middle[0], middle[1], CAMERA["lookat_z"]]
        project = _projector(renderer, model, data, camera)
        names = list(clip.link_names)
        wrist_links = [robot.keypoints.get(role) for role in ("left_wrist", "right_wrist")]
        overlay: dict[str, Any] = {}
        if all(link in names for link in wrist_links):
            index = [names.index(str(link)) for link in wrist_links]
            points = np.stack(
                [clip.pos_r1[:, k] for k in index] + [clip.pos_r2[:, k] for k in index], axis=1
            )
            overlay["kinematic"] = {"size": list(SIZE), "wrists": _round(project(points))}
        human_index = [DEFAULT_HUMAN_KEYPOINTS[r] for r in ("left_wrist", "right_wrist")]
        if clip.pos_h1.shape[1] > max(human_index):
            points = np.stack(
                [clip.pos_h1[:, k] for k in human_index] + [clip.pos_h2[:, k] for k in human_index],
                axis=1,
            )
            overlay["human"] = {"size": list(SIZE), "wrists": _round(project(points))}
        robots = out / "kinematic"
        robots.mkdir(parents=True, exist_ok=True)
        for k in range(clip.qpos_r1.shape[0]):
            data.qpos[free[0] : free[0] + width] = clip.qpos_r1[k]
            data.qpos[free[1] : free[1] + width] = clip.qpos_r2[k]
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera=camera)
            Image.fromarray(renderer.render()).save(robots / f"{k:04d}.jpg", quality=JPEG_QUALITY)
        people = out / "human"
        people.mkdir(parents=True, exist_ok=True)
        empty = mujoco.MjData(model)
        for k in range(clip.pos_h1.shape[0]):
            renderer.update_scene(empty, camera=camera)
            _bones(renderer.scene, clip.pos_h1[k], HUMAN_RGBA[0])
            _bones(renderer.scene, clip.pos_h2[k], HUMAN_RGBA[1])
            Image.fromarray(renderer.render()).save(people / f"{k:04d}.jpg", quality=JPEG_QUALITY)
    finally:
        renderer.close()
    index_document = {
        "human": {
            "n_frames": int(clip.pos_h1.shape[0]),
            "fps": round(float(clip.fps), 6),
            "size": list(SIZE),
            "kind": "stick figure from the human joints",
        },
        "kinematic": {
            "n_frames": int(clip.qpos_r1.shape[0]),
            "fps": round(float(clip.fps), 6),
            "size": list(SIZE),
            "kind": f"robot render of the {method} reference",
        },
    }
    import json

    (out / "frames.json").write_text(json.dumps(index_document, indent=1), encoding="utf-8")
    (out / "overlay.json").write_text(json.dumps(overlay, separators=(",", ":")), encoding="utf-8")
    return {
        "status": "available",
        "folder": out.name,
        "panes": index_document,
        "overlay": sorted(overlay),
        "renderer": renderer.backend_info,
    }


def _round(points: Any) -> list[Any]:
    import numpy as np

    return np.round(points, 1).tolist()  # type: ignore[no-any-return]
