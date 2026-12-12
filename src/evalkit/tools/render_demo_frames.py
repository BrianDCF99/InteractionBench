"""Render the demo's replay frames (headless MuJoCo, EGL) from data/common/<clip>_<method>.npz.
Read-only on the inputs.

One JPEG per frame, at the run's OWN frame count (nothing stretched or dropped), same size and
camera for every viewer of a clip.
Robots: qpos_r1/qpos_r2 on the G1 model, as stored (no smoothing, no floor change). Human: stick
figure from pos_h1/pos_h2.
Usage: MUJOCO_GL=egl python -m evalkit.tools.render_demo_frames --model G1.xml --out
site/demo_frames [--npz-dir data/common] [--run CLIP=METHOD,METHOD]
       [--overlay-only]   (default runs: the clips and methods of the packaged demo menu,
       configs/demo.yaml)
Writes <out>/<clip>/<run>/<NNNN>.jpg and <out>/frames.json ({clip: {run: {n_frames, fps, size}}}).
Also writes <out>/overlay.json: per clip and run, per frame, the 2D pixel position of the four
wrists [agent 1 left, agent 1 right, agent 2 left, agent 2 right]
in the fixed camera of that clip (the camera the frames were rendered with), so the page can draw
the hand gap on the frame. --overlay-only writes only that file.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# Headless Linux renders through EGL; macOS (CGL) and Windows (WGL) use MuJoCo's own default, and
# EGL is not available there. An explicit MUJOCO_GL always wins.
if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "egl")
from evalkit.gl_backend import backend_hint  # noqa: E402

try:
    import mujoco
except ImportError:
    raise
except Exception as error:  # MUJOCO_GL names a backend this platform does not have
    raise SystemExit(f"MuJoCo cannot start ({error}); {backend_hint()}") from error
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from evalkit.resources import CONFIG_DIR  # noqa: E402


def demo_runs() -> dict:
    """{clip: (method, ...)}: the clips and viewer methods declared by the packaged demo menu
    (configs/demo.yaml)."""
    import yaml

    cfg = yaml.safe_load((CONFIG_DIR / "demo.yaml").read_text(encoding="utf-8"))
    return {str(c["clip"]): tuple(cfg["viewer"]["methods"]) for c in cfg["clips"].values()}


def parse_runs(items) -> dict:
    """--run CLIP=METHOD,METHOD (repeatable) -> {clip: (method, ...)}."""
    runs = {}
    for item in items:
        clip, sep, methods = item.partition("=")
        names = tuple(m for m in methods.split(",") if m)
        if not sep or not clip or not names:
            raise SystemExit(f"--run needs CLIP=METHOD[,METHOD...], got {item!r}")
        runs[clip] = names
    return runs


SIZE = (480, 270)
HUMAN_PARENT = [
    -1,
    0,
    0,
    0,
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    9,
    9,
    9,
    12,
    13,
    14,
    16,
    17,
    18,
    19,
]  # SMPL 22-joint tree
HUMAN_RGBA = {1: [0.35, 0.35, 0.38, 1], 2: [0.6, 0.6, 0.64, 1]}
CAM = dict(distance=3.0, azimuth=180.0, elevation=-8.0, lookat_z=0.75)


def build_model(g1_xml):
    spec = mujoco.MjSpec.from_file(str(g1_xml))
    spec.attach(
        mujoco.MjSpec.from_file(str(g1_xml)), prefix="r2_", frame=spec.worldbody.add_frame()
    )
    spec.visual.global_.offwidth, spec.visual.global_.offheight = (
        max(SIZE[0], 640),
        max(SIZE[1], 480),
    )
    return spec.compile()


def free_adr(model):
    return [
        int(model.jnt_qposadr[j])
        for j in range(model.njnt)
        if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE
    ]


def add_bones(scene, joints, rgba):
    for c, p in enumerate(HUMAN_PARENT):
        if p < 0 or scene.ngeom >= scene.maxgeom:
            continue
        g = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(
            g,
            mujoco.mjtGeom.mjGEOM_CAPSULE,
            np.zeros(3),
            np.zeros(3),
            np.zeros(9),
            np.array(rgba, dtype=np.float32),
        )
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.03, joints[p], joints[c])
        scene.ngeom += 1


WRIST_LINKS = ("left_wrist_yaw_link", "right_wrist_yaw_link")
HUMAN_WRIST_JOINTS = (
    20,
    21,
)  # SMPL-X left and right wrist, as evalkit.keypoints.DEFAULT_HUMAN_KEYPOINTS


def projector(renderer, model, data, cam):
    """world (...,3) -> pixel (...,2) for the camera `cam` of this renderer (pinhole, MuJoCo's
    fovy, square pixels)."""
    renderer.update_scene(data, camera=cam)
    c = renderer.scene.camera[0]
    pos, fwd, up = np.array(c.pos), np.array(c.forward), np.array(c.up)
    right = np.cross(fwd, up)
    W, H = SIZE
    f = (H / 2) / np.tan(np.radians(model.vis.global_.fovy) / 2)

    def proj(p):
        d = np.asarray(p, dtype=float) - pos
        x, y, z = d @ right, d @ up, d @ fwd
        return np.stack([W / 2 + f * x / z, H / 2 - f * y / z], axis=-1)

    return proj


def wrist_points(d, kind):
    """(T,4,3) world positions of [agent 1 left, agent 1 right, agent 2 left, agent 2 right] wrists
    of one run."""
    if kind == "human":
        return np.stack(
            [d["pos_h1"][:, j] for j in HUMAN_WRIST_JOINTS]
            + [d["pos_h2"][:, j] for j in HUMAN_WRIST_JOINTS],
            axis=1,
        )
    names = list(d["link_names"])
    i = [names.index(n) for n in WRIST_LINKS]
    return np.stack([d["pos_r1"][:, k] for k in i] + [d["pos_r2"][:, k] for k in i], axis=1)


def make_renderer(model):
    """An off-screen renderer, with a real geometry CPU backend when OpenGL is unavailable."""
    from evalkit.rendering import renderer

    try:
        return renderer(model, SIZE[1], SIZE[0])
    except Exception as error:  # noqa: BLE001 - every backend failure gets the same advice
        raise SystemExit(
            f"MuJoCo cannot render off screen here ({type(error).__name__}: {error}); "
            f"{backend_hint()}"
        ) from error


def save(renderer, out, k):
    Image.fromarray(renderer.render()).save(out / f"{k:04d}.jpg", quality=82)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--model",
        required=True,
        help="the G1 MJCF the robots are drawn with (the model the clips were converted with)",
    )
    ap.add_argument("--npz-dir", default="data/common")
    ap.add_argument(
        "--run",
        action="append",
        default=[],
        metavar="CLIP=METHOD,METHOD",
        help="clips and methods to render (repeatable; default: configs/demo.yaml)",
    )
    ap.add_argument(
        "--overlay-only",
        action="store_true",
        help="write only overlay.json (the frames are not rendered again)",
    )
    a = ap.parse_args(argv)
    out = Path(a.out)
    model = build_model(Path(a.model))
    runs = parse_runs(a.run) or demo_runs()
    data, adr = mujoco.MjData(model), free_adr(model)
    # One robot's configuration: the scene holds the model twice (the second copy prefixed r2_).
    # The original hard-coded the G1's 36 coordinates.
    width = model.nq // 2
    renderer = make_renderer(model)
    cam = mujoco.MjvCamera()
    cam.distance, cam.azimuth, cam.elevation = CAM["distance"], CAM["azimuth"], CAM["elevation"]
    index, overlay = {}, {}
    for clip, methods in runs.items():
        npz = {m: np.load(Path(a.npz_dir) / f"{clip}_{m}.npz", allow_pickle=True) for m in methods}
        mid = np.mean(
            [(d["qpos_r1"][:, :2] + d["qpos_r2"][:, :2]).mean(0) / 2 for d in npz.values()], axis=0
        )
        cam.lookat[:] = [
            mid[0],
            mid[1],
            CAM["lookat_z"],
        ]  # one fixed camera per clip, shared by every viewer
        index[clip], overlay[clip] = {}, {}
        proj = projector(renderer, model, data, cam)
        for m, d in npz.items():
            fold = out / clip / m
            fold.mkdir(parents=True, exist_ok=True)
            overlay[clip][m] = {
                "size": list(SIZE),
                "wrists": np.round(proj(wrist_points(d, "robot")), 1).tolist(),
            }
            for k in range(0 if a.overlay_only else d["qpos_r1"].shape[0]):
                data.qpos[adr[0] : adr[0] + width], data.qpos[adr[1] : adr[1] + width] = (
                    d["qpos_r1"][k],
                    d["qpos_r2"][k],
                )
                mujoco.mj_forward(model, data)
                renderer.update_scene(data, camera=cam)
                save(renderer, fold, k)
            index[clip][m] = {
                "n_frames": int(d["qpos_r1"].shape[0]),
                "fps": float(d["fps"]),
                "size": list(SIZE),
                "kind": "robot render",
                "renderer": renderer.backend_info,
            }
        hm = max(
            npz, key=lambda m: npz[m]["pos_h1"].shape[0]
        )  # the human has its own length: use the longest copy, drop nothing
        d = npz[hm]
        fold = out / clip / "human"
        fold.mkdir(parents=True, exist_ok=True)
        overlay[clip]["human"] = {
            "size": list(SIZE),
            "wrists": np.round(proj(wrist_points(d, "human")), 1).tolist(),
        }
        for k in range(0 if a.overlay_only else d["pos_h1"].shape[0]):
            renderer.update_scene(mujoco.MjData(model), camera=cam)
            add_bones(renderer.scene, d["pos_h1"][k], HUMAN_RGBA[1])
            add_bones(renderer.scene, d["pos_h2"][k], HUMAN_RGBA[2])
            save(renderer, fold, k)
        index[clip]["human"] = {
            "n_frames": int(d["pos_h1"].shape[0]),
            "fps": float(d["fps"]),
            "size": list(SIZE),
            "kind": f"stick figure from joints ({hm} file)",
            "renderer": renderer.backend_info,
        }
    (out / "overlay.json").write_text(json.dumps(overlay, separators=(",", ":")))
    if a.overlay_only:
        print("wrote overlay.json")
        return
    (out / "frames.json").write_text(json.dumps(index, indent=1))
    print(json.dumps({c: {r: v["n_frames"] for r, v in rs.items()} for c, rs in index.items()}))


if __name__ == "__main__":
    main()
