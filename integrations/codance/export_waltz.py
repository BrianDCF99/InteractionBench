"""Export the forward waltz using the pinned CoDance Python environment.

The manifest `export.json` (`interactionbench.codance_export.v3`) records, besides the
clip, models, and engine options, the SHA-256 of every exported file and model folder, the
upstream source files they were copied from (paths relative to the CoDance checkout), the
released checkpoint and the ONNX file released beside it, and this script's own hash.
`interactionbench_codance.setup_demo` verifies those hashes against the bytes it consumes.
"""

import argparse
import dataclasses
import hashlib
import json
import shutil
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

REVISION = "77877549204b9199824978f89e9d10bf30aedc22"
CLIP = "ml_human_fwd_s3"
SCHEMA = "interactionbench.codance_export.v3"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def directory_sha256(entrypoint: Path) -> str:
    """The same folder hash as `interactionbench.files.directory_hash`, without importing it."""
    root = entrypoint.parent
    members = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"Model folder contains a symlink: {path}")
        if path.is_file():
            members[path.relative_to(root).as_posix()] = sha256(path)
    payload = {"entrypoint": entrypoint.name, "files": members}
    text = json.dumps(payload, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


def logical(path: Path, checkout: Path) -> str:
    """A path inside the CoDance checkout relative to it; otherwise only its file name."""
    resolved, checkout = Path(path).resolve(), checkout.resolve()
    if resolved.is_relative_to(checkout):
        return resolved.relative_to(checkout).as_posix()
    return resolved.name


def export_model(
    entity, original_assets: Path, target: Path, *, checkout: Path | None = None
) -> dict:
    import mujoco

    target.mkdir(parents=True)
    xml = target / "model.xml"
    entity.write_xml(xml)
    tree = ET.parse(xml)
    compiler = tree.getroot().find("compiler")
    if compiler is None:
        compiler = ET.SubElement(tree.getroot(), "compiler")
    compiler.set("meshdir", "assets")
    compiler.set("texturedir", "assets")
    asset_origins = {}
    for member in tree.getroot().iter():
        filename = member.get("file")
        if filename is None:
            continue
        if member.tag not in {"mesh", "texture", "hfield"}:
            raise ValueError(f"Unsupported model file reference: {member.tag}")
        basename = Path(filename).name
        candidates = sorted(path for path in original_assets.rglob(basename) if path.is_file())
        hashes = {hashlib.sha256(path.read_bytes()).digest() for path in candidates}
        if len(hashes) != 1:
            raise ValueError(f"Cannot resolve unique asset {basename!r}")
        asset_dir = target / "assets"
        asset_dir.mkdir(exist_ok=True)
        asset_target = asset_dir / basename
        shutil.copyfile(candidates[0], asset_target)
        copied_sha256 = sha256(asset_target)
        if copied_sha256 != sha256(candidates[0]):
            raise ValueError(f"Asset {basename!r} changed while copying")
        asset_origins[f"assets/{basename}"] = {
            "source": logical(candidates[0], checkout if checkout is not None else original_assets),
            "sha256": copied_sha256,
        }
        member.set("file", basename)
    tree.write(xml, encoding="unicode")
    model = mujoco.MjModel.from_xml_path(str(xml))
    return {
        "asset_origins": asset_origins,
        "initial_q": (model.key_qpos[0] if model.nkey else model.qpos0).tolist(),
        "initial_v": [0.0] * model.nv,
        "joint_names": list(entity.joint_names),
        "body_names": list(entity.body_names),
    }


def export(checkpoint: Path, destination: Path) -> None:
    source = Path.cwd()
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if revision != REVISION:
        raise ValueError(f"Run from the CoDance checkout at {REVISION}")
    dirty = subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=all", "--", "src"], text=True
    )
    if dirty.strip():
        raise ValueError("The pinned CoDance src tree must have no tracked or untracked changes")
    import mjlab
    import yaml
    from mjlab.tasks.codancing.config.freeze import load_frozen_run
    from mjlab.tasks.codancing.mdp.commands import get_codancing_command_cfg
    from mjlab.tasks.codancing.run_exec import _resolve_motion

    if not Path(mjlab.__file__).resolve().is_relative_to(source):
        raise ValueError("Use the pinned CoDance checkout's Python environment")
    run = load_frozen_run(checkpoint, overlays=["play"], overrides=["env.scene.num_envs=1"])
    motions = run.exec.motion.motions
    if isinstance(motions, str):
        motions = yaml.safe_load(Path(motions).read_text(encoding="utf-8"))
    selected = [entry for entry in motions or () if entry["name"] == CLIP]
    if len(selected) != 1:
        raise ValueError(f"Expected one released clip named {CLIP}")
    _resolve_motion(run.env_cfg, dataclasses.replace(run.exec.motion, motions=selected))
    (clip,) = get_codancing_command_cfg(run.env_cfg).clips
    destination.mkdir(parents=True)
    try:
        assets = source / "src/mjlab/asset_zoo"
        models = {}
        for actor, name in (("robot", "robot"), ("partner", "g1_human")):
            folder = Path("models") / actor
            entity = run.env_cfg.scene.entities[name].build()
            models[actor] = export_model(entity, assets, destination / folder, checkout=source)
            models[actor]["xml"] = (folder / "model.xml").as_posix()
        for actor in models:
            models[actor]["directory_sha256"] = directory_sha256(destination / models[actor]["xml"])
        (destination / "motion").mkdir()
        files = {"checkpoint": "policy.onnx"}
        origins = {}
        for key in ("free_motion_file", "robot_motion_file", "human_motion_file", "contact_file"):
            member = f"motion/{key}.npz"
            shutil.copyfile(getattr(clip, key), destination / member)
            files[key] = member
            origins[key] = logical(Path(getattr(clip, key)), source)
        released_onnx = checkpoint.with_suffix(".onnx")
        shutil.copyfile(released_onnx, destination / files["checkpoint"])
        origins["checkpoint"] = logical(released_onnx, source)
        shutil.copyfile(source / "LICENSE", destination / "UPSTREAM_LICENSE")
        file_sha256 = {key: sha256(destination / member) for key, member in files.items()}
        manifest = {
            "schema": SCHEMA,
            "upstream_commit": revision,
            "clip_name": CLIP,
            "placement_offset": list(clip.placement_offset),
            "models": models,
            "files": files,
            "file_sha256": file_sha256,
            "file_origins": origins,
            "license_sha256": sha256(destination / "UPSTREAM_LICENSE"),
            # The ONNX file is the one released beside the checkpoint, copied unchanged. It
            # is not re-exported here, and no numerical comparison with the .pt is made.
            "checkpoint_source": {
                "checkpoint": logical(checkpoint, source),
                "checkpoint_sha256": sha256(checkpoint),
                "onnx": logical(released_onnx, source),
                "onnx_sha256": file_sha256["checkpoint"],
                "relationship": "released_sibling_file_not_reexported",
            },
            "exporter": {"file": Path(__file__).name, "sha256": sha256(Path(__file__))},
            "mujoco_options": dataclasses.asdict(run.env_cfg.sim.mujoco),
        }
        (destination / "export.json").write_text(
            json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    except BaseException:
        shutil.rmtree(destination)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("data/checkpoints/decoupled.pt"))
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    export(arguments.checkpoint, arguments.output.resolve())


if __name__ == "__main__":
    main()
