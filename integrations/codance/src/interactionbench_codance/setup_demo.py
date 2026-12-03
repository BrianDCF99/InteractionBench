"""Prepare a runnable InteractionBench waltz from an upstream CoDance export.

The written `reference.json` carries a `provenance` block (kind `converted`) with the
export manifest's raw and canonical hashes, the upstream commit, the hash of every
consumed export file (motions, contact track, checkpoint, license) and model folder, the
converter's code identity, its settings, the time and phase conventions of every written
track, the target model hashes, and the hashes of the generated assets. Each input is
read once and hashed from the bytes that were used. An `interactionbench.codance_export.v3`
manifest also records hashes taken at export time; any difference is an error. A v2
export carries none, which the provenance states instead of inventing them.
"""

import argparse
import hashlib
import io
import shutil
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from interactionbench.api import InteractionBenchError
from interactionbench.files import asset_path, directory_hash, json_text, parse_json, write_json
from interactionbench.plugins import code_identity
from interactionbench.reference import PROVENANCE_SCHEMA, REFERENCE_SCHEMA
from interactionbench.setup import SETUP_SCHEMA

SIMULATION_STEP_NS = 5_000_000
CONTROL_PERIOD_NS = 20_000_000
WRISTS = ("left_wrist_yaw_link", "right_wrist_yaw_link")
ANCHOR = "torso_link"
EXPORT_V2 = "interactionbench.codance_export.v2"
EXPORT_V3 = "interactionbench.codance_export.v3"
MOTION_KEYS = ("free_motion", "robot_motion", "human_motion", "contact")
CONVENTIONS = {
    "reference_times_ns": "export frame i at i * 20 ms; frame 0 is t = 0",
    "compliance_times_s": "export frame i at i / 50 s",
    "partner_replay_and_spring_times_s": (
        "export frame i at i / 50 - 0.02 s, the policy phase at which frame i is consumed"
    ),
    "spring_windows_s": "active_from_s = start / 50 - 0.02 and active_to_s = end / 50 - 0.02",
    "policy_phase": (
        "the codance controller starts its phase at reference_offset_s = 0.02 s and advances "
        "it by the checkpoint control_dt (0.02 s) per control step"
    ),
    "root_velocity": (
        "pelvis linear velocity in the world frame; pelvis angular velocity rotated from the "
        "world frame into the pelvis frame (MuJoCo free-joint convention)"
    ),
    "frames": "right-handed Z-up world, metres, radians, WXYZ quaternions",
}


def _capture_input(path: Path, label: str) -> tuple[bytes, dict[str, Any]]:
    """Read a consumed input once, with the hash of exactly those bytes."""
    try:
        data = path.read_bytes()
    except OSError as error:
        raise InteractionBenchError(f"Cannot read CoDance {label} {path}: {error}") from error
    return data, {"sha256": hashlib.sha256(data).hexdigest(), "size_bytes": len(data)}


def _arrays(data: bytes) -> dict[str, Any]:
    with np.load(io.BytesIO(data), allow_pickle=False) as arrays:
        return {key: arrays[key] for key in arrays.files}


def _recorded(manifest: dict[str, Any], expected: Any, actual: str, label: str) -> None:
    """Compare a consumed hash with the one a v3 export recorded."""
    if manifest["schema"] != EXPORT_V3:
        return
    if actual != expected:
        raise InteractionBenchError(
            f"CoDance {label} differs from the hash recorded in export.json; re-export it"
        )


def _trajectory(path: Path, axes: dict[str, Any], motion: dict[str, Any]) -> dict[str, Any]:
    model = mujoco.MjModel.from_xml_path(str(path))
    joint_names = axes["joint_names"]
    if (model.nq, model.nv) != (len(joint_names) + 7, len(joint_names) + 6):
        raise InteractionBenchError(
            "Expected a floating base with one coordinate per CoDance joint"
        )
    if int(model.jnt_type[0]) != int(mujoco.mjtJoint.mjJNT_FREE):
        raise InteractionBenchError("Expected a free root in the CoDance model")
    joint_ids = [model.joint(name).id for name in joint_names]
    if set(joint_ids) != set(range(1, model.njnt)):
        raise InteractionBenchError("CoDance joint channels do not match the exported model")

    root = axes["body_names"].index("pelvis")
    base = motion["body_quat_w"][:, root].astype(float)
    norm = np.linalg.norm(base, axis=1)
    if not np.isfinite(norm).all() or (norm < 1e-8).any():
        raise InteractionBenchError("CoDance root orientations must be finite unit quaternions")
    base /= norm[:, None]
    qpos = np.tile(model.qpos0, (len(base), 1))
    qvel = np.zeros((len(base), model.nv))
    qpos[:, :3] = motion["body_pos_w"][:, root]
    qpos[:, 3:7] = base
    qvel[:, :3] = motion["body_lin_vel_w"][:, root]
    world_angular = motion["body_ang_vel_w"][:, root]
    cross = 2 * np.cross(-base[:, 1:], world_angular)
    qvel[:, 3:6] = world_angular + base[:, :1] * cross + np.cross(-base[:, 1:], cross)
    qpos[:, model.jnt_qposadr[joint_ids]] = motion["joint_pos"]
    qvel[:, model.jnt_dofadr[joint_ids]] = motion["joint_vel"]
    if not np.isfinite(qpos).all() or not np.isfinite(qvel).all():
        raise InteractionBenchError("CoDance motion contains nonfinite values")
    return {"model_sha256": directory_hash(path), "qpos": qpos.tolist(), "qvel": qvel.tolist()}


def _spring_tracks(
    assets: Path, times: np.ndarray, contact: dict[str, Any], adapted: dict[str, Any], anchor: int
) -> list[dict[str, Any]]:
    np.savez_compressed(
        assets / "force-anchor.npz",
        times_s=times,
        positions=adapted["body_pos_w"][:, anchor],
        quaternions=adapted["body_quat_w"][:, anchor],
    )
    slots = tuple(contact["slot_link_names"])
    if slots != WRISTS:
        raise InteractionBenchError("CoDance wrist channels must be left then right")
    springs = []
    events = zip(
        contact["event_link_name"],
        contact["event_f_start"],
        contact["event_f_end"],
        contact["event_k_ff"],
        contact["event_k_rot_ff"],
        strict=True,
    )
    for index, (link, start, end, kp_lin, kp_rot) in enumerate(events):
        if not 0 <= start < end <= len(times):
            raise InteractionBenchError("CoDance contact event lies outside its clip")
        if link not in slots:
            raise InteractionBenchError(
                f"Unsupported CoDance contact link {link!r}; expected one of {slots}"
            )
        slot = slots.index(link)
        target = f"force-target-{index}.npz"
        np.savez_compressed(
            assets / target,
            times_s=times[start:end],
            positions=contact["setpoint_pos"][start:end, slot],
            quaternions=contact["setpoint_quat"][start:end, slot],
        )
        springs.append(
            {
                "effect_id": f"wrist-event-{index}",
                "actor_id": "robot",
                "body_name": str(link),
                "kp_lin": float(kp_lin),
                "kd_lin": 0.0,
                "kp_rot": float(kp_rot),
                "kd_rot": 0.0,
                "target_pose_track": {
                    "data": f"assets/{target}",
                    "endpoint_policy": "hold",
                    "interpolation": "hold_left",
                },
                "capture_frame": {
                    "actor_id": "robot",
                    "body_name": ANCHOR,
                    "translation_axes": "xy",
                    "rotation_mode": "yaw",
                    "reference_pose_track": {
                        "data": "assets/force-anchor.npz",
                        "endpoint_policy": "hold",
                    },
                },
                "active_from_s": start / 50 - 0.02,
                "active_to_s": end / 50 - 0.02,
                "update_period_ticks": 4,
                "first_update_tick": 4,
            }
        )
    return springs


def setup(source: Path, destination: Path) -> Path:
    source, destination = source.resolve(), destination.resolve()
    if destination.is_relative_to(source):
        raise InteractionBenchError("Place the CoDance setup outside the export directory")
    manifest_bytes, manifest_hash = _capture_input(source / "export.json", "export manifest")
    try:
        manifest_text = manifest_bytes.decode("utf-8")
    except UnicodeDecodeError as error:
        raise InteractionBenchError(f"export.json is not UTF-8: {error}") from error
    manifest = parse_json(manifest_text, "export.json")
    if not isinstance(manifest, dict) or manifest.get("schema") not in (EXPORT_V2, EXPORT_V3):
        raise InteractionBenchError("Re-export CoDance assets with the current export_waltz.py")
    if manifest["clip_name"] != "ml_human_fwd_s3":
        raise InteractionBenchError(
            "This recipe supports the released forward waltz ml_human_fwd_s3"
        )
    v3 = manifest["schema"] == EXPORT_V3
    recorded = manifest.get("file_sha256") if v3 else {}
    if not isinstance(recorded, dict):
        raise InteractionBenchError("A v3 CoDance export must record file_sha256")

    consumed: dict[str, dict[str, Any]] = {}
    motion = {}
    for key in MOTION_KEYS:
        member = manifest["files"][f"{key}_file"]
        data, identity = _capture_input(asset_path(source, member, key), key)
        _recorded(manifest, recorded.get(f"{key}_file"), identity["sha256"], f"{key} file")
        consumed[key] = {"path": member, **identity}
        motion[key] = _arrays(data)
    frames = len(motion["free_motion"]["joint_pos"])
    if frames != 487 or any(
        np.asarray(motion[key]["fps"]).reshape(-1).tolist() != [50]
        or len(motion[key]["joint_pos"]) != frames
        for key in ("free_motion", "robot_motion", "human_motion")
    ):
        raise InteractionBenchError("Expected aligned waltz files with 487 frames at 50 Hz")
    times = np.arange(frames) / 50.0
    phase_times = times - 0.02

    destination.mkdir(parents=True)
    try:
        assets = destination / "assets"
        actors, reference = {}, {}
        models: dict[str, dict[str, Any]] = {}
        for actor, key in (("robot", "free_motion"), ("partner", "human_motion")):
            member = manifest["models"][actor]["xml"]
            original = asset_path(source, member, f"{actor} model")
            before = directory_hash(original)
            target = assets / actor / original.name
            shutil.copytree(original.parent, target.parent)
            copied = directory_hash(target)
            if copied != before:
                raise InteractionBenchError(f"The CoDance {actor} model changed while copying")
            _recorded(
                manifest,
                manifest["models"][actor].get("directory_sha256"),
                copied,
                f"{actor} model folder",
            )
            models[actor] = {"path": member, "directory_sha256": copied}
            actors[actor] = {"model": target.relative_to(destination).as_posix()}
            reference[actor] = _trajectory(target, manifest["models"][actor], motion[key])
        checkpoint_member = manifest["files"]["checkpoint"]
        checkpoint, identity = _capture_input(
            asset_path(source, checkpoint_member, "checkpoint"), "checkpoint"
        )
        _recorded(manifest, recorded.get("checkpoint"), identity["sha256"], "checkpoint")
        consumed["checkpoint"] = {"path": checkpoint_member, **identity}
        (assets / "policy.onnx").write_bytes(checkpoint)
        license_text, identity = _capture_input(source / "UPSTREAM_LICENSE", "license")
        _recorded(manifest, manifest.get("license_sha256"), identity["sha256"], "license")
        consumed["license"] = {"path": "UPSTREAM_LICENSE", **identity}
        (assets / "UPSTREAM_LICENSE").write_bytes(license_text)
        contact = motion["contact"]
        stiffness = np.stack((contact["robot_stiffness"], contact["robot_rot_stiffness"]), axis=2)
        if stiffness.shape != (frames, 2, 2):
            raise InteractionBenchError("Expected two aligned wrist compliance channels")
        np.savez_compressed(
            assets / "compliance.npz", times_s=times, stiffness=stiffness.reshape(-1, 4)
        )
        partner = reference["partner"]
        np.savez_compressed(
            assets / "partner-replay.npz",
            times_s=phase_times,
            configurations=partner["qpos"],
            velocities=partner["qvel"],
        )
        robot = manifest["models"]["robot"]
        initial_q = list(robot["initial_q"])
        initial_q[:2] = (
            np.asarray(partner["qpos"][0][:2]) + np.asarray(manifest["placement_offset"][:2])
        ).tolist()
        springs = _spring_tracks(
            assets, phase_times, contact, motion["robot_motion"], robot["body_names"].index(ANCHOR)
        )
        options = manifest["mujoco_options"]
        expected_fields = {
            "timestep": 0.005,
            "solver": "newton",
            "tolerance": 1e-8,
            "ls_tolerance": 0.01,
            "ccd_iterations": 50,
            "disableflags": [],
            "enableflags": [],
        }
        for key, expected in expected_fields.items():
            if options.get(key) != expected:
                raise InteractionBenchError(
                    f"Unsupported CoDance MuJoCo option {key}: {options.get(key)}"
                )
        generated = {
            path.relative_to(destination).as_posix(): {
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "size_bytes": path.stat().st_size,
            }
            for path in sorted(assets.glob("*.npz"))
        }
        provenance = {
            "schema": PROVENANCE_SCHEMA,
            "kind": "converted",
            "source": {
                "format": manifest["schema"],
                "manifest": {"path": "export.json", **manifest_hash},
                "manifest_canonical_sha256": hashlib.sha256(
                    json_text(manifest).encode()
                ).hexdigest(),
                "upstream_commit": manifest.get("upstream_commit"),
                "clip_name": manifest["clip_name"],
                "files": consumed,
                "models": models,
                "exporter": manifest.get("exporter"),
                "checkpoint_source": manifest.get("checkpoint_source"),
                "export_hash_verification": "verified" if v3 else "not_recorded_by_export",
            },
            "converter": {
                "name": "interactionbench_codance.setup_demo",
                "identity": code_identity("interactionbench_codance.setup_demo"),
                "frames": frames,
                "control_period_ns": CONTROL_PERIOD_NS,
                "simulation_step_ns": SIMULATION_STEP_NS,
                "reference_offset_s": 0.02,
                "placement_offset": manifest["placement_offset"],
                "mujoco_options": options,
                "conventions": CONVENTIONS,
            },
            "targets": {actor: track["model_sha256"] for actor, track in reference.items()},
            "generated_assets": generated,
        }
        write_json(
            destination / "reference.json",
            {
                "schema": REFERENCE_SCHEMA,
                "times_ns": [i * CONTROL_PERIOD_NS for i in range(frames)],
                "actors": reference,
                "provenance": provenance,
            },
        )
        setup_file = destination / "setup.json"
        write_json(
            setup_file,
            {
                "schema": SETUP_SCHEMA,
                "actors": actors,
                "controller": {
                    "name": "codance",
                    "settings": {
                        "checkpoint": "assets/policy.onnx",
                        "compliance": "assets/compliance.npz",
                        "robot": "robot",
                        "partner": "partner",
                        "reference_offset_s": 0.02,
                    },
                },
                "reference": "reference.json",
                "simulation": {
                    "timestep_ns": SIMULATION_STEP_NS,
                    "ticks": (frames - 2) * (CONTROL_PERIOD_NS // SIMULATION_STEP_NS),
                    "sample_every": 4,
                    "name": "codance-mujoco",
                    "settings": {
                        "partner_replay": "assets/partner-replay.npz",
                        "mujoco_options": {
                            "integrator": options["integrator"],
                            "gravity": [0.0, 0.0, -9.81],
                            "solver_iterations": options["iterations"],
                            "ls_iterations": options["ls_iterations"],
                            "cone": options["cone"],
                            "jacobian": options["jacobian"],
                            "impratio": options["impratio"],
                        },
                        "robot_initial_q": initial_q,
                        "robot_initial_v": robot["initial_v"],
                        "spring_effects": springs,
                    },
                },
                "grouping": "together",
            },
        )
    except BaseException:
        shutil.rmtree(destination)
        raise
    return setup_file


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    parser.add_argument("output", type=Path)
    arguments = parser.parse_args()
    try:
        print(setup(arguments.export, arguments.output))
    except (InteractionBenchError, OSError, KeyError, ValueError, TypeError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
