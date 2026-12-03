"""Deterministic ONNX exporter for the two released salsa DD-PPO policies.

Target environment: Python 3.7, Torch 1.10, RLlib 1.8, ONNX 1.13.1 (Linux amd64).
Run inside the ``interactiongraph-local:export`` Docker image with PYTHONPATH=/upstream.

Usage::

    python export_policies.py OUTPUT_DIR [--trace TRACE.json[.gz]]

The exported graph maps obs [N, 1830] float32 -> action [N, 60] float32, where
action = clip(gaussian_mean, action_space.low, action_space.high), matching
RLlib's deterministic compute_action (explore=False, clip_actions=True,
normalize_actions=False, NoFilter).

``--trace`` optionally names a file of reference observation/action pairs. The file is
UTF-8 JSON, gzip-compressed or not (detected by the gzip magic bytes, not the file
name), holding an object with a non-empty ``samples`` array. Each sample is an object
with ``observations`` and ``actions`` maps keyed by ``player1`` and ``player2``; each
observation is a flat list of 1830 numbers and each action a flat list of 60 numbers,
both read as float32. Other keys are ignored. Each action is expected to be the
deterministic policy action for the observation beside it. When a trace is given, the
first sample of each actor is checked against a freshly restored trainer's
``compute_action(explore=False)``, and every sample is checked against the wrapper to
be exported (rtol 1e-5, atol 5e-5). Any mismatch or malformed trace stops the export
before ONNX files are written. The trace file's SHA-256 is recorded in ``export.json``.

Beside the policies the exporter writes ``export.json``
(``interactionbench.salsa-policy-export.v1``): the hashes of this script, the upstream
specification and every checkpoint file it restored, the upstream revision read from the
checkout's ``.git/HEAD`` when it is a detached commit, the library versions, the opset,
the actor-to-policy mapping, the SHA-256 of each written ONNX file, and whether actions
were verified against a trace. The native salsa controller checks a policy against this
record when it is present.
"""

import argparse
import gzip
import hashlib
import json
import platform
import random
import re
from pathlib import Path

import numpy as np
import onnx
import ray
import torch
import yaml
from envs import rllib_env_imitation_interaction_graph_two as salsa
from ray.rllib.agents.ppo import DDPPOTrainer

ROOT = Path("/upstream")
CONFIG_PATH = ROOT / "data/spec/IG/salsa_grasp_scaled_exp01.yaml"
CHECKPOINT = ROOT / "data/checkpoints/SalsaGraspIGScaledExp01/checkpoint_010000/checkpoint-10000"
ACTORS = ("player1", "player2")
OBS_DIM = 1830
ACT_DIM = 60
RTOL = 1e-5
ATOL = 5e-5
OPSET = 13
EXPORT_SCHEMA = "interactionbench.salsa-policy-export.v1"


def sha256_file(path):
    digest = hashlib.sha256()
    with open(str(path), "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def upstream_revision():
    """The commit of a detached upstream checkout, read without a git executable."""
    head = ROOT / ".git" / "HEAD"
    try:
        text = head.read_text().strip()
    except OSError:
        return None
    return text if re.fullmatch(r"[0-9a-f]{40}", text) else None


def checkpoint_files():
    """Every file `trainer.restore` reads for the checkpoint, by name."""
    folder = CHECKPOINT.parent
    return {
        path.name: sha256_file(path)
        for path in sorted(folder.iterdir())
        if path.is_file()
        and (path.name == CHECKPOINT.name or path.name.startswith(CHECKPOINT.name + "."))
    }


def export_manifest(output_dir, policy_ids, trace_path):
    """Record what produced each policy file, using logical upstream-relative paths."""
    revision = upstream_revision()
    return {
        "schema": EXPORT_SCHEMA,
        "exporter": {"file": Path(__file__).name, "sha256": sha256_file(Path(__file__))},
        "upstream": {
            "revision": revision,
            "revision_source": ".git/HEAD" if revision is not None else None,
            "config": {
                "path": CONFIG_PATH.relative_to(ROOT).as_posix(),
                "sha256": sha256_file(CONFIG_PATH),
            },
            "checkpoint": {
                "path": CHECKPOINT.relative_to(ROOT).as_posix(),
                "files": checkpoint_files(),
            },
        },
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "ray": ray.__version__,
            "onnx": onnx.__version__,
            "numpy": np.__version__,
        },
        "opset": OPSET,
        "policy_mapping": dict(policy_ids),
        "policies": {
            pid: {"file": pid + ".onnx", "sha256": sha256_file(output_dir / (pid + ".onnx"))}
            for pid in sorted(set(policy_ids.values()))
        },
        "verification": {
            "trace_sha256": sha256_file(trace_path) if trace_path is not None else None,
            "rtol": RTOL,
            "atol": ATOL,
        },
    }


def seed_everything(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)


def build_config():
    spec = yaml.safe_load(CONFIG_PATH.read_text())
    config = spec["config"]
    env_config = config["env_config"]
    env_config.update(project_dir=str(ROOT), horizon=config["horizon"])
    config["env"] = salsa.env_cls
    config["model"]["custom_model_config"]["project_dir"] = str(ROOT)
    config.update(salsa.config_override(spec))
    config.update(
        num_workers=1,
        num_envs_per_worker=1,
        num_cpus_per_worker=1,
        num_gpus_per_worker=0,
        num_gpus=0,
        remote_worker_envs=False,
        rollout_fragment_length=5,
        sgd_minibatch_size=5,
        train_batch_size=-1,
        callbacks=None,
    )
    return config, env_config.get("share_policy", False)


def make_trainer(config):
    trainer = DDPPOTrainer(env=salsa.env_cls, config=config)
    trainer.restore(str(CHECKPOINT))
    return trainer


class DeterministicPolicy(torch.nn.Module):
    """Wraps an RLlib TorchModelV2: obs -> clipped diagonal Gaussian mean."""

    def __init__(self, model, low, high):
        super().__init__()
        self.model = model
        self.register_buffer("low", torch.as_tensor(low, dtype=torch.float32).reshape(1, -1))
        self.register_buffer("high", torch.as_tensor(high, dtype=torch.float32).reshape(1, -1))

    def forward(self, obs):
        # Bypass ModelV2.__call__ (which requires "obs"); the custom forward
        # reads only obs_flat.
        logits, _ = self.model.forward({"obs_flat": obs}, [], None)
        mean = logits[:, :ACT_DIM]
        return torch.max(torch.min(mean, self.high), self.low)


def load_trace(path):
    raw = Path(path).read_bytes()
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    samples = json.loads(raw.decode("utf-8"))["samples"]
    if not samples:
        raise ValueError("Trace has no samples")
    trace = {}
    for actor in ACTORS:
        obs = np.asarray([row["observations"][actor] for row in samples], dtype=np.float32)
        act = np.asarray([row["actions"][actor] for row in samples], dtype=np.float32)
        if obs.shape[1:] != (OBS_DIM,) or act.shape[1:] != (ACT_DIM,):
            raise ValueError(f"Bad trace shapes for {actor}: {obs.shape} {act.shape}")
        trace[actor] = (obs, act)
    return trace


def report(label, got, expected):
    got = np.asarray(got, dtype=np.float64)
    expected = np.asarray(expected, dtype=np.float64)
    max_diff = float(np.max(np.abs(got - expected))) if got.size else 0.0
    ok = got.shape == expected.shape and np.allclose(got, expected, rtol=RTOL, atol=ATOL)
    status = "OK" if ok else "FAIL"
    print(f"{label}: max abs diff {max_diff:.3e} -> {status}", flush=True)
    if not ok:
        raise AssertionError(f"{label} mismatch (max abs diff {max_diff:.3e})")


def build_wrapper(policy):
    space = policy.action_space
    if tuple(space.shape) != (ACT_DIM,):
        raise ValueError(f"Unexpected action space shape {space.shape}")
    obs_shape = getattr(policy.observation_space, "shape", None)
    if obs_shape is not None and int(np.prod(obs_shape)) != OBS_DIM:
        raise ValueError(f"Unexpected observation shape {obs_shape}")
    model = policy.model
    model.eval()
    model.to("cpu")
    wrapper = DeterministicPolicy(model, space.low, space.high).eval()
    with torch.no_grad():
        probe = torch.zeros(2, OBS_DIM)
        logits, _ = model.forward({"obs_flat": probe}, [], None)
        if tuple(logits.shape) != (2, 2 * ACT_DIM):
            raise ValueError(f"Unexpected logits shape {tuple(logits.shape)}")
    return wrapper


def run_wrapper(wrapper, obs):
    with torch.no_grad():
        return wrapper(torch.from_numpy(obs)).numpy()


def export_onnx(wrapper, path):
    dummy = torch.zeros(1, OBS_DIM, dtype=torch.float32)
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (dummy,),
            str(path),
            export_params=True,
            opset_version=OPSET,
            do_constant_folding=True,
            input_names=["obs"],
            output_names=["action"],
            dynamic_axes={"obs": {0: "batch"}, "action": {0: "batch"}},
        )
    model = onnx.load(str(path))
    onnx.checker.check_model(model)
    inp = model.graph.input[0].type.tensor_type.shape.dim
    out = model.graph.output[0].type.tensor_type.shape.dim
    if inp[1].dim_value != OBS_DIM or out[1].dim_value != ACT_DIM:
        raise ValueError("Exported ONNX has unexpected I/O widths")
    print(f"Wrote {path} (onnx checker OK)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("output_dir", type=Path)
    parser.add_argument(
        "--trace",
        type=Path,
        default=None,
        help=(
            "optional JSON (or gzipped JSON) object whose non-empty 'samples' array holds "
            "per-sample 'observations' and 'actions' maps for player1 and player2 "
            "(1830 and 60 float32 values); exported actions are verified against it"
        ),
    )
    args = parser.parse_args()

    seed_everything(0)
    trace = load_trace(args.trace) if args.trace else None
    config, share = build_config()
    policy_ids = {actor: salsa.policy_mapping_fn(actor, share) for actor in ACTORS}
    print("Policy mapping:", policy_ids, flush=True)

    ray.init(num_cpus=3, include_dashboard=False)
    try:
        if trace is not None:
            # Verify first action against a fresh trainer restore.
            fresh = make_trainer(config)
            for actor in ACTORS:
                obs, act = trace[actor]
                got = fresh.compute_action(obs[0], policy_id=policy_ids[actor], explore=False)
                report(f"{actor} fresh trainer compute_action vs trace[0]", got, act[0])
            fresh.stop()

        trainer = make_trainer(config)
        wrappers = {}
        for pid in sorted(set(policy_ids.values())):
            wrappers[pid] = build_wrapper(trainer.get_policy(pid))

        if trace is not None:
            for actor in ACTORS:
                obs, act = trace[actor]
                got = run_wrapper(wrappers[policy_ids[actor]], obs)
                report(f"{actor} wrapper vs trace ({len(act)} actions)", got, act)

        args.output_dir.mkdir(parents=True, exist_ok=True)
        for pid, wrapper in sorted(wrappers.items()):
            seed_everything(0)
            export_onnx(wrapper, args.output_dir / (f"{pid}.onnx"))
        trainer.stop()
        manifest = export_manifest(args.output_dir, policy_ids, args.trace)
        (args.output_dir / "export.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )
        print("Wrote", args.output_dir / "export.json", flush=True)
    finally:
        ray.shutdown()


if __name__ == "__main__":
    main()
