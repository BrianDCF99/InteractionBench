"""OmniRetarget adapter contract tests. The solver is replaced by a scripted worker."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
import pytest
from omni_fixtures import FAKE_WORKER, G1_JOINTS, g1_layout_xml

from interactionbench.api import InteractionBenchError, Model, RetargetRequest
from interactionbench.files import directory_hash, file_hash

# Optional research fixture: omni-reference.json.
_FIXTURE_DIR = Path(os.environ["OMNI_FIXTURE_DIR"]) if "OMNI_FIXTURE_DIR" in os.environ else None
FIXTURE = _FIXTURE_DIR / "omni-reference.json" if _FIXTURE_DIR is not None else None


def _make_model(
    nq: int = 36, nv: int = 35, fingerprint: str = "x", path: Path | None = None
) -> Any:
    return Model(
        path=path or Path("robot.xml"),
        fingerprint=fingerprint,
        nq=nq,
        nv=nv,
        joints=(),
        bodies=(),
        default_configuration=tuple([0.0] * nq),
        quaternion_indices=(3,),
    )


def _make_request(source: Path, models: dict) -> Any:
    return RetargetRequest(source=source, models=MappingProxyType(models))


def _settings(tmp_path: Path, **extra: Any) -> dict[str, Any]:
    holosoma = tmp_path / "holosoma"
    holosoma.mkdir(exist_ok=True)
    (tmp_path / "source_model.xml").write_text("<mujoco/>")
    return {
        "venv_python": sys.executable,
        "holosoma_root": str(holosoma),
        "source_model": str(tmp_path / "source_model.xml"),
        "actor_prefixes": {"a": "p1_", "b": "p2_"},
        **extra,
    }


def _source(tmp_path: Path, frames: int = 3) -> Path:
    joints = [
        "pelvis", "left_hip", "right_hip", "spine1", "left_knee", "right_knee", "spine2",
        "left_ankle", "right_ankle", "spine3", "left_foot", "right_foot", "neck",
        "left_collar", "right_collar", "head", "left_shoulder", "right_shoulder",
        "left_elbow", "right_elbow", "left_wrist", "right_wrist",
    ]  # fmt: skip
    positions = np.zeros((frames, len(joints), 3)).tolist()
    rotations = np.tile([1.0, 0.0, 0.0, 0.0], (frames, len(joints), 1)).tolist()
    document = {
        "schema": "interactionbench.joint-motion.v1",
        "times_ns": [i * 33_333_333 for i in range(frames)],
        "actors": {
            actor: {"joints": joints, "positions": positions, "rotations_wxyz": rotations}
            for actor in ("a", "b")
        },
    }
    path = tmp_path / "source.json"
    path.write_text(json.dumps(document))
    return path


def _g1_models(tmp_path: Path) -> dict[str, Model]:
    mujoco = pytest.importorskip("mujoco")
    models = {}
    for actor in ("a", "b"):
        directory = tmp_path / "models" / actor
        directory.mkdir(parents=True)
        path = directory / "g1.xml"
        path.write_text(g1_layout_xml())
        native = mujoco.MjModel.from_xml_path(str(path))
        models[actor] = _make_model(native.nq, native.nv, directory_hash(path), path)
    return models


@pytest.fixture
def fake_worker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Point the adapter at a scripted worker; the returned callable selects its mode."""
    import interactionbench_omni.adapter as adapter

    script = tmp_path / "fake_worker.py"
    script.write_text(FAKE_WORKER)
    mode = tmp_path / "mode.txt"
    mode.write_text("ok")
    monkeypatch.setattr(adapter, "_WORKER", script)

    def select(value: str) -> None:
        mode.write_text(value)

    return select


# ---------------------------------------------------------------------------
# Settings and source validation (no subprocess)
# ---------------------------------------------------------------------------


def test_prepare_missing_required_settings(tmp_path: Path) -> None:
    from interactionbench_omni.adapter import prepare

    with pytest.raises(InteractionBenchError, match="missing"):
        prepare(
            _make_request(_source(tmp_path), {"a": _make_model(), "b": _make_model()}),
            {"venv_python": "/nonexistent/python"},
            tmp_path,
        )


def test_prepare_unknown_settings_key(tmp_path: Path) -> None:
    from interactionbench_omni.adapter import prepare

    request = _make_request(_source(tmp_path), {"a": _make_model(), "b": _make_model()})
    with pytest.raises(InteractionBenchError, match="unknown"):
        prepare(request, _settings(tmp_path, unexpected_key=True), tmp_path)


@pytest.mark.parametrize("timeout", [0, -1, True, "60", float("inf"), float("nan")])
def test_prepare_rejects_invalid_timeout(tmp_path: Path, timeout: Any) -> None:
    from interactionbench_omni.adapter import prepare

    request = _make_request(_source(tmp_path), {"a": _make_model(), "b": _make_model()})
    with pytest.raises(InteractionBenchError, match="timeout_s"):
        prepare(request, _settings(tmp_path, timeout_s=timeout), tmp_path)


def test_prepare_wrong_actor_count(tmp_path: Path) -> None:
    from interactionbench_omni.adapter import prepare

    request = _make_request(_source(tmp_path), {"a": _make_model()})
    with pytest.raises(InteractionBenchError, match="exactly 2 actors"):
        prepare(request, {**_settings(tmp_path), "actor_prefixes": {"a": "p1_"}}, tmp_path)


def test_prepare_wrong_source_schema(tmp_path: Path) -> None:
    from interactionbench_omni.adapter import prepare

    source = tmp_path / "source.json"
    source.write_text('{"schema":"wrong.schema.v1","times_ns":[0],"actors":{}}')
    request = _make_request(source, {"a": _make_model(), "b": _make_model()})
    with pytest.raises(InteractionBenchError, match="schema"):
        prepare(request, _settings(tmp_path), tmp_path)


def test_prepare_wrong_joint_layout(tmp_path: Path) -> None:
    """A model that loads with nq=36 but renames a canonical joint is rejected."""
    pytest.importorskip("mujoco")
    from interactionbench_omni.adapter import prepare

    models = _g1_models(tmp_path)
    bad = tmp_path / "models" / "a" / "g1.xml"
    bad.write_text(g1_layout_xml(joints=("wrong_joint_name", *G1_JOINTS[1:])))
    request = _make_request(_source(tmp_path), models)
    with pytest.raises(InteractionBenchError, match="joint layout"):
        prepare(request, _settings(tmp_path), tmp_path)


def test_prepare_rejects_unexpected_holosoma_revision(tmp_path: Path) -> None:
    pytest.importorskip("mujoco")
    from interactionbench_omni.adapter import prepare

    settings = _settings(tmp_path)
    holosoma = Path(settings["holosoma_root"])
    git = subprocess.run(["git", "--version"], capture_output=True)
    if git.returncode != 0:
        pytest.skip("git is unavailable")
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@x",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@x",
    }
    subprocess.run(["git", "init", "-q", str(holosoma)], check=True, env=env)
    (holosoma / "README").write_text("not the pinned revision")
    subprocess.run(["git", "-C", str(holosoma), "add", "README"], check=True, env=env)
    subprocess.run(["git", "-C", str(holosoma), "commit", "-q", "-m", "x"], check=True, env=env)
    request = _make_request(_source(tmp_path), _g1_models(tmp_path))
    with pytest.raises(InteractionBenchError, match="expected b739a6cb"):
        prepare(request, settings, tmp_path)


# ---------------------------------------------------------------------------
# Worker protocol handling through a scripted worker
# ---------------------------------------------------------------------------


def test_worker_success_yields_reference_with_diagnostics(
    tmp_path: Path, fake_worker, capsys: pytest.CaptureFixture[str]
) -> None:
    from interactionbench_omni.adapter import PROTOCOL_VERSION, UPSTREAM_COMMIT, prepare

    models = _g1_models(tmp_path)
    reference = prepare(_make_request(_source(tmp_path), models), _settings(tmp_path), tmp_path)
    captured = capsys.readouterr()
    assert captured.out == "", "worker chatter must not reach stdout"
    assert "[omni_worker stdout] progress line" in captured.err
    assert "[omni_worker] warning line" in captured.err
    assert set(reference.tracks) == {"a", "b"}
    assert len(reference.tracks["a"]) == 3
    provenance = dict(reference.provenance)
    assert provenance["protocol_version"] == PROTOCOL_VERSION
    assert provenance["upstream"]["expected_revision"] == UPSTREAM_COMMIT
    assert provenance["upstream"]["verified_revision"] is None
    assert provenance["upstream"]["revision_check"] == "unavailable"
    assert provenance["worker_result"]["status"] == "ok"
    assert provenance["worker_result"]["normalization"] == {"smpl_scale": 1.0}
    assert provenance["settings"]["source_model_sha256"] == file_hash(tmp_path / "source_model.xml")
    assert len(provenance["worker_sha256"]) == 64
    assert provenance["upstream"]["patch_sha256"] is not None


@pytest.mark.parametrize(
    ("mode", "match"),
    [
        ("partial", "solver failed for \\['b'\\]"),
        ("fatal", "worker fatal: cannot import holosoma"),
        ("bad_status", "is not one of"),
        ("no_patch", "compatibility patch"),
        ("wrong_protocol", "protocol 1"),
        ("malformed_arrays", "qpos shape"),
        ("missing_arrays", "did not produce result.npz"),
    ],
)
def test_worker_failures_are_reported(tmp_path: Path, fake_worker, mode: str, match: str) -> None:
    from interactionbench_omni.adapter import prepare

    fake_worker(mode)
    models = _g1_models(tmp_path)
    with pytest.raises(InteractionBenchError, match=match):
        prepare(_make_request(_source(tmp_path), models), _settings(tmp_path), tmp_path)


def test_worker_failure_keeps_diagnostics(tmp_path: Path, fake_worker) -> None:
    from interactionbench_omni.adapter import prepare

    fake_worker("partial")
    models = _g1_models(tmp_path)
    with pytest.raises(InteractionBenchError) as info:
        prepare(_make_request(_source(tmp_path), models), _settings(tmp_path), tmp_path)
    notes = "\n".join(getattr(info.value, "__notes__", []))
    assert '"actor_errors"' in notes and "solver diverged" in notes
    assert "warning line" in notes


def test_worker_timeout(tmp_path: Path, fake_worker) -> None:
    from interactionbench_omni.adapter import prepare

    fake_worker("sleep")
    models = _g1_models(tmp_path)
    with pytest.raises(InteractionBenchError, match="timed out after 0.5s"):
        prepare(
            _make_request(_source(tmp_path), models), _settings(tmp_path, timeout_s=0.5), tmp_path
        )


# ---------------------------------------------------------------------------
# Optional research fixture
# ---------------------------------------------------------------------------


@pytest.mark.external_assets
def test_fixture_reference_parses() -> None:
    """The archived omni-reference.json must load as a valid production Reference."""
    if FIXTURE is None or not FIXTURE.exists():
        pytest.skip(f"Fixture not found: {FIXTURE}")
    from interactionbench.reference import parse_reference

    raw = json.loads(FIXTURE.read_text())
    assert raw.get("schema") == "interactionbench.reference.v1", "wrong schema in fixture"
    assert set(raw.get("actors", {}).keys()) == {"a", "b"}, "fixture must have actors a and b"
    times_ns = raw["times_ns"]
    assert len(times_ns) == 283, f"expected 283 timestamps, got {len(times_ns)}"
    assert times_ns[0] == 0, "first timestamp must be 0"
    nq = len(raw["actors"]["a"]["qpos"][0])
    assert nq == 36, f"expected nq=36, got {nq}"
    models = {
        actor_id: _make_model(nq=nq, nv=35, fingerprint=raw["actors"][actor_id]["model_sha256"])
        for actor_id in ("a", "b")
    }
    ref = parse_reference(raw, models)
    assert ref.times_ns == tuple(times_ns)
    assert set(ref.tracks) == {"a", "b"}
    assert len(ref.tracks["a"]) == 283
    sampled = ref.at(0, models)
    assert set(sampled) == {"a", "b"}
    assert len(sampled["a"].qpos) == 36
