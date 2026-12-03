"""Bundled humanoid assets and exclusive, pinned first-run acquisition."""

import hashlib
import io
import json
import urllib.error
import zipfile
from pathlib import Path

import mujoco
import pytest
from interactionbench_codance import demo

from interactionbench.api import InteractionBenchError
from interactionbench.files import file_hash


def _inputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> bytes:
    assets = tmp_path / "package"
    assets.mkdir()
    bundled, downloaded = b"model input", b"policy input"
    with zipfile.ZipFile(assets / "models.zip", "w") as zipped:
        zipped.writestr("models/robot.xml", bundled)

    def identity(data):
        return {"sha256": hashlib.sha256(data).hexdigest(), "size_bytes": len(data)}

    manifest = {
        "schema": "interactionbench.codance_demo.v1",
        "archive_sha256": file_hash(assets / "models.zip"),
        "bundled": {"models/robot.xml": identity(bundled)},
        "downloads": {
            "policy.onnx": {"url": "https://assets.example/policy", **identity(downloaded)}
        },
    }
    (assets / "manifest.json").write_text(json.dumps(manifest))
    monkeypatch.setattr(demo, "ASSETS", assets)
    return downloaded


def test_verified_acquisition_then_offline_reuse(tmp_path, monkeypatch):
    payload = _inputs(tmp_path, monkeypatch)
    requests = []

    def fetch(request, timeout):
        requests.append(request.full_url)
        return io.BytesIO(payload)

    cache = demo.acquire_export(tmp_path / "cache", opener=fetch)
    assert requests == ["https://assets.example/policy"]
    assert (cache / "models/robot.xml").read_bytes() == b"model input"
    assert (cache / "policy.onnx").read_bytes() == payload
    assert demo.acquire_export(cache, opener=lambda *a, **kw: pytest.fail("offline")) == cache
    (cache / "policy.onnx").write_bytes(b"changed")
    with pytest.raises(InteractionBenchError, match="pinned hash"):
        demo.acquire_export(cache, opener=lambda *a, **kw: pytest.fail("must not overwrite"))
    assert (cache / "policy.onnx").read_bytes() == b"changed"


@pytest.mark.parametrize("failure", ["hash", "size", "network"])
def test_failed_download_never_publishes_partial_inputs(tmp_path, monkeypatch, failure):
    payload = _inputs(tmp_path, monkeypatch)

    def fetch(*args, **kwargs):
        if failure == "network":
            raise urllib.error.URLError("offline")
        return io.BytesIO(b"x" * len(payload) if failure == "hash" else payload + b"extra")

    with pytest.raises(InteractionBenchError, match="pinned hash|pinned size|Cannot download"):
        demo.acquire_export(tmp_path / "cache", opener=fetch)
    assert not (tmp_path / "cache").exists()
    assert not list(tmp_path.glob(".codance-inputs-*"))


def test_bundled_models_are_complete_humanoids_with_notices(tmp_path):
    assets = demo.ASSETS
    manifest = json.loads(assets.joinpath("manifest.json").read_text())
    archive = assets.joinpath("models.zip").read_bytes()
    assert hashlib.sha256(archive).hexdigest() == manifest["archive_sha256"]
    with zipfile.ZipFile(io.BytesIO(archive)) as zipped:
        assert set(zipped.namelist()) == set(manifest["bundled"])
        for name in zipped.namelist():
            target = tmp_path / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(zipped.read(name))
    demo._verify(tmp_path, manifest["bundled"])
    for actor in ("robot", "partner"):
        model = mujoco.MjModel.from_xml_path(str(tmp_path / "models" / actor / "model.xml"))
        assert (model.nq, model.nv) == (36, 35)
        assert model.nmesh > 20
        assert model.body("pelvis").id > 0 and model.body("torso_link").id > 0
    for name in ("CODANCE_LICENSE", "UNITREE_LICENSE", "NOTICE"):
        assert len(assets.joinpath(name).read_text()) > 200
    assert sum(r["size_bytes"] for r in manifest["downloads"].values()) == 6_295_088


def test_missing_godot_is_reported_before_preparation(tmp_path, monkeypatch, capsys):
    def missing():
        raise InteractionBenchError("Install Godot 4")

    monkeypatch.setattr(demo, "_godot", missing)
    monkeypatch.setattr(demo, "prepare_demo", lambda *args: pytest.fail("no preparation"))
    assert demo.main(["--output", str(tmp_path / "demo")]) == 2
    assert "Install Godot 4" in capsys.readouterr().err
