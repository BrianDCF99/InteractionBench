"""Static scenes without a simulation engine: contracts, discovery, persistence, export."""

import hashlib
import io
import json
import shutil
import subprocess
import sys
import zipfile
from importlib.metadata import EntryPoint, entry_points
from pathlib import Path
from typing import Any

import pytest
from core_fixtures import fake_setup
from scene_fixtures import (
    box,
    glb_bytes,
    install,
    physical_document,
    room_asset,
    scene_folder,
    simulation_spy,
    visual_document,
    with_scene,
    write_glb,
)

from interactionbench import cli, plugins
from interactionbench.api import InteractionBenchError
from interactionbench.execution import execute, prepare, run_attempt
from interactionbench.files import file_hash, read_json, write_json
from interactionbench.outcomes import OUTCOME_FILE, OutcomeReader, inspect_outcome, read_attempt
from interactionbench.scenes import (
    Material,
    PhysicalScene,
    check_scene_document,
    fetch_scene_assets,
    parse_physical_scene,
    parse_visual_scene,
    resolve_scene,
)
from interactionbench.setup import Plugin, SceneSelection, load_setup
from interactionbench.viewer import export_replay


def scene_setup(root: Path, **parts: Any) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    block = scene_folder(root, **parts)
    return with_scene(fake_setup(root, ticks=6), block)


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------


def test_core_scene_providers_are_installed_entry_points() -> None:
    expected = {
        "interactionbench.physical_scenes": {"flat-floor", "file"},
        "interactionbench.visual_scenes": {"file"},
    }
    for group, names in expected.items():
        registered = {point.name: point for point in entry_points(group=group)}
        assert names <= set(registered), group
        for name in names:
            assert callable(registered[name].load())
            assert registered[name].value.startswith("interactionbench.scenes:")


def test_missing_scene_provider_is_reported(tmp_path: Path) -> None:
    selection = SceneSelection(Plugin("no-such-room", {}), None)
    with pytest.raises(InteractionBenchError, match="physical_scenes plugin 'no-such-room'"):
        resolve_scene(selection, tmp_path)


def test_a_user_provider_composes_with_a_core_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A third-party physical provider and the core visual file provider, chosen separately."""
    real = plugins.entry_points
    group = "interactionbench.physical_scenes"
    user = EntryPoint("pillar-room", "scene_fixtures:pillar_room", group)

    def discover(*, group: str, name: str) -> tuple[Any, ...]:
        found = tuple(real(group=group, name=name))
        return found + ((user,) if (group, name) == (user.group, user.name) else ())

    assert discover(group=group, name="pillar-room") == (user,)

    monkeypatch.setattr(plugins, "entry_points", discover)
    path = scene_setup(tmp_path / "setup", visual=visual_document())
    document = read_json(path)
    document["scene"]["physical"] = {"name": "pillar-room"}
    path.unlink()
    write_json(path, document)

    calls: list[dict[str, Any]] = []
    install(monkeypatch, simulation_spy(calls, ("box", "sphere")))
    with prepare(path) as prepared:
        assert prepared.scene is not None
        physical = calls[0]["physical_scene"]
        assert isinstance(physical, PhysicalScene)
        assert [item.shape.kind for item in physical.objects] == ["sphere"]
        record = prepared.scene.document()
        assert record["physical"]["provider"]["name"] == "pillar-room"
        assert record["visual"]["provider"]["name"] == "file"
        assert record["visual"]["provider"]["distribution"]["name"] == "interactionbench"

    calls.clear()
    install(monkeypatch, simulation_spy(calls, ("box",)))
    with pytest.raises(InteractionBenchError, match=r"cannot realize static sphere.*pillar"):
        prepare(path)
    assert calls == []


# ---------------------------------------------------------------------------
# Data contracts
# ---------------------------------------------------------------------------


def _object(document: dict[str, Any]) -> dict[str, Any]:
    return document["objects"][0]


PHYSICAL_CASES = {
    "negative friction": (
        lambda d: d["materials"]["floor"].update(sliding_friction=-0.1),
        "at least 0",
    ),
    "zero extent": (lambda d: _object(d)["shape"].update(half_extents=[0, 1, 1]), "positive"),
    "non-unit orientation": (lambda d: _object(d).update(orientation=[1, 1, 0, 0]), "unit WXYZ"),
    "unsupported kind": (lambda d: _object(d)["shape"].update(kind="mesh"), "Shape kind"),
    "missing size": (lambda d: _object(d).update(shape={"kind": "sphere"}), "needs radius"),
    "extra size": (
        lambda d: _object(d).update(shape={"kind": "sphere", "radius": 1, "half_length": 1}),
        "does not take",
    ),
    "duplicate id": (lambda d: d["objects"].append(dict(_object(d))), "Duplicate static"),
    "unknown material": (lambda d: _object(d).update(material="glass"), "unknown material"),
    "visual claim": (lambda d: _object(d).update(collision=False), "collision must be true"),
    "other axes": (lambda d: d.update(coordinates="y_up"), "coordinates"),
    "boolean number": (lambda d: _object(d).update(position=[True, 0, 0]), "finite number"),
    "far away": (lambda d: _object(d).update(position=[1e9, 0, 0]), "at most"),
    "unknown field": (lambda d: _object(d).update(mass=3), "unknown"),
    "unknown floor material": (lambda d: d.update(floor={"material": "ice"}), "floor material"),
}


@pytest.mark.parametrize("case", sorted(PHYSICAL_CASES))
def test_physical_contract_rejects(case: str) -> None:
    document = physical_document(objects=[box("wall", [1, 0, 0.5], [0.05, 1, 0.5])])
    parse_physical_scene(json.loads(json.dumps(document)))
    mutate, message = PHYSICAL_CASES[case]
    mutate(document)
    with pytest.raises(InteractionBenchError, match=message):
        parse_physical_scene(document)


def test_typed_contract_rejects_nonfinite_values() -> None:
    with pytest.raises(InteractionBenchError, match="finite"):
        Material(float("nan"))
    with pytest.raises(InteractionBenchError, match="finite"):
        Material(1.0, float("inf"))


VISUAL_CASES = {
    "parent path": (lambda a, d: a.update(file="../room.glb"), "without '..'"),
    "absolute path": (lambda a, d: a.update(file="/srv/room.glb"), "without '..'"),
    "script or other format": (lambda a, d: a.update(file="room.tscn"), ".glb or .gltf"),
    "duplicate file": (
        lambda a, d: d["assets"].append({**a, "id": "copy", "file": a["file"].upper()}),
        "Duplicate asset file",
    ),
    "no license": (lambda a, d: a.pop("license"), "missing"),
    "collision claim": (lambda a, d: a.update(collision=True), "collision must be false"),
    "bad color": (lambda a, d: d["floor"].update(color="red"), "#RRGGBB"),
    "bad up axis": (lambda a, d: a.update(up_axis="x"), "up_axis"),
    "directional without direction": (
        lambda a, d: d["lights"][0].pop("direction"),
        "direction",
    ),
    "plain http": (lambda a, d: a.update(source_url="http://example.org/r.glb"), "https"),
    "bad digest": (lambda a, d: a.update(sha256="ABC"), "hex digits"),
    "format mismatch": (lambda a, d: a.update(format="gltf"), "format must be glb"),
    "zero scale": (lambda a, d: a.update(scale=[1, 0, 1]), "positive"),
}


@pytest.mark.parametrize("case", sorted(VISUAL_CASES))
def test_visual_contract_rejects(tmp_path: Path, case: str) -> None:
    document = visual_document(assets=[room_asset()])
    parse_visual_scene(json.loads(json.dumps(document)), tmp_path)
    mutate, message = VISUAL_CASES[case]
    mutate(document["assets"][0], document)
    with pytest.raises(InteractionBenchError, match=message):
        parse_visual_scene(document, tmp_path)


def test_setup_scene_block_is_validated(tmp_path: Path) -> None:
    base = read_json(fake_setup(tmp_path))
    for block, message in (({}, "physical part, a visual part"), ({"sky": {}}, "unknown")):
        path = tmp_path / f"bad-{len(message)}.json"
        write_json(path, {**base, "scene": block})
        with pytest.raises(InteractionBenchError, match=message):
            load_setup(path)
    path = tmp_path / "good.json"
    write_json(path, {**base, "scene": {"visual": {"name": "file", "settings": {"file": "v"}}}})
    selection = load_setup(path).scene
    assert selection == SceneSelection(None, Plugin("file", {"file": "v"}))


# ---------------------------------------------------------------------------
# Resolution and identity
# ---------------------------------------------------------------------------


def _resolve(root: Path, physical: dict[str, Any], visual: dict[str, Any], glb: bytes):
    block = scene_folder(root, physical=physical, visual=visual, glb=glb)
    selection = SceneSelection(
        Plugin("file", block["physical"]["settings"]), Plugin("file", block["visual"]["settings"])
    )
    return resolve_scene(selection, root)


def test_identity_is_per_part_independent_and_free_of_machine_paths(tmp_path: Path) -> None:
    physical = physical_document(objects=[box("wall", [1, 0, 0.5], [0.05, 1, 0.5])])
    visual = visual_document(assets=[room_asset()])
    first = _resolve(tmp_path / "a", physical, visual, glb_bytes())
    elsewhere = _resolve(tmp_path / "somewhere" / "else", physical, visual, glb_bytes())
    assert first is not None and elsewhere is not None
    assert first.identity() == elsewhere.identity()
    text = json.dumps(first.document())
    assert str(tmp_path) not in text and "room/room.glb" in text

    white = visual_document(color="#ffffff", assets=[room_asset()])
    grippy = physical_document(floor_friction=0.3, objects=physical["objects"])
    recolored = _resolve(tmp_path / "b", physical, white, glb_bytes())
    regripped = _resolve(tmp_path / "c", grippy, visual, glb_bytes())
    remeshed = _resolve(tmp_path / "d", physical, visual, glb_bytes(width=2.0))
    assert recolored and regripped and remeshed
    ident = first.identity()
    assert recolored.identity()["physical_sha256"] == ident["physical_sha256"]
    assert recolored.identity()["visual_sha256"] != ident["visual_sha256"]
    assert regripped.identity()["visual_sha256"] == ident["visual_sha256"]
    assert regripped.identity()["physical_sha256"] != ident["physical_sha256"]
    assert remeshed.identity()["visual_sha256"] != ident["visual_sha256"]
    # Each object's role is explicit: physical objects collide, visual items never do.
    document = first.document()
    assert all(item["collision"] for item in document["physical"]["scene"]["objects"])
    visual_items = document["visual"]["scene"]["shapes"] + document["visual"]["scene"]["assets"]
    assert not any(item["collision"] for item in visual_items)


def _external_gltf() -> bytes:
    return json.dumps(
        {"asset": {"version": "2.0"}, "buffers": [{"uri": "room.bin", "byteLength": 36}]}
    ).encode()


ASSET_FAILURES = {
    "missing": (None, {}, "is missing"),
    "pinned digest": (glb_bytes(), {"sha256": "0" * 64}, "pins"),
    "truncated": (glb_bytes()[:30], {}, "not a valid GLB"),
    "not gltf": (b"glTF" + b"\0" * 40, {}, "not a valid GLB"),
    "external file": (_external_gltf(), {"file": "room/room.gltf"}, "external file"),
}


@pytest.mark.parametrize("case", sorted(ASSET_FAILURES))
def test_bad_assets_fail_preparation_before_any_simulation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    data, extra, message = ASSET_FAILURES[case]
    path = scene_setup(tmp_path, visual=visual_document(assets=[room_asset(**extra)]), glb=data)
    calls: list[dict[str, Any]] = []
    install(monkeypatch, simulation_spy(calls))
    with pytest.raises(InteractionBenchError, match=message):
        prepare(path)
    assert calls == []


def test_symlinked_asset_is_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = scene_setup(tmp_path, visual=visual_document(assets=[room_asset()]))
    target = write_glb(tmp_path / "elsewhere.glb")
    link = tmp_path / "scene" / "room" / "room.glb"
    link.parent.mkdir(parents=True)
    link.symlink_to(target)
    install(monkeypatch, simulation_spy([]))
    with pytest.raises(InteractionBenchError, match="symlink"):
        prepare(path)


def test_unsupported_engine_combinations_fail_before_construction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sphere = {"id": "ball", "shape": {"kind": "sphere", "radius": 0.2}, "material": "wall"}
    physical = physical_document(objects=[box("wall", [1, 0, 0.5], [0.05, 1, 0.5]), sphere])
    path = scene_setup(tmp_path, physical=physical, visual=visual_document())

    calls: list[dict[str, Any]] = []
    install(monkeypatch, simulation_spy(calls))
    with pytest.raises(InteractionBenchError, match="does not realize physical scenes"):
        prepare(path)
    install(monkeypatch, simulation_spy(calls, ("box",)))
    with pytest.raises(InteractionBenchError, match=r"static sphere.*\['ball'\].*lose"):
        prepare(path)
    assert calls == []

    # The failure is a preparation receipt with diagnostics; no database is opened.
    install(monkeypatch, simulation_spy(calls))
    with pytest.raises(InteractionBenchError):
        run_attempt(path, "unsupported")
    outcome = tmp_path / "runs" / "unsupported"
    receipt = read_attempt(outcome)
    assert receipt is not None and receipt["status"] == "failed"
    assert receipt["phase"] == "prepare"
    assert "does not realize physical scenes" in receipt["failure"]["message"]
    assert (outcome / "diagnostics.log").is_file()
    assert not (outcome / OUTCOME_FILE).exists()
    assert inspect_outcome(outcome)["classification"] == "initialization_failed"

    # A simulation without the declaration still serves a visual-only scene, unchanged.
    visual_only = scene_setup(tmp_path / "visual", visual=visual_document())
    install(monkeypatch, simulation_spy(calls))
    with prepare(visual_only) as prepared:
        assert prepared.scene is not None and prepared.scene.physical is None
    assert calls == [{}]
    install(monkeypatch, simulation_spy(calls, ("box", "sphere")))
    with prepare(path):
        assert isinstance(calls[-1]["physical_scene"], PhysicalScene)


# ---------------------------------------------------------------------------
# Persistence, export, and inspection
# ---------------------------------------------------------------------------


def test_scene_is_saved_exported_and_verified_after_the_source_disappears(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "setup"
    path = scene_setup(
        root,
        physical=physical_document(objects=[box("wall", [1, 0, 0.5], [0.05, 1, 0.5])]),
        visual=visual_document(assets=[room_asset()]),
        glb=glb_bytes(),
    )
    source = root / "scene" / "room" / "room.glb"
    digest = file_hash(source)
    install(monkeypatch, simulation_spy([], ("box",)))
    with prepare(path) as prepared:
        assert prepared.scene is not None
        identity = prepared.scene.identity()
        outcome, result = execute(prepared, "saved")
    assert result["status"] == "completed"
    assert file_hash(source) == digest, "the source asset must only be read"
    manifest, _ = OutcomeReader(outcome).metadata()
    assert {key: manifest["scene"][key] for key in identity} == identity
    assert manifest["scene"]["assets"] == {"room/room.glb": digest}
    assert {"physical_scene", "visual_scene"} <= set(manifest["plugins"])
    assert file_hash(outcome / "scene" / "assets" / "room" / "room.glb") == digest

    # The setup's scene folder disappears and the outcome moves elsewhere.
    shutil.rmtree(root / "scene")
    moved = tmp_path / "archive" / "saved"
    moved.parent.mkdir()
    shutil.move(outcome, moved)
    report = inspect_outcome(moved)["scene"]
    assert report["status"] == "verified" and report["assets"] == 1
    assert report["visual_sha256"] == identity["visual_sha256"]

    replay = tmp_path / "export" / "replay.json"
    replay.parent.mkdir()
    export_replay(moved, replay)
    document = read_json(replay)
    assert document["schema"] == "interactionbench.replay.v2"
    assert document["scene"] == read_json(moved / "scene" / "scene.json")
    assert document["scene_assets"] == "replay.assets"
    with pytest.raises(InteractionBenchError, match="overwrite"):
        export_replay(moved, replay)

    # The exported replay is portable: it travels with its asset folder only.
    portable = tmp_path / "portable"
    shutil.move(replay.parent, portable)
    saved = check_scene_document(document["scene"], portable / document["scene_assets"])
    assert saved.identity() == identity
    (portable / "replay.assets" / "room" / "room.glb").write_bytes(glb_bytes(width=5.0))
    with pytest.raises(InteractionBenchError, match="corrupt"):
        check_scene_document(document["scene"], portable / "replay.assets")

    # A damaged outcome copy is reported by inspect and refused by export.
    (moved / "scene" / "assets" / "room" / "room.glb").write_bytes(b"glTF broken")
    assert inspect_outcome(moved)["scene"]["status"] == "invalid"
    with pytest.raises(InteractionBenchError, match="corrupt"):
        export_replay(moved, tmp_path / "again.json")


def test_an_asset_changed_after_resolution_fails_initialization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = scene_setup(tmp_path, visual=visual_document(assets=[room_asset()]), glb=glb_bytes())
    factory = simulation_spy([])
    install(monkeypatch, factory)
    with prepare(path) as prepared:
        (tmp_path / "scene" / "room" / "room.glb").write_bytes(glb_bytes(width=4.0))
        with pytest.raises(InteractionBenchError, match="changed after"):
            execute(prepared, "mutated")
    outcome = tmp_path / "runs" / "mutated"
    receipt = read_attempt(outcome)
    assert receipt is not None and receipt["phase"] == "initialize"
    assert receipt["cleanup"] == {"status": "closed"}
    assert factory.built[0].closed
    assert not (outcome / OUTCOME_FILE).exists()


def test_no_scene_keeps_outcome_replay_and_inspection_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = fake_setup(tmp_path, ticks=4)
    calls: list[dict[str, Any]] = []
    install(monkeypatch, simulation_spy(calls))
    announced: list[dict[str, Any]] = []
    with prepare(path) as prepared:
        assert prepared.scene is None
        outcome, _ = execute(prepared, "plain", announce_scene=announced.append)
    assert calls == [{}]
    assert announced == [{"scene": None, "scene_assets": None}]
    manifest, _ = OutcomeReader(outcome).metadata()
    assert "scene" not in manifest
    assert set(manifest["plugins"]) == {"controller", "simulation", "retargeter"}
    assert not (outcome / "scene").exists()
    assert "scene" not in inspect_outcome(outcome)
    export_replay(outcome, tmp_path / "replay.json")
    document = read_json(tmp_path / "replay.json")
    assert document["schema"] == "interactionbench.replay.v1"
    assert set(document) == {
        "schema",
        "run_id",
        "execution_status",
        "coordinates",
        "pose_layout",
        "frames",
    }
    assert not (tmp_path / "replay.assets").exists()


def test_scene_announcement_points_at_the_saved_copies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = scene_setup(tmp_path, visual=visual_document(assets=[room_asset()]), glb=glb_bytes())
    install(monkeypatch, simulation_spy([]))
    order: list[str] = []
    announced: list[dict[str, Any]] = []

    def announce(message: dict[str, Any]) -> None:
        order.append("scene")
        announced.append(message)

    with prepare(path) as prepared:
        outcome, _ = execute(
            prepared, "live", announce_scene=announce, publish=lambda f: order.append("frame")
        )
    assert order[0] == "scene" and order.count("scene") == 1 and "frame" in order
    (message,) = announced
    assert message["scene"] == read_json(outcome / "scene" / "scene.json")
    assets = Path(message["scene_assets"])
    assert assets.is_absolute() and assets == (outcome / "scene" / "assets").resolve()
    check_scene_document(message["scene"], assets)


def test_check_scene_command_resolves_without_a_simulation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    path = scene_setup(tmp_path, physical=physical_document(), visual=visual_document())
    calls: list[dict[str, Any]] = []
    supported = simulation_spy(calls, ("box",))
    # check-scene shares preparation's support check, so it sees the same factory lookup.
    monkeypatch.setattr("interactionbench.execution.simulation_factory", lambda plugin: supported)
    monkeypatch.setattr(sys, "argv", ["interactionbench", "check-scene", str(path)])
    assert cli.main() == 0
    report = json.loads(capsys.readouterr().out)
    assert report["identity"]["physical_sha256"] and report["identity"]["visual_sha256"]
    assert calls == [], "checking a scene never builds the simulation"

    unsupported = simulation_spy(calls)
    monkeypatch.setattr("interactionbench.execution.simulation_factory", lambda plugin: unsupported)
    assert cli.main() == 2
    assert "does not realize physical scenes" in capsys.readouterr().err
    broken = tmp_path / "broken.json"
    write_json(broken, {**read_json(path), "scene": {"visual": {"name": "x"}}})
    monkeypatch.setattr(sys, "argv", ["interactionbench", "check-scene", str(broken)])
    assert cli.main() == 2
    assert "visual_scenes plugin 'x' is not installed" in capsys.readouterr().err


def test_scene_modules_stay_engine_free() -> None:
    code = (
        "import sys, interactionbench.scenes, interactionbench.viewer, "
        "interactionbench.execution, interactionbench.outcomes;"
        "loaded = [m for m in ('mujoco', 'onnxruntime', 'websockets') if m in sys.modules];"
        "assert not loaded, loaded"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


# ---------------------------------------------------------------------------
# Pinned downloads
# ---------------------------------------------------------------------------


class Server:
    def __init__(self, payloads: dict[str, bytes]) -> None:
        self.payloads = payloads
        self.requests: list[str] = []

    def __call__(self, request: Any, timeout: float) -> io.BytesIO:
        self.requests.append(request.full_url)
        return io.BytesIO(self.payloads[request.full_url])


def _remote_scene(folder: Path, **asset: Any) -> Path:
    document = visual_document(assets=[room_asset(**asset)])
    path = folder / "visual.json"
    write_json(path, document)
    return path


def test_fetch_downloads_only_pinned_bytes_and_never_overwrites(tmp_path: Path) -> None:
    data = glb_bytes()
    url = "https://assets.example/room.glb"
    digest = hashlib.sha256(data).hexdigest()
    scene_file = _remote_scene(tmp_path / "a", source_url=url, sha256=digest)
    target = tmp_path / "a" / "room" / "room.glb"
    server = Server({url: data})
    assert fetch_scene_assets(scene_file, opener=server) == [target]
    assert target.read_bytes() == data
    assert fetch_scene_assets(scene_file, opener=server) == []
    assert server.requests == [url]

    target.write_bytes(glb_bytes(width=2.0))
    with pytest.raises(InteractionBenchError, match="move it away"):
        fetch_scene_assets(scene_file, opener=server)
    assert target.read_bytes() == glb_bytes(width=2.0)

    other = _remote_scene(tmp_path / "b", source_url=url, sha256="1" * 64)
    with pytest.raises(InteractionBenchError, match="expected 1111"):
        fetch_scene_assets(other, opener=server)
    assert not (tmp_path / "b" / "room" / "room.glb").exists()
    assert list((tmp_path / "b" / "room").iterdir()) == []

    unpinned = _remote_scene(tmp_path / "c", source_url=url)
    with pytest.raises(InteractionBenchError, match="pinned sha256"):
        fetch_scene_assets(unpinned, opener=server)


def test_fetch_extracts_a_pinned_archive_member(tmp_path: Path) -> None:
    data = glb_bytes()
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("pack/LICENSE.txt", "terms")
        bundle.writestr("pack/room.glb", data)
    url = "https://assets.example/pack.zip"
    scene_file = _remote_scene(
        tmp_path,
        source_url=url,
        sha256=hashlib.sha256(data).hexdigest(),
        archive_sha256=hashlib.sha256(archive.getvalue()).hexdigest(),
        archive_member="pack/room.glb",
    )
    (fetched,) = fetch_scene_assets(scene_file, opener=Server({url: archive.getvalue()}))
    assert fetched.read_bytes() == data
