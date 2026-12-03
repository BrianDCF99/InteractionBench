"""Scene bundles chosen at run time: one command, an unmodified setup, and pinned assets.

Everything here runs without a simulation engine or a live viewer; MuJoCo, live, and
Godot checks of the same flow live in test_scene_mujoco.py, test_scene_live.py, and
test_viewers.py.
"""

import hashlib
import io
import json
import os
import ssl
import stat
import struct
import subprocess
import sys
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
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
)

from interactionbench import cli
from interactionbench.api import InteractionBenchError
from interactionbench.execution import execute, prepare, run_attempt
from interactionbench.files import file_hash, read_json, write_json
from interactionbench.outcomes import OUTCOME_FILE, OutcomeReader, inspect_outcome, read_attempt
from interactionbench.scenes import (
    ASSET_CACHE,
    BUNDLE_SCHEMA,
    AssetFetch,
    PhysicalScene,
    check_asset_container,
    choose_scene,
    https_open,
    load_scene_bundle,
    parse_physical_scene,
    parse_visual_scene,
    resolve_scene,
)
from interactionbench.setup import SETUP_SCHEMA, Plugin, SceneSelection, load_setup

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
URL = "https://assets.example/room.glb"
WALL = box("wall", [1, 0, 0.5], [0.05, 1, 0.5])


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_bundle(
    root: Path,
    *,
    physical: dict[str, Any] | None = None,
    visual: dict[str, Any] | None = None,
    glb: bytes | None = None,
    name: str = "test_room",
) -> Path:
    """A bundle folder: scene documents, optional local GLBs, and bundle.json."""
    root.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {"schema": BUNDLE_SCHEMA, "name": name}
    if physical is not None:
        write_json(root / "physical.json", physical)
        manifest["physical"] = {"name": "file", "settings": {"file": "physical.json"}}
    if visual is not None:
        if glb is not None:
            for asset in visual["assets"]:
                target = root / asset["file"]
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(glb)
        write_json(root / "visual.json", visual)
        manifest["visual"] = {"name": "file", "settings": {"file": "visual.json"}}
    write_json(root / "bundle.json", manifest)
    return root


def remote_visual(data: bytes | None = None, **asset: Any) -> dict[str, Any]:
    digest = hashlib.sha256(data if data is not None else glb_bytes()).hexdigest()
    pinned = {"sha256": digest, "source_url": URL, **asset}
    return visual_document(assets=[room_asset(**pinned)])


def contents(root: Path) -> dict[str, bytes]:
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def setup_files(setup: Path) -> dict[str, bytes]:
    """Every file of the setup's folder outside its runs folder."""
    return {k: v for k, v in contents(setup.parent).items() if not k.startswith("runs/")}


class Server:
    def __init__(self, payload: bytes) -> None:
        self.payload = payload
        self.requests: list[str] = []

    def __call__(self, request: Any, timeout: float) -> io.BytesIO:
        self.requests.append(request.full_url)
        return io.BytesIO(self.payload)


def serve(monkeypatch: pytest.MonkeyPatch, payload: bytes) -> Server:
    """Answer the default opener used by run-time fetches."""
    server = Server(payload)
    monkeypatch.setattr("interactionbench.scenes.https_open", server)
    return server


def never(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: Any, **kwargs: Any) -> None:
        pytest.fail("nothing may be downloaded here")

    monkeypatch.setattr("interactionbench.scenes.https_open", refuse)


@contextmanager
def read_only(root: Path) -> Iterator[None]:
    """Make a folder tree read-only, as an installed bundle would be."""
    paths = [root, *root.rglob("*")]
    modes = {path: path.stat().st_mode for path in paths}
    for path in sorted(paths, key=lambda p: len(p.parts), reverse=True):
        path.chmod(modes[path] & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
    try:
        yield
    finally:
        for path in sorted(paths, key=lambda p: len(p.parts)):
            path.chmod(modes[path])


def outcome_files(outcome: Path) -> dict[str, Any]:
    manifest, result = OutcomeReader(outcome).metadata()
    return {"manifest": manifest, "result": result, "attempt": read_attempt(outcome)}


def tracking_factory(shapes: tuple[str, ...] | None = ("box", "sphere")) -> Any:
    """A simulation spy that also keeps the directory and models it was given."""
    calls: list[dict[str, Any]] = []
    inner = simulation_spy(calls, shapes)
    seen: list[tuple[Path, dict[str, Path]]] = []

    def factory(actors: Any, timestep_ns: int, seed: int, settings: Any, root: Path, **part: Any):
        seen.append((root, {name: actor.model for name, actor in actors.items()}))
        return inner(actors, timestep_ns, seed, settings, root, **part)

    if shapes is not None:
        factory.physical_scene_shapes = shapes  # type: ignore[attr-defined]
    factory.calls = calls  # type: ignore[attr-defined]
    factory.seen = seen  # type: ignore[attr-defined]
    return factory


# ---------------------------------------------------------------------------
# The one-command flow
# ---------------------------------------------------------------------------


def test_one_command_runs_an_unmodified_setup_in_an_external_bundle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    setup_dir = tmp_path / "setup"
    setup_dir.mkdir()
    setup = fake_setup(setup_dir, ticks=6)
    bundle = make_bundle(
        tmp_path / "downloads" / "room",
        physical=physical_document(floor_friction=0.7, objects=[WALL]),
        visual=visual_document(assets=[room_asset()]),
        glb=glb_bytes(),
    )
    # A decoy beside the bundle's documents: models must still come from the setup.
    (bundle / "robot.xml").write_text("<not-the-setup-model/>")
    original_setup, original_bundle = setup_files(setup), contents(bundle)
    factory = tracking_factory()
    install(monkeypatch, factory)
    never(monkeypatch)

    argv = ["interactionbench", "run", str(setup), "--scene", str(bundle), "--run-id", "room"]
    monkeypatch.setattr(sys, "argv", argv)
    assert cli.main() == 0
    printed = json.loads(capsys.readouterr().out)
    outcome = Path(printed["outcome"])
    assert printed["result"]["status"] == "completed"
    assert outcome == (setup_dir / "runs" / "room").resolve()

    # No setup was written, edited, or copied, and the bundle was only read.
    assert setup_files(setup) == original_setup
    assert sorted(p.name for p in setup_dir.iterdir()) == ["robot.xml", "runs", "setup.json"]
    assert contents(bundle) == original_bundle
    assert sorted(p.name for p in (setup_dir / "runs").iterdir()) == ["room"]

    # Setup paths still resolve against the setup; scene files against the bundle.
    ((root, models),) = factory.seen
    assert root == setup_dir.resolve()
    assert models == {"solo": (setup_dir / "robot.xml").resolve()}
    (call,) = factory.calls
    assert isinstance(call["physical_scene"], PhysicalScene)
    assert call["physical_scene"].materials["floor"].sliding_friction == 0.7

    saved = outcome_files(outcome)
    manifest = saved["manifest"]
    assert manifest["setup"] == read_json(setup), "the manifest keeps the setup as written"
    assert manifest["setup_sha256"] == file_hash(setup)
    selection = manifest["scene_selection"]
    assert selection["origin"] == "bundle" and selection["setup_scene"] is None
    assert selection["bundle"]["name"] == "test_room"
    assert selection["bundle"]["manifest"] == read_json(bundle / "bundle.json")
    assert {"physical_scene", "visual_scene"} <= set(manifest["plugins"])
    expected = resolve_scene(load_scene_bundle(bundle).selection, bundle.resolve())
    assert expected is not None
    assert {k: manifest["scene"][k] for k in expected.identity()} == expected.identity()

    # Portable records name bundle-relative files and no machine path.
    document = read_json(outcome / "scene" / "scene.json")
    assert document["physical"]["provider"]["settings"] == {"file": "physical.json"}
    for record in (document, selection, manifest["scene"]):
        text = json.dumps(record)
        assert str(tmp_path) not in text and str(tmp_path.resolve()) not in text

    # The local receipt shows what was selected and used.
    receipt = saved["attempt"]["scene_selection"]
    assert receipt["origin"] == "bundle"
    assert receipt["path"] == str((bundle / "bundle.json").resolve())
    assert receipt["name"] == "test_room"
    assert receipt["manifest_sha256"] == selection["bundle"]["manifest_sha256"]
    assert receipt["physical_sha256"] == expected.identity()["physical_sha256"]
    digest = file_hash(bundle / "room" / "room.glb")
    assert receipt["assets"] == {"room/room.glb": {"sha256": digest, "origin": "local"}}
    assert saved["attempt"]["status"] == "completed"


def test_a_manifest_file_and_its_folder_select_the_same_bundle(tmp_path: Path) -> None:
    bundle = make_bundle(tmp_path / "room", physical=physical_document())
    variant = {
        "schema": BUNDLE_SCHEMA,
        "name": "floor_only",
        "physical": {"name": "flat-floor", "settings": {"sliding_friction": 0.4}},
    }
    write_json(bundle / "slippery.bundle.json", variant)
    by_folder, by_file = load_scene_bundle(bundle), load_scene_bundle(bundle / "bundle.json")
    assert by_folder == by_file and by_folder.root == bundle.resolve()
    other = load_scene_bundle(bundle / "slippery.bundle.json")
    assert other.name == "floor_only" and other.root == bundle.resolve()
    assert other.selection == SceneSelection(Plugin("flat-floor", {"sliding_friction": 0.4}), None)
    assert other.sha256 != by_folder.sha256


def test_a_bundle_replaces_the_setups_scene_part_by_part(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A part the bundle omits falls back to the default, never to the setup's part."""
    root = tmp_path / "setup"
    root.mkdir()
    own = {"physical": {"name": "flat-floor", "settings": {"sliding_friction": 0.2}}}
    setup = with_scene(fake_setup(root, ticks=4), own)
    visual_only = make_bundle(tmp_path / "look", visual=visual_document(color="#ffffff"))
    physical_only = make_bundle(
        tmp_path / "walls", physical=physical_document(floor_friction=0.9, objects=[WALL])
    )
    factory = tracking_factory()
    install(monkeypatch, factory)

    with prepare(setup, scene=visual_only) as prepared:
        assert prepared.scene is not None and prepared.scene.physical is None
        assert prepared.scene.visual is not None
        assert prepared.scene.visual.floor.color == "#ffffff"
        # The loaded setup itself is untouched by the choice.
        assert prepared.setup.raw["scene"] == own
        assert prepared.setup.scene == load_setup(setup).scene
    assert factory.calls[-1] == {}, "a visual-only bundle passes no physical scene"

    with prepare(setup, scene=physical_only) as prepared:
        assert prepared.scene is not None and prepared.scene.visual is None
        physical = factory.calls[-1]["physical_scene"]
        assert [item.id for item in physical.objects] == ["wall"]
        assert physical.materials["floor"].sliding_friction == 0.9


def test_without_a_choice_the_setup_scene_and_manifest_are_exactly_as_before(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "setup"
    root.mkdir()
    block = scene_folder(root, physical=physical_document(floor_friction=0.3))
    setup = with_scene(fake_setup(root, ticks=4), block)
    factory = tracking_factory()
    install(monkeypatch, factory)
    never(monkeypatch)
    choice = choose_scene(load_setup(setup))
    assert choice.origin == "setup" and choice.fetch is None and choice.record() is None
    outcome, result = run_attempt(setup, "default")
    assert result["status"] == "completed"
    saved = outcome_files(outcome)
    assert "scene_selection" not in saved["manifest"]
    assert "scene_selection" not in saved["attempt"]
    assert saved["manifest"]["scene"]["physical_sha256"] is not None
    assert factory.calls[-1]["physical_scene"].materials["floor"].sliding_friction == 0.3
    assert not (root / "runs" / ASSET_CACHE).exists()


def test_scene_none_runs_without_the_setups_scene_and_records_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "setup"
    root.mkdir()
    block = scene_folder(root, physical=physical_document(), visual=visual_document())
    setup = with_scene(fake_setup(root, ticks=4), block)
    before = setup_files(setup)
    factory = tracking_factory(None)  # declares no physical support; none is needed
    install(monkeypatch, factory)
    announced: list[dict[str, Any]] = []
    outcome, result = run_attempt(setup, "bare", scene="none", announce_scene=announced.append)
    assert result["status"] == "completed"
    assert factory.calls == [{}]
    assert announced == [{"scene": None, "scene_assets": None}]
    saved = outcome_files(outcome)
    manifest = saved["manifest"]
    assert "scene" not in manifest and not (outcome / "scene").exists()
    assert not {"physical_scene", "visual_scene"} & set(manifest["plugins"])
    assert manifest["scene_selection"] == {"origin": "none", "setup_scene": block, "bundle": None}
    assert manifest["setup"]["scene"] == block
    assert saved["attempt"]["scene_selection"] == {"origin": "none"}
    assert setup_files(setup) == before


# ---------------------------------------------------------------------------
# Pinned assets
# ---------------------------------------------------------------------------


def test_pinned_assets_are_fetched_once_into_the_runs_cache_of_a_read_only_bundle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    setup_dir = tmp_path / "setup"
    setup_dir.mkdir()
    setup = fake_setup(setup_dir, ticks=4)
    bundle = make_bundle(tmp_path / "installed" / "room", visual=remote_visual())
    server = serve(monkeypatch, glb_bytes())
    install(monkeypatch, simulation_spy([]))
    digest = hashlib.sha256(glb_bytes()).hexdigest()
    cached = setup_dir / "runs" / ASSET_CACHE / f"{digest}.glb"

    with read_only(bundle):
        first, result = run_attempt(setup, "first", scene=bundle)
        assert result["status"] == "completed"
        assert server.requests == [URL]
        assert file_hash(cached) == digest
        second, _ = run_attempt(setup, "second", scene=bundle)
    assert server.requests == [URL], "the verified cache is reused"
    assert not (bundle / "room").exists(), "nothing is written into the bundle"

    receipts = [read_attempt(outcome) or {} for outcome in (first, second)]
    receipts = [receipt["scene_selection"] for receipt in receipts]
    assert [r["assets"]["room/room.glb"]["origin"] for r in receipts] == ["fetched", "cache"]
    manifests = [OutcomeReader(outcome).metadata()[0] for outcome in (first, second)]
    assert manifests[0]["scene"] == manifests[1]["scene"]
    assert manifests[0]["scene"]["assets"] == {"room/room.glb": digest}
    for outcome in (first, second):
        assert file_hash(outcome / "scene" / "assets" / "room" / "room.glb") == digest
        assert inspect_outcome(outcome)["scene"]["status"] == "verified"
    # The identity does not depend on where the bytes were read.
    local = make_bundle(tmp_path / "local", visual=remote_visual(), glb=glb_bytes())
    resolved = resolve_scene(load_scene_bundle(local).selection, local.resolve())
    assert resolved is not None
    assert resolved.identity()["visual_sha256"] == manifests[0]["scene"]["visual_sha256"]
    assert sorted(p.name for p in (setup_dir / "runs").iterdir()) == [
        ASSET_CACHE,
        "first",
        "second",
    ]


def test_a_pinned_archive_member_is_fetched_into_the_cache(tmp_path: Path) -> None:
    import zipfile

    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as pack:
        pack.writestr("pack/LICENSE.txt", "terms")
        pack.writestr("pack/room.glb", glb_bytes())
    visual = remote_visual(
        archive_sha256=hashlib.sha256(archive.getvalue()).hexdigest(),
        archive_member="pack/room.glb",
    )
    bundle = make_bundle(tmp_path / "room", visual=visual)
    server = Server(archive.getvalue())
    cache = tmp_path / "cache"
    selection = load_scene_bundle(bundle).selection
    resolved = resolve_scene(selection, bundle.resolve(), fetch=AssetFetch(cache, server))
    assert resolved is not None and resolved.asset_origins == {"room/room.glb": "fetched"}
    ((source, digest),) = resolved.assets.values()
    assert source.parent == cache.absolute() and source.read_bytes() == glb_bytes()
    assert [p.name for p in cache.iterdir()] == [f"{digest}.glb"]


@pytest.mark.parametrize("damage", ["download", "cache", "bundle"])
def test_corrupt_assets_are_refused_and_never_overwritten(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str
) -> None:
    setup_dir = tmp_path / "setup"
    setup_dir.mkdir()
    setup = fake_setup(setup_dir)
    wrong = glb_bytes(width=2.0)
    cache = setup_dir / "runs" / ASSET_CACHE
    digest = hashlib.sha256(glb_bytes()).hexdigest()
    bundle = make_bundle(
        tmp_path / "room",
        visual=remote_visual(),
        glb=wrong if damage == "bundle" else None,
    )
    if damage == "cache":
        cache.mkdir(parents=True)
        (cache / f"{digest}.glb").write_bytes(wrong)
    server = serve(monkeypatch, wrong if damage == "download" else glb_bytes())
    factory = tracking_factory()
    install(monkeypatch, factory)

    with pytest.raises(InteractionBenchError, match="expected|pins"):
        run_attempt(setup, "corrupt", scene=bundle)
    assert factory.calls == [], "no engine starts for a refused asset"
    outcome = setup_dir / "runs" / "corrupt"
    receipt = read_attempt(outcome)
    assert receipt is not None and receipt["status"] == "failed" and receipt["phase"] == "prepare"
    assert receipt["scene_selection"]["origin"] == "bundle"
    assert not (outcome / OUTCOME_FILE).exists()
    assert inspect_outcome(outcome)["classification"] == "initialization_failed"
    if damage == "download":
        assert server.requests == [URL]
        assert list(cache.iterdir()) == [], "a rejected download leaves nothing behind"
    else:
        assert server.requests == [], "a present file is verified, not replaced"
    if damage == "cache":
        assert (cache / f"{digest}.glb").read_bytes() == wrong
    if damage == "bundle":
        assert (bundle / "room" / "room.glb").read_bytes() == wrong
        assert not cache.exists()


def test_an_unpinned_remote_asset_is_not_fetched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    setup = fake_setup(tmp_path)
    visual = visual_document(assets=[room_asset(source_url=URL)])
    bundle = make_bundle(tmp_path / "room", visual=visual)
    never(monkeypatch)
    install(monkeypatch, simulation_spy([]))
    with pytest.raises(InteractionBenchError, match="no pinned sha256"):
        prepare(setup, scene=bundle)


def test_download_uses_verified_native_tls_and_rejects_plain_http(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = []

    def open_verified(request: Any, timeout: float, context: ssl.SSLContext) -> io.BytesIO:
        assert context.verify_mode == ssl.CERT_REQUIRED and context.check_hostname
        seen.append((request.full_url, timeout))
        return io.BytesIO(b"verified")

    monkeypatch.setattr(urllib.request, "urlopen", open_verified)
    assert https_open(urllib.request.Request(URL), 30).read() == b"verified"
    with pytest.raises(InteractionBenchError, match="https only"):
        https_open(urllib.request.Request("http://assets.example/room.glb"), 30)
    assert seen == [(URL, 30)]


# ---------------------------------------------------------------------------
# Invalid choices fail before any engine, with a receipt
# ---------------------------------------------------------------------------


def _manifest(root: Path, document: Any) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    write_json(root / "bundle.json", document)
    return root


INVALID_BUNDLES = {
    "missing": (lambda root: root / "absent", "does not exist"),
    "no manifest": (
        lambda root: (root / "empty").mkdir(parents=True) or root / "empty",
        "no bundle.json",
    ),
    "a setup instead": (
        lambda root: _manifest(root / "setup-like", {"schema": "interactionbench.setup.v1"}),
        "not a scene bundle manifest",
    ),
    "unknown key": (
        lambda root: _manifest(
            root / "extra",
            {"schema": BUNDLE_SCHEMA, "name": "x", "controller": {"name": "pd"}},
        ),
        "unknown",
    ),
    "no parts": (
        lambda root: _manifest(root / "parts", {"schema": BUNDLE_SCHEMA, "name": "x"}),
        "--scene none",
    ),
    "bad name": (
        lambda root: _manifest(
            root / "name", {"schema": BUNDLE_SCHEMA, "name": "../x", "visual": {"name": "file"}}
        ),
        "short identifier",
    ),
    "provider not installed": (
        lambda root: _manifest(
            root / "plugin",
            {"schema": BUNDLE_SCHEMA, "name": "x", "physical": {"name": "no-such-room"}},
        ),
        "physical_scenes plugin 'no-such-room' is not installed",
    ),
    "file outside the bundle": (
        lambda root: _manifest(
            root / "escape",
            {
                "schema": BUNDLE_SCHEMA,
                "name": "x",
                "physical": {"name": "file", "settings": {"file": "../setup/robot.xml"}},
            },
        ),
        "must stay within",
    ),
}


@pytest.mark.parametrize("case", sorted(INVALID_BUNDLES))
def test_invalid_bundles_fail_preparation_with_a_receipt_and_no_engine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    root = tmp_path / "setup"
    root.mkdir()
    setup = fake_setup(root)
    before = setup_files(setup)
    make, message = INVALID_BUNDLES[case]
    choice = make(tmp_path / "bundles")
    factory = tracking_factory()
    install(monkeypatch, factory)
    never(monkeypatch)
    with pytest.raises(InteractionBenchError, match=message):
        run_attempt(setup, "invalid", scene=choice)
    assert factory.calls == []
    outcome = root / "runs" / "invalid"
    receipt = read_attempt(outcome)
    assert receipt is not None and receipt["status"] == "failed" and receipt["phase"] == "prepare"
    assert receipt["scene_selection"] == {"origin": "bundle", "path": str(choice.absolute())}
    assert message.split()[0] in receipt["failure"]["message"]
    assert (outcome / "diagnostics.log").is_file()
    assert not (outcome / OUTCOME_FILE).exists()
    assert setup_files(setup) == before


def test_unsupported_physical_bundles_fail_before_downloading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "setup"
    root.mkdir()
    setup = fake_setup(root)
    sphere = {"id": "ball", "shape": {"kind": "sphere", "radius": 0.2}, "material": "wall"}
    bundle = make_bundle(
        tmp_path / "room",
        physical=physical_document(objects=[WALL, sphere]),
        visual=remote_visual(),
    )
    never(monkeypatch)
    for shapes, message in ((None, "does not realize physical scenes"), (("box",), "sphere")):
        factory = tracking_factory(shapes)
        install(monkeypatch, factory)
        with pytest.raises(InteractionBenchError, match=message):
            prepare(setup, scene=bundle)
        assert factory.calls == []
    assert not (root / "runs" / ASSET_CACHE).exists()


def test_bundles_never_carry_actor_or_control_configuration(tmp_path: Path) -> None:
    for key in ("actors", "controller", "retargeter", "simulation", "reference", "source"):
        document = {"schema": BUNDLE_SCHEMA, "name": "x", "visual": {"name": "file"}, key: {}}
        _manifest(tmp_path / key, document)
        with pytest.raises(InteractionBenchError, match="unknown"):
            load_scene_bundle(tmp_path / key)


# ---------------------------------------------------------------------------
# Physics and appearance stay independent
# ---------------------------------------------------------------------------


def test_bundles_that_differ_only_visually_give_the_simulation_the_same_physics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    setup = fake_setup(tmp_path, ticks=4)
    physical = physical_document(floor_friction=0.6, objects=[WALL])
    warm = make_bundle(tmp_path / "warm", physical=physical, visual=visual_document())
    cold = make_bundle(
        tmp_path / "cold",
        physical=physical,
        visual=visual_document(color="#ffffff", assets=[room_asset()]),
        glb=glb_bytes(),
        name="cold_room",
    )
    factory = tracking_factory()
    install(monkeypatch, factory)
    manifests = []
    for run_id, bundle in (("warm", warm), ("cold", cold)):
        outcome, result = run_attempt(setup, run_id, scene=bundle)
        assert result["status"] == "completed"
        manifests.append(OutcomeReader(outcome).metadata()[0])
    first, second = (call["physical_scene"] for call in factory.calls)
    assert first == second
    assert manifests[0]["scene"]["physical_sha256"] == manifests[1]["scene"]["physical_sha256"]
    assert manifests[0]["scene"]["visual_sha256"] != manifests[1]["scene"]["visual_sha256"]
    names = [m["scene_selection"]["bundle"]["name"] for m in manifests]
    assert names == ["test_room", "cold_room"]


# ---------------------------------------------------------------------------
# check-scene uses the same choice
# ---------------------------------------------------------------------------


def test_check_scene_matches_the_run_time_choice_without_an_engine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = tmp_path / "setup"
    root.mkdir()
    block = scene_folder(root, physical=physical_document(floor_friction=0.3))
    setup = with_scene(fake_setup(root), block)
    bundle = make_bundle(
        tmp_path / "room", physical=physical_document(objects=[WALL]), visual=remote_visual()
    )
    server = serve(monkeypatch, glb_bytes())
    calls: list[dict[str, Any]] = []
    supported = simulation_spy(calls, ("box",))
    monkeypatch.setattr("interactionbench.execution.simulation_factory", lambda plugin: supported)

    def check(*choice: str) -> tuple[int, Any]:
        monkeypatch.setattr(sys, "argv", ["interactionbench", "check-scene", str(setup), *choice])
        code = cli.main()
        captured = capsys.readouterr()
        return code, json.loads(captured.out) if code == 0 else captured.err

    code, report = check("--scene", str(bundle))
    assert code == 0 and report["origin"] == "bundle"
    assert report["bundle"]["name"] == "test_room"
    assert report["asset_origins"] == {"room/room.glb": "fetched"}
    assert server.requests == [URL]
    resolved = choose_scene(load_setup(setup), bundle).resolve()
    assert resolved is not None and report["identity"] == resolved.identity()

    code, report = check("--scene", "none")
    assert code == 0 and report == {"origin": "none", "scene": None}
    code, report = check()
    assert code == 0 and report["origin"] == "setup"
    assert report["scene"]["physical"]["provider"]["settings"] == {"file": "scene/physical.json"}

    unsupported = simulation_spy(calls)
    monkeypatch.setattr("interactionbench.execution.simulation_factory", lambda plugin: unsupported)
    code, error = check("--scene", str(bundle))
    assert code == 2 and "does not realize physical scenes" in error
    code, error = check("--scene", str(tmp_path / "absent"))
    assert code == 2 and "does not exist" in error
    assert calls == [], "checking a scene never builds the simulation"


def test_the_add_scene_command_is_gone(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["interactionbench", "add-scene", "a.json", "b.json"])
    with pytest.raises(SystemExit) as exit_info:
        cli.main()
    assert exit_info.value.code == 2
    assert "invalid choice" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# Engine-free readers and the public community bundles
# ---------------------------------------------------------------------------


ENGINE_FREE_CHECK = """
import importlib, importlib.abc, sys

ENGINES = ("mujoco", "onnxruntime", "websockets")


class RefuseEngines(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.partition(".")[0] in ENGINES:
            raise ImportError(f"engine import refused in this process: {name}")
        return None


sys.meta_path.insert(0, RefuseEngines())
for engine in ENGINES:
    try:
        importlib.import_module(engine)
    except ImportError:
        pass
    else:
        raise SystemExit(f"{engine} imported although engines are refused")

from interactionbench import cli

sys.argv = ["interactionbench", "check-scene", sys.argv[1], "--scene", sys.argv[2]]
code = cli.main()
loaded = [name for name in ENGINES if name in sys.modules]
if code != 0 or loaded:
    raise SystemExit(f"check-scene exited {code}; loaded {loaded}")
"""


def test_checking_a_selected_bundle_needs_no_engine(tmp_path: Path) -> None:
    """check-scene resolves a chosen scene for the built-in MuJoCo simulation in a process
    where importing MuJoCo, ONNX Runtime or websockets fails."""
    root = tmp_path / "setup"
    root.mkdir()
    (root / "robot.xml").write_text("<mujoco/>")
    setup = root / "setup.json"
    write_json(
        setup,
        {
            "schema": SETUP_SCHEMA,
            "actors": {"solo": {"model": "robot.xml"}},
            "controller": {"name": "pd"},
            "simulation": {"timestep_ns": 1000, "ticks": 1},
        },
    )
    bundle = make_bundle(
        tmp_path / "room",
        physical=physical_document(floor_friction=0.7, objects=[WALL]),
        visual=visual_document(assets=[room_asset()]),
        glb=glb_bytes(),
    )
    completed = subprocess.run(
        [sys.executable, "-c", ENGINE_FREE_CHECK, str(setup), str(bundle)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr + completed.stdout
    report = json.loads(completed.stdout)
    expected = resolve_scene(load_scene_bundle(bundle).selection, bundle.resolve())
    assert expected is not None
    assert report["origin"] == "bundle" and report["bundle"]["name"] == "test_room"
    assert report["identity"] == expected.identity()
    assert report["identity"]["physical_sha256"] is not None
    assert [item["id"] for item in report["scene"]["physical"]["scene"]["objects"]] == ["wall"]
    assert report["asset_origins"] == {"room/room.glb": "local"}
    assert not (root / "runs").exists(), "checking never reserves an outcome"


@pytest.mark.parametrize("folder", ["great_drawing_room", "industrial_outpost"])
def test_community_bundles_select_independent_physical_and_visual_files(folder: str) -> None:
    root = EXAMPLES / folder
    manifests = sorted(root.glob("*bundle.json"))
    assert [m.name for m in manifests] == [
        "bundle.json",
        "proxies-shown.bundle.json",
        "visual-only.bundle.json",
    ]
    default = load_scene_bundle(root)
    shown = load_scene_bundle(root / "proxies-shown.bundle.json")
    looks = load_scene_bundle(root / "visual-only.bundle.json")
    assert default.root == root and shown.root == root and looks.root == root
    assert looks.selection.physical is None
    assert default.selection.physical == shown.selection.physical
    assert default.selection.physical is not None and default.selection.visual is not None
    assert {default.name, shown.name, looks.name} == {
        folder,
        f"{folder}_proxies_shown",
        f"{folder}_visual",
    }
    # The physical part resolves inside the bundle, without the network or an engine.
    resolved = resolve_scene(SceneSelection(default.selection.physical, None), root)
    assert resolved is not None and resolved.physical is not None
    assert all(item.shape.kind == "box" for item in resolved.physical.objects)
    # The two visual documents differ only in whether proxies are drawn.
    assert shown.selection.visual is not None
    hidden = read_json(root / default.selection.visual.settings["file"])
    proxies = read_json(root / shown.selection.visual.settings["file"])
    assert proxies["physical_proxies"] == "shown" and hidden["physical_proxies"] == "hidden"
    proxies["physical_proxies"] = "hidden"
    assert proxies == hidden
    (asset,) = parse_visual_scene(hidden, root).assets
    assert asset.sha256 is not None and asset.source_url is not None
    assert asset.source_url.startswith("https://") and asset.archive_member is None
    assert asset.license in ("CC-BY-4.0", "CC0-1.0")
    assert (root / "ATTRIBUTION.md").is_file()


def test_the_two_community_bundles_are_independent_data() -> None:
    names = ("great_drawing_room", "industrial_outpost")
    rooms = [load_scene_bundle(EXAMPLES / name) for name in names]
    parts = [room.selection.physical for room in rooms]
    assert all(part is not None and part.name == "file" for part in parts)
    walls, outpost = (
        parse_physical_scene(read_json(room.root / part.settings["file"]))
        for room, part in zip(rooms, parts, strict=True)
        if part is not None
    )
    assert len(walls.objects) == 4
    assert [item.id for item in outpost.objects] == ["proxy_building_footprint"]
    assert {item.shape for item in walls.objects}.isdisjoint(item.shape for item in outpost.objects)
    first, second = (
        parse_visual_scene(read_json(room.root / "visual.json"), room.root).assets[0]
        for room in rooms
    )
    assert first.sha256 != second.sha256 and first.file != second.file


@pytest.mark.external_assets
def test_downloaded_community_room_matches_its_published_license_and_pin() -> None:
    source = os.environ.get("SCENE_ROOM_ASSET")
    if source is None:
        pytest.skip("set SCENE_ROOM_ASSET to the fetched Great Drawing Room GLB")
    path = Path(source)
    folder = EXAMPLES / "great_drawing_room"
    asset = parse_visual_scene(read_json(folder / "visual.json"), folder).assets[0]
    assert file_hash(path) == asset.sha256
    check_asset_container(path, "glb")
    with path.open("rb") as stream:
        header = stream.read(20)
        json_length = struct.unpack("<4sIIII", header)[3]
        document = json.loads(stream.read(json_length))
    extras = document["asset"]["extras"]
    assert extras["license"].startswith(asset.license)
    assert extras["title"] == "The Great Drawing Room"
    assert extras["author"].startswith("The Hallwyl Museum")


def test_execute_records_a_prepared_choice(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """prepare(scene=...) plus execute() records the same selection as run_attempt."""
    setup = fake_setup(tmp_path, ticks=4)
    bundle = make_bundle(tmp_path / "room", physical=physical_document())
    install(monkeypatch, simulation_spy([], ("box",)))
    with prepare(setup, scene=bundle) as prepared:
        assert prepared.selection is not None and prepared.selection.origin == "bundle"
        outcome, result = execute(prepared, "prepared")
    assert result["status"] == "completed"
    manifest = OutcomeReader(outcome).metadata()[0]
    assert manifest["scene_selection"]["bundle"]["name"] == "test_room"
