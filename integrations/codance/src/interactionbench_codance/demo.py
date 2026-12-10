"""Prepare and run the released CoDance humanoid waltz."""

import argparse
import hashlib
import io
import json
import sys
import tempfile
import urllib.request
import uuid
import zipfile
from collections.abc import Callable
from importlib.resources import files
from pathlib import Path
from typing import Any

from interactionbench import cli
from interactionbench.api import InteractionBenchError
from interactionbench.files import asset_path, file_hash, publish_directory, read_json, write_json
from interactionbench.scenes import https_open
from interactionbench.viewer import find_godot as _godot
from interactionbench.visuals import export

from .setup_demo import setup

ASSETS = files("interactionbench_codance").joinpath("demo_assets")


def _verify(root: Path, members: dict[str, Any]) -> None:
    for name, identity in members.items():
        path = asset_path(root, name, "CoDance demo input")
        if (
            not path.is_file()
            or path.stat().st_size != identity["size_bytes"]
            or file_hash(path) != identity["sha256"]
        ):
            raise InteractionBenchError(
                f"CoDance demo input does not match its pinned hash: {path}"
            )


def acquire_export(cache: Path, *, opener: Callable[..., Any] = https_open) -> Path:
    """Materialize verified bundled models and pinned public inputs atomically.

    Existing input files must match; damaged caches are reported, never silently accepted.
    A concurrent successful publisher may win, in which case its files are verified.
    """
    manifest = json.loads(ASSETS.joinpath("manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema") != "interactionbench.codance_demo.v1":
        raise InteractionBenchError("Unsupported bundled CoDance demo manifest")
    members = {**manifest["bundled"], **manifest["downloads"]}
    cache = cache.resolve()
    if cache.exists():
        _verify(cache, members)
        return cache
    archive = ASSETS.joinpath("models.zip").read_bytes()
    if hashlib.sha256(archive).hexdigest() != manifest["archive_sha256"]:
        raise InteractionBenchError("The bundled CoDance model archive is corrupt")
    cache.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache.parent, prefix=".codance-inputs-") as temporary:
        pending = Path(temporary) / "export"
        pending.mkdir()
        with zipfile.ZipFile(io.BytesIO(archive)) as zipped:
            if len(zipped.namelist()) != len(set(zipped.namelist())) or set(
                zipped.namelist()
            ) != set(manifest["bundled"]):
                raise InteractionBenchError(
                    "The bundled CoDance model archive has unexpected files"
                )
            for name in zipped.namelist():
                target = asset_path(pending, name, "bundled CoDance model")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(zipped.read(name))
        _verify(pending, manifest["bundled"])
        for name, identity in manifest["downloads"].items():
            print(f"Downloading CoDance {name}", file=sys.stderr)
            request = urllib.request.Request(
                identity["url"], headers={"User-Agent": "InteractionBench"}
            )
            target = asset_path(pending, name, "downloaded CoDance input")
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                with opener(request, timeout=120) as response, target.open("xb") as output:
                    size = 0
                    while block := response.read(1 << 20):
                        size += len(block)
                        if size > identity["size_bytes"]:
                            raise InteractionBenchError(
                                f"CoDance download exceeds pinned size: {name}"
                            )
                        output.write(block)
            except OSError as error:
                raise InteractionBenchError(f"Cannot download CoDance {name}: {error}") from error
            _verify(pending, {name: identity})
        try:
            publish_directory(pending, cache)
        except FileExistsError:
            _verify(cache, members)
    return cache


def prepare_demo(output: Path, cache: Path) -> Path:
    """Prepare the actual humanoid inputs and G1 mesh; reuse an unchanged prior setup."""
    output = output.resolve()
    manifest_bytes = ASSETS.joinpath("manifest.json").read_bytes()
    manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
    receipt = output / "demo.json"
    if output.exists():
        if not receipt.is_file():
            raise InteractionBenchError(
                f"Output exists without a demo receipt; choose --output: {output}"
            )
        saved = read_json(receipt)
        if saved.get("manifest_sha256") != manifest_sha256:
            raise InteractionBenchError(
                "This demo directory belongs to another asset version; choose --output"
            )
        _verify(output, saved["files"])
        return output / "setup.json"
    source = acquire_export(cache)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".codance-demo-") as temporary:
        pending = Path(temporary) / "setup"
        setup(source, pending)
        export(pending / "assets/robot/model.xml", pending / "g1.glb")
        licenses = pending / "assets/licenses"
        licenses.mkdir()
        for name in ("CODANCE_LICENSE", "UNITREE_LICENSE", "NOTICE"):
            (licenses / name).write_bytes(ASSETS.joinpath(name).read_bytes())
        identities = {
            path.relative_to(pending).as_posix(): {
                "sha256": file_hash(path),
                "size_bytes": path.stat().st_size,
            }
            for path in sorted(pending.rglob("*"))
            if path.is_file()
        }
        write_json(
            pending / "demo.json",
            {
                "schema": "interactionbench.codance_demo_setup.v1",
                "manifest_sha256": manifest_sha256,
                "files": identities,
            },
        )
        publish_directory(pending, output)
    return output / "setup.json"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/codance-waltz"))
    parser.add_argument("--cache", type=Path, default=Path("runs/.cache/codance-waltz"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--headless", action="store_true", help="Run the simulation without a viewer")
    mode.add_argument("--prepare-only", action="store_true", help="Prepare inputs without running")
    parser.add_argument(
        "--godot-project",
        type=Path,
        help="Godot viewer project folder (default: the project installed with interactionbench)",
    )
    parser.add_argument("--run-id", help="A new outcome ID; a unique ID is used by default")
    parser.add_argument("--scene", help="A scene bundle folder, or none")
    args = parser.parse_args(argv)
    try:
        godot = None
        if not args.headless and not args.prepare_only:
            godot = _godot()
            if args.godot_project is None:
                from interactionbench.viewer_project import prepared_project

                args.godot_project = prepared_project()
            if not (args.godot_project / "project.godot").is_file():
                raise InteractionBenchError(f"No Godot project in {args.godot_project}")
        path = prepare_demo(args.output, args.cache)
        if args.prepare_only:
            print(path)
            return 0
        command = ["run", str(path), "--run-id", args.run_id or f"waltz-{uuid.uuid4().hex[:8]}"]
        if args.scene is not None:
            command += ["--scene", args.scene]
        with tempfile.TemporaryDirectory(prefix="interactionbench-viewer-") as temporary:
            if godot:
                registry = Path(temporary) / "viewers.toml"
                arguments = [
                    godot,
                    "--path",
                    str(args.godot_project.resolve()),
                    "--",
                    "--source",
                    "{source}",
                    "--g1-glb",
                    str(path.parent / "g1.glb"),
                    "--follow",
                    "--camera",
                    "330,2.7,0.3",
                    "--caption",
                    "G1: CoDance controller | Partner: prescribed replay",
                ]
                registry.write_text("[viewers.codance]\nargv = " + json.dumps(arguments) + "\n")
                command += ["--viewer", "codance", "--registry", str(registry)]
            return cli.main(command)
    except (InteractionBenchError, OSError, ValueError, KeyError, zipfile.BadZipFile) as error:
        print(f"CoDance demo: {error}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
