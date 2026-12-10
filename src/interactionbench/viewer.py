"""Export pose frames and launch a viewer selected by local configuration."""

import os
import shutil
import subprocess
import tomllib
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from .api import InteractionBenchError
from .files import write_json
from .outcomes import OutcomeReader
from .scenes import (
    ASSET_DIRECTORY,
    COORDINATES,
    SCENE_DIRECTORY,
    ResolvedScene,
    export_scene_assets,
    read_saved_scene,
)
from .setup import identifier

POSE_LAYOUT = "xyz_qw_qx_qy_qz"
REPLAY_SCHEMA = "interactionbench.replay.v1"
# A replay that carries a static scene and the folder of its asset files.
SCENE_REPLAY_SCHEMA = "interactionbench.replay.v2"


def scene_announcement(scene: ResolvedScene | None, outcome: Path) -> dict[str, Any]:
    """The live viewer's scene message for a trial whose scene was saved in `outcome`.

    `scene_assets` is the absolute folder of the outcome's verified asset copies, so live
    and replay viewers read identical bytes. It describes this machine only and is not
    part of the scene's identity. `scene` is None for a setup without a scene.
    """
    if scene is None:
        return {"scene": None, "scene_assets": None}
    assets = outcome.resolve() / SCENE_DIRECTORY / ASSET_DIRECTORY
    return {
        "scene": scene.document(),
        "scene_assets": str(assets) if scene.assets else None,
    }


def export_replay(outcome: Path, destination: Path, *, unfinished: bool = False) -> None:
    """Export sampled frames. Unfinished outcomes export only with explicit consent.

    An unfinished export carries `execution_status` `unfinished` and names the last
    committed interval. It never invents samples or claims the trial finalized.

    An outcome without a scene exports `interactionbench.replay.v1` exactly as before. An
    outcome with a scene exports `interactionbench.replay.v2`, which embeds the verified
    scene document and, when the visual scene has assets, copies them into the new folder
    `<destination stem>.assets` beside the replay, named by `scene_assets` relative to it.
    """
    reader = OutcomeReader(outcome)
    manifest, result = reader.metadata()
    saved = read_saved_scene(reader.directory, manifest)
    assets_folder = destination.with_name(f"{destination.stem}.assets")
    if saved is not None:
        for path in (destination, assets_folder):
            if path.exists():
                raise InteractionBenchError(f"Refusing to overwrite {path}")
    last_durable = reader.last_durable_tick()
    if result is None:
        if not unfinished:
            raise InteractionBenchError(
                "The outcome has no result; pass --unfinished to export its committed prefix"
                f" (last durable tick: {last_durable})"
            )
        if last_durable is None:
            raise InteractionBenchError("The unfinished outcome has no committed interval")
    elif result["last_verified_tick"] is None:
        raise InteractionBenchError("A replay requires an outcome with a state sample")
    frames = []
    for interval in reader.intervals():
        sample = interval["state"]
        if sample is not None:
            for actor in sample["actors"].values():
                actor.pop("velocity")
                actor.pop("sensors", None)
            frames.append(sample)
    document: dict[str, Any] = {
        "schema": REPLAY_SCHEMA if saved is None else SCENE_REPLAY_SCHEMA,
        "run_id": manifest["run_id"],
        "execution_status": result["status"] if result is not None else "unfinished",
        "coordinates": COORDINATES,
        "pose_layout": POSE_LAYOUT,
        "frames": frames,
    }
    if result is None:
        document["last_durable_tick"] = last_durable
    if saved is not None:
        document["scene"] = dict(saved.document)
        document["scene_assets"] = None
        if saved.assets is not None:
            export_scene_assets(saved, assets_folder)
            document["scene_assets"] = assets_folder.name
    write_json(destination, document)


def _source(value: str) -> str:
    if "://" in value:
        try:
            url = urlsplit(value)
            if (
                url.scheme != "ws"
                or url.hostname != "127.0.0.1"
                or url.port is None
                or url.username is not None
                or url.password is not None
                or url.path not in ("", "/")
                or url.query
                or url.fragment
            ):
                raise ValueError
        except ValueError as error:
            raise InteractionBenchError("Live viewer source must be ws://127.0.0.1:PORT") from error
        return value
    path = Path(value).resolve()
    if not path.is_file():
        raise InteractionBenchError(f"Replay file does not exist: {path}")
    return str(path)


def find_godot() -> str:
    """Find an installed Godot via GODOT, PATH, or standard macOS app locations.

    GODOT may be an executable path (including spaces) or a command on PATH. An explicit
    but invalid value fails rather than silently selecting a different installation.
    """
    explicit = os.environ.get("GODOT")
    if explicit:
        configured = shutil.which(explicit) or str(Path(explicit).expanduser())
        if Path(configured).is_file() and os.access(configured, os.X_OK):
            return str(Path(configured).absolute())
        raise InteractionBenchError(f"GODOT does not name an executable: {explicit}")
    candidates = [
        shutil.which("godot"),
        shutil.which("godot4"),
        "/Applications/Godot.app/Contents/MacOS/Godot",
        str(Path.home() / "Applications/Godot.app/Contents/MacOS/Godot"),
    ]
    for candidate in candidates:
        if candidate and Path(candidate).is_file() and os.access(candidate, os.X_OK):
            return str(Path(candidate).absolute())
    raise InteractionBenchError(
        "Install Godot 4 and set GODOT to its executable, or put godot on PATH; "
        "use --headless for a demo without a viewer"
    )


def start_viewer(
    source: str, name: str, registry: Path, *, quiet: bool = False
) -> subprocess.Popen[bytes]:
    """Start a registered viewer without waiting. Quiet viewers get no terminal streams."""
    registry = registry.resolve()
    identifier(name, "viewer name")
    try:
        with registry.open("rb") as stream:
            settings = tomllib.load(stream)
        viewer: Any = settings["viewers"][name]
        argv = viewer["argv"]
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise InteractionBenchError(
            f"Cannot find viewer {name!r} in {registry}: {error}"
        ) from error
    if (
        not isinstance(argv, list)
        or not argv
        or any(not isinstance(argument, str) or not argument for argument in argv)
        or argv.count("{source}") != 1
        or argv[0] in ("{source}", "{registry_dir}", "{godot_project}")
    ):
        raise InteractionBenchError(
            "Viewer argv needs a program and one standalone {source} argument"
        )
    resolved = _source(source)
    project = ""
    if any("{godot_project}" in arg for arg in argv):
        from .viewer_project import prepared_project

        project = str(prepared_project())
    command = [
        resolved
        if arg == "{source}"
        else arg.replace("{registry_dir}", str(registry.parent)).replace("{godot_project}", project)
        for arg in argv
    ]
    if command[0] == "godot":
        command[0] = find_godot()
    terminal = subprocess.DEVNULL if quiet else None
    return subprocess.Popen(
        command,
        cwd=registry.parent,
        start_new_session=True,
        stdin=terminal,
        stdout=terminal,
        stderr=terminal,
    )


def stop_viewer(process: subprocess.Popen[bytes]) -> None:
    process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def launch(source: str, name: str, registry: Path) -> int:
    process = start_viewer(source, name, registry)
    try:
        return process.wait()
    except KeyboardInterrupt:
        stop_viewer(process)
        return 130
