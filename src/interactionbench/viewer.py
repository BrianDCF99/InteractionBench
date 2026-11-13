"""Export pose frames and launch a viewer selected by local configuration."""

import subprocess
import tomllib
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from .api import ExperimentError
from .config import identifier
from .files import write_json
from .recording import RunReader

COORDINATES = "right_handed_z_up_metres"
POSE_LAYOUT = "xyz_qw_qx_qy_qz"


def export_replay(run: Path, destination: Path) -> None:
    reader = RunReader(run)
    manifest, result = reader.metadata()
    if result is None or result["last_verified_tick"] is None:
        raise ExperimentError("A replay requires a finalized run with a state sample")
    frames = []
    for interval in reader.intervals():
        sample = interval["state"]
        if sample is not None:
            for actor in sample["actors"].values():
                actor.pop("velocity")
                actor.pop("sensors", None)
            frames.append(sample)
    write_json(
        destination,
        {
            "schema": "interactionbench.replay.v1",
            "run_id": manifest["run_id"],
            "execution_status": result["status"],
            "coordinates": COORDINATES,
            "pose_layout": POSE_LAYOUT,
            "frames": frames,
        },
    )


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
            raise ExperimentError("Live viewer source must be ws://127.0.0.1:PORT") from error
        return value
    path = Path(value).resolve()
    if not path.is_file():
        raise ExperimentError(f"Replay file does not exist: {path}")
    return str(path)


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
        raise ExperimentError(f"Cannot find viewer {name!r} in {registry}: {error}") from error
    if (
        not isinstance(argv, list)
        or not argv
        or any(not isinstance(argument, str) or not argument for argument in argv)
        or argv.count("{source}") != 1
        or argv[0] in ("{source}", "{registry_dir}")
    ):
        raise ExperimentError("Viewer argv needs a program and one standalone {source} argument")
    resolved = _source(source)
    command = [
        resolved if arg == "{source}" else arg.replace("{registry_dir}", str(registry.parent))
        for arg in argv
    ]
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
