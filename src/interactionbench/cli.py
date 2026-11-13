"""Command-line entry points for preparation, execution, and replay."""

import argparse
import json
import sqlite3
import sys
import uuid
from pathlib import Path

from .api import ExperimentError
from .demo import make_demo
from .experiment import execute, prepare
from .files import write_json
from .recording import RunReader
from .viewer import export_replay, launch, start_viewer, stop_viewer

VIEWER_CONNECT_TIMEOUT = 2.5


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="interactionbench", description="Prepare, run, and inspect multi-actor experiments."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("make-demo", help="create a complete example in a new directory")
    demo.add_argument("directory", type=Path)
    prep = commands.add_parser("prepare", help="save the resolved reference")
    prep.add_argument("experiment", type=Path)
    prep.add_argument("destination", type=Path)
    run = commands.add_parser("run", help="execute and record a simulation")
    run.add_argument("experiment", type=Path)
    run.add_argument("--run-id")
    run.add_argument("--live-view", type=int, metavar="PORT")
    run.add_argument("--viewer", metavar="NAME", help="launch a registered live viewer")
    run.add_argument("--registry", type=Path, metavar="PATH")
    inspect = commands.add_parser("inspect", help="display run metadata and outcome")
    inspect.add_argument("recording", type=Path)
    export = commands.add_parser("export", help="export saved pose frames")
    export.add_argument("recording", type=Path)
    export.add_argument("destination", type=Path)
    view = commands.add_parser("view", help="open a configured visualization program")
    view.add_argument("source")
    view.add_argument("--viewer", required=True)
    view.add_argument("--registry", required=True, type=Path)
    return parser


def _run(args: argparse.Namespace) -> int:
    run_id = args.run_id if args.run_id is not None else f"run-{uuid.uuid4().hex[:12]}"
    if (args.viewer is None) != (args.registry is None):
        raise ExperimentError("--viewer and --registry must be given together")
    if args.live_view is None and args.viewer is None:
        with prepare(args.experiment) as prepared:
            directory, result = execute(prepared, run_id)
    else:
        from .live import LiveStream

        if args.live_view is not None and not 1 <= args.live_view <= 65535:
            raise ExperimentError("The live port must be between 1 and 65535")
        with LiveStream(run_id, args.live_view or 0) as stream:
            source = f"ws://127.0.0.1:{stream.port}"
            print(f"Live viewer: {source}", file=sys.stderr)
            viewer = None
            try:
                if args.viewer is not None:
                    viewer = start_viewer(source, args.viewer, args.registry, quiet=True)
                    if not stream.wait_for_client(VIEWER_CONNECT_TIMEOUT):
                        code = viewer.poll()
                        if code is not None:
                            print(f"Viewer exited early (exit code {code})", file=sys.stderr)
                        else:
                            print("Viewer did not connect in time; continuing", file=sys.stderr)
                with prepare(args.experiment) as prepared:
                    directory, result = execute(prepared, run_id, publish=stream.publish)
            except (ExperimentError, OSError, sqlite3.Error):
                stream.complete({"status": "failed", "last_verified_tick": None})
                raise
            except KeyboardInterrupt:
                if viewer is not None:
                    stop_viewer(viewer)
                return 130
            stream.complete(result)
            if viewer is not None and result["status"] == "cancelled":
                stop_viewer(viewer)
    print(json.dumps({"recording": str(directory), "result": result}))
    if result["status"] == "completed":
        return 0
    if result["status"] == "terminated":
        termination = result.get("termination") or {}
        return 0 if termination.get("success") is True else 1
    return 1


def main() -> int:
    args = _parser().parse_args()
    try:
        match args.command:
            case "make-demo":
                print(make_demo(args.directory))
            case "prepare":
                with prepare(args.experiment) as prepared:
                    if prepared.reference is None:
                        raise ExperimentError("This experiment does not use an offline reference")
                    document = prepared.reference.serialize(prepared.backend.models)
                    write_json(args.destination, document)
                print(args.destination.resolve())
            case "run":
                return _run(args)
            case "inspect":
                manifest, result = RunReader(args.recording).metadata()
                print(json.dumps({"manifest": manifest, "result": result}, indent=2))
            case "export":
                export_replay(args.recording, args.destination)
                print(args.destination.resolve())
            case "view":
                return launch(args.source, args.viewer, args.registry)
    except (ExperimentError, OSError, sqlite3.Error) as error:
        print(f"interactionbench: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
