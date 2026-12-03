"""Command-line entry points for preparation, execution, inspection, and replay."""

import argparse
import json
import sqlite3
import sys
import uuid
from pathlib import Path
from typing import Any

from .api import InteractionBenchError
from .execution import physical_support_check, prepare, run_attempt
from .files import parse_json, write_json
from .outcomes import inspect_outcome
from .scenes import NO_SCENE, SceneOverride
from .setup import GROUPINGS, load_setup
from .viewer import export_replay, launch, start_viewer, stop_viewer

VIEWER_CONNECT_TIMEOUT = 2.5
# Ctrl-C after the trial started is finalized as a `cancelled` result and printed as usual;
# only an interruption before that propagates out of run_attempt.
INTERRUPTED = (
    "interactionbench: interrupted during preparation or initialization; no trial result "
    "was stored. If the outcome directory had been reserved, its attempt.json records the "
    "cancellation."
)


def _scene_option(command: argparse.ArgumentParser) -> None:
    command.add_argument(
        "--scene",
        metavar="BUNDLE|none",
        help="scene bundle folder (with bundle.json) or bundle manifest to use instead of "
        "the setup's scene, fetching its pinned assets if needed; 'none' runs without a "
        "scene. The setup file is not changed. Omit to use the setup's own scene.",
    )


def _scene_choice(value: str | None) -> SceneOverride:
    """`none` selects no scene; any other value is a bundle path (use ./none for a folder)."""
    if value is None or value == NO_SCENE:
        return value
    return Path(value)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="interactionbench",
        description="Prepare, run, and inspect multi-actor interaction trials.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare", help="save the resolved reference of a setup")
    prep.add_argument("setup", type=Path)
    prep.add_argument("destination", type=Path)
    run = commands.add_parser("run", help="execute one trial of a setup and save its outcome")
    run.add_argument("setup", type=Path)
    _scene_option(run)
    run.add_argument("--run-id")
    run.add_argument("--live-view", type=int, metavar="PORT")
    run.add_argument("--viewer", metavar="NAME", help="launch a registered live viewer")
    run.add_argument("--registry", type=Path, metavar="PATH")
    inspect = commands.add_parser("inspect", help="display outcome metadata, result, and status")
    inspect.add_argument("outcome", type=Path)
    export = commands.add_parser("export", help="export the saved pose frames of an outcome")
    export.add_argument("outcome", type=Path)
    export.add_argument("destination", type=Path)
    export.add_argument(
        "--unfinished",
        action="store_true",
        help="export the committed prefix of an outcome that has no result",
    )
    check = commands.add_parser(
        "check-scene",
        help="resolve and validate a trial's static scene without starting a simulation",
    )
    check.add_argument("setup", type=Path)
    _scene_option(check)
    fetch = commands.add_parser(
        "fetch-scene-assets",
        help="download a visual scene document's missing assets next to it (bundles chosen "
        "with --scene fetch automatically)",
    )
    fetch.add_argument("scene", type=Path, help="interactionbench.visual_scene.v1 JSON file")
    view = commands.add_parser("view", help="open a registered visualization program")
    view.add_argument("source")
    view.add_argument("--viewer", required=True)
    view.add_argument("--registry", required=True, type=Path)
    motion = commands.add_parser(
        "import-motion",
        help="convert a raw paired InterHuman PKL into joint motion and a source model",
    )
    motion.add_argument("source", type=Path, help="downloaded InterHuman PKL (only read)")
    motion.add_argument("output", type=Path, help="new output directory; must not exist")
    motion.add_argument("--blender", type=Path, metavar="PATH", help="Blender executable")
    motion.add_argument(
        "--addon-module",
        action="append",
        metavar="NAME",
        help="SMPL-X add-on module to enable (repeatable; default tries the usual names)",
    )
    motion.add_argument(
        "--actors", nargs=2, metavar=("FIRST", "SECOND"), default=["person1", "person2"]
    )
    motion.add_argument("--timeout", type=float, default=3600.0, metavar="SECONDS")
    motion.add_argument("--fk-tolerance", type=float, default=1e-3, metavar="METRES")
    retarget = commands.add_parser(
        "retarget-setup", help="write the retargeting and tracking setups for an imported motion"
    )
    retarget.add_argument("imported", type=Path, help="output directory of import-motion")
    retarget.add_argument("setup_dir", type=Path, help="directory that receives both setups")
    retarget.add_argument("--retargeter", required=True, choices=("gmr", "omni"))
    retarget.add_argument("--model", required=True, help="target MJCF relative to setup_dir")
    retarget.add_argument("--robot", default="unitree_g1", help="GMR robot name")
    retarget.add_argument("--venv-python", help="OmniRetarget solver interpreter")
    retarget.add_argument("--holosoma-root", help="patched holosoma checkout for OmniRetarget")
    retarget.add_argument("--timestep-ns", type=int, default=5_000_000)
    retarget.add_argument(
        "--controller",
        default="pd",
        metavar="NAME",
        help="registered controller plugin for setup.json (default: built-in pd)",
    )
    retarget.add_argument(
        "--controller-settings",
        metavar="JSON",
        help="controller settings as a JSON object, written unchanged",
    )
    retarget.add_argument(
        "--grouping",
        choices=GROUPINGS,
        help="one controller for all actors or one per actor (default: together)",
    )
    retarget.add_argument(
        "--kp", type=float, help="default pd controller only, without --controller-settings (30)"
    )
    retarget.add_argument(
        "--kd", type=float, help="default pd controller only, without --controller-settings (2)"
    )
    return parser


def _import_motion(args: argparse.Namespace) -> None:
    from .motion_import import import_interhuman
    from .motion_import.pipeline import DEFAULT_ADDON_MODULES

    result = import_interhuman(
        args.source,
        args.output,
        blender=args.blender,
        addon_modules=args.addon_module or DEFAULT_ADDON_MODULES,
        actor_ids=args.actors,
        fk_tolerance_m=args.fk_tolerance,
        timeout_s=args.timeout,
    )
    print(result.directory)


def _retarget_setup(args: argparse.Namespace) -> None:
    from .motion_import import write_retarget_setup

    settings = None
    if args.controller_settings is not None:
        settings = parse_json(args.controller_settings, "--controller-settings")
    paths = write_retarget_setup(
        args.imported,
        args.setup_dir,
        retargeter=args.retargeter,
        model=args.model,
        robot=args.robot,
        venv_python=args.venv_python,
        holosoma_root=args.holosoma_root,
        timestep_ns=args.timestep_ns,
        kp=args.kp,
        kd=args.kd,
        controller=args.controller,
        controller_settings=settings,
        grouping=args.grouping,
    )
    for path in paths:
        print(path)


def _send_terminal(stream: Any, result: dict[str, Any], error: BaseException | None) -> None:
    """Offer the terminal message without letting a stream problem replace the outcome.

    With an `error` in flight, a failing send is attached to it as a note. After a
    finalized result, a failing send is reported on stderr; the stored result and the
    exit status stay as they are.
    """
    try:
        stream.complete(result)
    except Exception as failure:
        if error is not None:
            error.add_note(f"Sending the live terminal message also failed: {failure!r}")
        else:
            print(
                f"interactionbench: could not send the live terminal message: {failure!r}",
                file=sys.stderr,
            )


def _run(args: argparse.Namespace) -> int:
    run_id = args.run_id if args.run_id is not None else f"run-{uuid.uuid4().hex[:12]}"
    scene = _scene_choice(args.scene)
    if (args.viewer is None) != (args.registry is None):
        raise InteractionBenchError("--viewer and --registry must be given together")
    if args.live_view is None and args.viewer is None:
        try:
            outcome, result = run_attempt(args.setup, run_id, scene=scene)
        except KeyboardInterrupt:
            print(INTERRUPTED, file=sys.stderr)
            return 130
    else:
        from .live import LiveStream

        if args.live_view is not None and not 1 <= args.live_view <= 65535:
            raise InteractionBenchError("The live port must be between 1 and 65535")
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
                # The viewer is already running: choosing the scene, fetching its assets,
                # and building the simulation happen here, and the scene is announced
                # before the first frame, so a connected viewer only waits.
                outcome, result = run_attempt(
                    args.setup,
                    run_id,
                    scene=scene,
                    publish=stream.publish,
                    announce_scene=stream.announce_scene,
                )
            except BaseException as error:
                # Any failure or cancellation before a result exists, whatever its type:
                # viewers get one terminal message and no scene or frame is invented.
                # The original error and exit status are kept.
                cancelled = isinstance(error, KeyboardInterrupt)
                status = "cancelled" if cancelled else "failed"
                _send_terminal(stream, {"status": status, "last_verified_tick": None}, error)
                if not cancelled:
                    raise
                if viewer is not None:
                    stop_viewer(viewer)
                print(INTERRUPTED, file=sys.stderr)
                return 130
            _send_terminal(stream, result, None)
            if viewer is not None and result["status"] == "cancelled":
                stop_viewer(viewer)
    print(json.dumps({"outcome": str(outcome), "result": result}))
    code = 1
    if result["status"] == "completed":
        code = 0
    elif result["status"] == "terminated":
        termination = result.get("termination") or {}
        code = 0 if termination.get("success") is True else 1
    failure = result.get("failure")
    if failure is not None:
        print(
            f"interactionbench: {result['status']} during {failure['phase']}: {result['reason']}"
            f" (see {outcome / failure['diagnostics']})",
            file=sys.stderr,
        )
    cleanup = result.get("cleanup") or {}
    if cleanup.get("status") not in (None, "closed"):
        print(
            f"interactionbench: cleanup {cleanup['status']} after a {result['status']} trial: "
            f"{cleanup.get('message')} (see {outcome / cleanup['diagnostics']})",
            file=sys.stderr,
        )
        code = 1
    return code


def _check_scene(path: Path, choice: SceneOverride = None) -> dict[str, object]:
    """Choose and resolve a trial's scene exactly as `run` would, and check support.

    The simulation factory is looked up but never called, so no engine starts. A chosen
    bundle's missing pinned assets are fetched into the same cache `run` uses.
    """
    from .scenes import choose_scene

    setup = load_setup(path)
    selected = choose_scene(setup, choice)
    report: dict[str, object] = {"origin": selected.origin}
    if selected.bundle is not None:
        report["bundle"] = selected.bundle.record()
    # The same check as `run`, applied before the visual part, so nothing is downloaded
    # for a scene the simulation cannot realize.
    scene = selected.resolve(physical_support_check(setup))
    if scene is None:
        return {**report, "scene": None}
    report.update(identity=scene.identity(), scene=scene.document())
    if scene.assets:
        report["asset_origins"] = dict(scene.asset_origins)
    return report


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        match args.command:
            case "prepare":
                with prepare(args.setup) as prepared:
                    if prepared.reference is None:
                        raise InteractionBenchError("This setup does not use an offline reference")
                    document = prepared.reference.serialize(prepared.simulation.models)
                    write_json(args.destination, document)
                print(args.destination.resolve())
            case "run":
                return _run(args)
            case "inspect":
                print(json.dumps(inspect_outcome(args.outcome), indent=2))
            case "export":
                export_replay(args.outcome, args.destination, unfinished=args.unfinished)
                print(args.destination.resolve())
            case "check-scene":
                report = _check_scene(args.setup, _scene_choice(args.scene))
                print(json.dumps(report, indent=2))
            case "fetch-scene-assets":
                from .scenes import fetch_scene_assets

                for path in fetch_scene_assets(args.scene):
                    print(path)
            case "view":
                return launch(args.source, args.viewer, args.registry)
            case "import-motion":
                _import_motion(args)
            case "retarget-setup":
                _retarget_setup(args)
    except (InteractionBenchError, OSError, sqlite3.Error) as error:
        print(f"interactionbench: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
