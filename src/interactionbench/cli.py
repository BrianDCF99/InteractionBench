"""Command-line entry points for preparation, execution, inspection, replay and evaluation."""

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
# `run --evaluate`: the trial succeeded (exit 0 otherwise) but its evaluation did not complete.
EVALUATION_INCOMPLETE = 3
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
    run.add_argument(
        "--evaluate",
        action="store_true",
        help="evaluate the finalized outcome after the trial (needs --evaluation-config)",
    )
    run.add_argument(
        "--evaluation-config",
        type=Path,
        metavar="FILE",
        help="interactionbench.evaluation-config.v1 file for --evaluate",
    )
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
    evaluate = commands.add_parser(
        "evaluate",
        help="evaluate a finalized outcome with an evaluation config (results are stored beside "
        "the outcome and reused for identical inputs)",
    )
    evaluate.add_argument("outcome", type=Path)
    evaluate.add_argument("--config", required=True, type=Path, metavar="FILE")
    evaluate.add_argument(
        "--evaluations",
        type=Path,
        metavar="DIR",
        help="folder for the results (default: OUTCOME/evaluations)",
    )
    evaluate.add_argument(
        "--force",
        action="store_true",
        help="evaluate again even when a valid result exists (the previous one is quarantined)",
    )
    metrics = commands.add_parser(
        "metrics",
        help="run an evaluator (evalkit) command, e.g. `interactionbench metrics report ...`",
        add_help=False,
    )
    metrics.add_argument("arguments", nargs=argparse.REMAINDER)
    results = commands.add_parser(
        "results",
        help="serve the results UI for saved outcomes and evaluations on this computer",
    )
    results.add_argument(
        "--runs",
        action="append",
        required=True,
        type=Path,
        metavar="DIR",
        help="a folder of outcomes (repeatable)",
    )
    results.add_argument("--port", type=int, default=8780, help="local port (0 picks a free one)")
    results.add_argument("--open", action="store_true", help="open the page in a browser")
    results.add_argument(
        "--evaluation-config",
        action="append",
        default=[],
        type=Path,
        metavar="FILE",
        help="evaluation config the page may run (repeatable)",
    )
    results.add_argument(
        "--state",
        type=Path,
        metavar="DIR",
        help="folder for the server's replay cache, your interaction types and logs "
        "(default: a per-user cache folder)",
    )
    results.add_argument(
        "--max-depth",
        type=int,
        default=None,
        metavar="N",
        help="search outcomes up to N folders below each run folder (default 8)",
    )
    results.add_argument(
        "--web-viewer",
        type=Path,
        metavar="DIR",
        help="a browser viewer runtime built by `interactionbench web-viewer` (default: the "
        "newest one in the cache)",
    )
    web = commands.add_parser(
        "web-viewer",
        help="build the browser 3D viewer runtime once from Godot 4.4.1 and its web template",
    )
    web.add_argument("--godot", required=True, help="Godot 4.4.1 executable or Godot.app")
    web.add_argument(
        "--web-template",
        required=True,
        type=Path,
        help="web_nothreads_release.zip of the Godot 4.4.1 export templates",
    )
    web.add_argument("--out", type=Path, help="output folder (default: in the per-user cache)")
    web.add_argument("--check", action="store_true", help="check the inputs only")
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


def _evaluation_config(args: argparse.Namespace) -> Any:
    """Validate --evaluate before the trial starts, so a bad config never wastes a run."""
    if args.evaluate != (args.evaluation_config is not None):
        raise InteractionBenchError("--evaluate and --evaluation-config must be given together")
    if not args.evaluate:
        return None
    from .evaluation import load_evaluation_config, require_evaluator
    from .evaluation.engine import preflight

    config = load_evaluation_config(args.evaluation_config)
    require_evaluator()
    preflight(config)
    return config


def _run(args: argparse.Namespace) -> int:
    run_id = args.run_id if args.run_id is not None else f"run-{uuid.uuid4().hex[:12]}"
    scene = _scene_choice(args.scene)
    if (args.viewer is None) != (args.registry is None):
        raise InteractionBenchError("--viewer and --registry must be given together")
    evaluation_config = _evaluation_config(args)
    handoff: dict[str, Any] | None = None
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
            else:
                # The viewer switches to the saved replay; evaluation (below) never blocks it.
                from .handoff import deliver_replay

                try:
                    handoff = deliver_replay(stream, outcome, result)
                except InteractionBenchError as handoff_error:
                    print(
                        f"interactionbench: no replay hand-over: {handoff_error}", file=sys.stderr
                    )
    # The outcome is finalized and its Environment closed; the evaluation reads it once.
    evaluation_interrupted = False
    try:
        evaluation = _evaluate_after(outcome, result, evaluation_config)
    except KeyboardInterrupt:
        evaluation_interrupted = True
        evaluation = {"status": "cancelled", "reason": "interrupted during the evaluation"}
    printed: dict[str, Any] = {"outcome": str(outcome), "result": result}
    if handoff is not None:
        printed["replay"] = handoff
    if evaluation is not None:
        printed["evaluation"] = evaluation
    print(json.dumps(printed))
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
    if evaluation is not None and evaluation["status"] != "completed":
        print(
            f"interactionbench: evaluation {evaluation['status']}: {evaluation.get('reason')}",
            file=sys.stderr,
        )
        if code == 0:
            code = EVALUATION_INCOMPLETE
    return 130 if evaluation_interrupted else code


def _evaluate_after(outcome: Path, result: dict[str, Any], config: Any) -> dict[str, Any] | None:
    """Evaluate the finalized, closed outcome once; the execution result is never changed."""
    if config is None:
        return None
    from .evaluation import evaluate_finalized

    return evaluate_finalized(outcome, result, config)


def _evaluate(args: argparse.Namespace) -> int:
    from .evaluation import evaluate, load_evaluation_config

    config = load_evaluation_config(args.config)
    result = evaluate(args.outcome, config, evaluations_root=args.evaluations, force=args.force)
    print(json.dumps(result.summary(), indent=2))
    if result.status != "completed":
        print(f"interactionbench: evaluation {result.status}: {result.reason}", file=sys.stderr)
        return 1
    return 0


def _metrics(arguments: list[str]) -> int:
    """Delegate to the evaluator's own command line (`evalkit`), unchanged. A missing evaluation
    dependency is reported by `evalkit.entry` with the extra to install."""
    from evalkit.entry import main as evalkit_main

    try:
        return int(evalkit_main(arguments) or 0)
    except SystemExit as stop:
        if isinstance(stop.code, str):
            print(stop.code, file=sys.stderr)
            return 2
        return int(stop.code or 0)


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
            case "evaluate":
                return _evaluate(args)
            case "metrics":
                return _metrics(args.arguments)
            case "results":
                from .evaluation.server import serve_results

                return serve_results(
                    args.runs,
                    port=args.port,
                    open_browser=args.open,
                    evaluation_configs=args.evaluation_config,
                    state=args.state,
                    web_viewer=args.web_viewer,
                    max_depth=args.max_depth,
                )
            case "web-viewer":
                from .evaluation.web_runtime import build_web_viewer

                print(build_web_viewer(args.godot, args.web_template, args.out, check=args.check))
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
