"""Run the evaluator's metrics for one resolved Outcome into a folder.

This is the same pipeline as the legacy commands, called as functions on verified inputs:
`evalkit convert-ib` (the reference and human import to the common clip format, with its lineage
checks), `evalkit report --ib-outcome` (kinematic metrics, the physics section read from
`run.sqlite3`, report.txt/json/csv and figures), `evalkit export-long`, `evalkit summary` and the
per-frame hand-gap curves of handshake and hug scenarios. Numerical definitions are the
evaluator's own; nothing is recomputed here.
"""

import json
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .config import EvaluationConfig
from .context import RunContext
from .errors import EvaluationConfigError

BUILTIN_ROBOTS = "robots"


def untyped(function: Callable[..., Any]) -> Callable[..., Any]:
    """An evaluator function (the `evalkit` package has no type annotations) as an explicitly
    untyped callable, so typed code states where it calls into untyped code."""
    return function


def robot_config_path(config: EvaluationConfig) -> Path:
    """The robot YAML: a configured file, or a packaged profile by file name or `robot:` key."""
    from evalkit.resources import ROBOTS_DIR

    if isinstance(config.robot, Path):
        if not config.robot.is_file():
            raise EvaluationConfigError(
                f"The robot profile file {config.robot.name} does not exist"
            )
        return config.robot
    candidate = ROBOTS_DIR / f"{config.robot}.yaml"
    if candidate.is_file():
        return candidate
    import yaml

    for path in sorted(ROBOTS_DIR.glob("*.yaml")):
        document = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if document.get("robot") == config.robot:
            return path
    names = sorted(p.stem for p in ROBOTS_DIR.glob("*.yaml"))
    raise EvaluationConfigError(
        f"No packaged robot profile {config.robot!r}; packaged profiles: {names} (or give a YAML "
        "file such as robots/mine.yaml)"
    )


def _builtin_scenario(name: str) -> Path:
    from evalkit.resources import SCENARIOS_DIR

    path = SCENARIOS_DIR / f"{name}.yaml"
    if not path.is_file():
        names = sorted(p.stem for p in SCENARIOS_DIR.glob("*.yaml"))
        raise EvaluationConfigError(
            f"No packaged scenario {name!r}; packaged scenarios: {names} (or give a YAML file such "
            "as scenarios/mine.yaml)"
        )
    return path


def scenario_source(config: EvaluationConfig, clip: str) -> tuple[Any, Path, str, dict[str, Path]]:
    """(scenario, its YAML file, where it came from, every file read to choose it) for this clip.

    A configured `scenario` wins. Otherwise the clip is looked up in the clips catalogue (the
    configured `clips_config`, else the packaged one); a scenario file that catalogue names is
    read relative to the catalogue's folder, built-in names from the package.
    """
    from evalkit.scenarios.scenario import DEFAULT_CLIPS_CONFIG, load_clip_defaults, load_scenario

    if config.scenario is not None:
        path = (
            config.scenario
            if isinstance(config.scenario, Path)
            else _builtin_scenario(config.scenario)
        )
        if not path.is_file():
            raise EvaluationConfigError(f"The scenario file {path.name} does not exist")
        label = config.scenario if isinstance(config.scenario, str) else f"file {path.name}"
        return load_scenario(str(path)), path, f"scenario {label}", {"scenario": path}
    catalogue = Path(config.clips_config or DEFAULT_CLIPS_CONFIG)
    table = load_clip_defaults(catalogue)
    entry = table.get(str(clip))
    if entry is None:
        raise ValueError(
            f"clip {clip} is not in the clips catalogue {catalogue.name}; set `clip` to one of "
            f"{sorted(table)} or choose a `scenario`"
        )
    name = str(entry["scenario"])
    overrides = dict(entry.get("trigger") or {})
    given = Path(name)
    if given.suffix:
        path = given if given.is_absolute() else (catalogue.parent / given).resolve()
    else:
        path = _builtin_scenario(name)
    scenario = load_scenario(str(path), overrides)
    origin = (
        f"clips catalogue {catalogue.name}: clip {clip} -> {given.name} "
        f"(trigger overrides: {overrides or 'none'})"
    )
    return scenario, path, origin, {"clips_config": catalogue, "scenario": path}


THRESHOLD_OPTIONS = {
    "floor_height_m": "floor.height_m",
    "theta_m_s": "skating.theta_m_s",
    "contact_tolerance_cm": "contact.tolerance_cm",
}


def threshold_settings(config: EvaluationConfig) -> Any:
    from evalkit.thresholds import ThresholdSettings

    from .config import OPTION_DEFAULTS

    overrides = {
        threshold: (config.options[key], f"evaluation option {key}")
        for key, threshold in THRESHOLD_OPTIONS.items()
        if key in config.options
        and (key in config.option_overrides or config.options[key] != OPTION_DEFAULTS[key])
    }
    try:
        return untyped(ThresholdSettings.load)(config.thresholds, cli=overrides)
    except (ValueError, TypeError, OSError) as error:
        raise EvaluationConfigError(f"thresholds: {error}") from error


def input_files(config: EvaluationConfig, context: RunContext) -> dict[str, Path]:
    """Every file whose bytes the evaluation reads besides the Outcome and the human import, by
    role: the robot profile, the scenario actually used and, when the scenario was chosen through
    a clips catalogue, that catalogue too."""
    files = {"robot_config": robot_config_path(config)}
    files.update(scenario_source(config, context.clip)[3])
    if config.thresholds is not None:
        files["thresholds"] = config.thresholds
    return {role: Path(path) for role, path in files.items()}


def preflight(config: EvaluationConfig) -> None:
    """Check what can be checked before a trial runs: the evaluator is installed, the robot
    profile, keypoint profiles, scenario and metric selection exist. Raises EvaluationError."""
    from .errors import require_evaluator

    require_evaluator()
    from evalkit.registry import DEFAULT_SELECTION, RegistryError, resolve
    from evalkit.robot_config import load_robot_config

    threshold_settings(config)
    robot = load_robot_config(robot_config_path(config))
    if config.keypoint_profiles is not None:
        unknown = sorted(set(config.keypoint_profiles) - set(robot.profile_names()))
        if unknown:
            raise EvaluationConfigError(
                f"Unknown keypoint profiles {unknown}; the robot profile has "
                f"{robot.profile_names()}"
            )
    if config.scenario is not None:
        scenario_source(config, config.clip or "")
    elif config.clips_config is not None and not config.clips_config.is_file():
        raise EvaluationConfigError(
            f"The clips catalogue {config.clips_config.name} does not exist"
        )
    try:
        resolve(config.metrics or DEFAULT_SELECTION)
    except (RegistryError, KeyError, ValueError) as error:
        raise EvaluationConfigError(f"metrics: {error}") from error


def _limits(model: Path) -> dict[str, dict[str, list[float]]]:
    from evalkit.adapters import fk

    info = untyped(fk.joint_info)(untyped(fk.load_model)(str(model)))
    limits = {
        str(name): [float(lo), float(hi)]
        for name, lo, hi in zip(info["names"], info["lower"], info["upper"], strict=True)
    }
    return {"model": limits}


def _expect(text: str | None) -> tuple[str, float, float] | None:
    if not text:
        return None
    method, rest = text.split("@")
    tau, value = rest.split("=")
    return method, float(tau), float(value)


def run_metrics(context: RunContext, config: EvaluationConfig, out: Path) -> dict[str, Any]:
    """Compute every output into `out` and return facts for the evaluation record.

    The physics section is read from the Outcome only for completed or terminated executions (the
    statuses the evaluator's outcome reader accepts); otherwise the record says why it is absent.
    """
    from evalkit.adapters.ib import convert_reference, report_lines
    from evalkit.export_long import export_long
    from evalkit.ib_physics import attach_outcomes, physics_text
    from evalkit.io import save_npz
    from evalkit.registry import DEFAULT_SELECTION, resolve
    from evalkit.report import run_report
    from evalkit.report_workflow import report_text, write_outputs
    from evalkit.robot_config import load_robot_config
    from evalkit.summary import make_style, read_records, summary_json, summary_text

    assert context.reference is not None and context.model is not None
    assert context.human_import is not None
    out.mkdir(parents=True, exist_ok=True)
    robot = load_robot_config(robot_config_path(config))
    clip = convert_reference(
        context.reference,
        context.model,
        context.human_import,
        robot,
        clip_id=context.clip,
        method=context.method,
        human_fps=config.human_fps,
    )
    common = out / "common"
    save_npz(clip, common / f"{context.clip}_{context.method}.npz")
    scenario, scenario_file, origin, _ = scenario_source(config, context.clip)
    origins = [f"SCENARIO: {origin}", *report_lines(clip)]
    # The evaluation keeps the exact robot profile and scenario it used, so derived views (the
    # results page's Apply, its static site) never depend on files outside the result.
    inputs = out / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    robot_file = robot_config_path(config)
    shutil.copyfile(robot_file, inputs / "robot.yaml")
    scenario_text = scenario_file.read_text(encoding="utf-8")
    (inputs / "scenario.yaml").write_text(scenario_text, encoding="utf-8")
    (inputs / "scenario-resolved.json").write_text(
        json.dumps(_scenario_document(scenario), indent=1, sort_keys=True), encoding="utf-8"
    )
    settings = threshold_settings(config)
    (inputs / "thresholds-state.json").write_text(
        json.dumps(settings.snapshot(), indent=1), encoding="utf-8"
    )
    if config.thresholds is not None:
        shutil.copyfile(config.thresholds, inputs / "thresholds.yaml")
    options = dict(config.options)
    options.update({key: settings.value(threshold) for key, threshold in THRESHOLD_OPTIONS.items()})
    runs = run_report(
        [clip],
        scenario,
        robot,
        list(config.keypoint_profiles) if config.keypoint_profiles else None,
        height_ratio=options["height_ratio"],
        source_files=[f"outcome {context.run_id}"],
        floor_height=options["floor_height_m"],
        theta=options["theta_m_s"],
        contact_tolerance_cm=options["contact_tolerance_cm"],
        near_ground_m=settings.value("skating.near_ground_m"),
        f1_taus=settings.value("f1.taus_m"),
        settings=settings,
    )
    physics: dict[str, Any]
    if context.execution_status in ("completed", "terminated"):
        attach_outcomes(
            runs,
            [clip],
            [(context.outcome, context.model)],
            lambda profile: robot.with_profile(profile),
            lambda _clip: scenario,
            settings=settings,
        )
        physics = {"status": "available"}
    else:
        physics = {
            "status": "not_available",
            "reason": f"the execution status is {context.execution_status}; the physics section "
            "reads completed or terminated outcomes only",
        }
    keys = resolve(config.metrics or DEFAULT_SELECTION)
    text = report_text(
        runs,
        keys,
        origins=origins,
        physics_part=physics_text(runs),
        expect=_expect(options["expect_f1"]),
        limits=_limits(context.model),
    )
    write_outputs(
        runs,
        out,
        keys,
        text,
        plots=bool(options["plots"]),
        theme=str(options["theme"]),
        plot_tau=float(options["plot_tau_m"]),
    )
    report = out / "report.json"
    export_long(str(report), str(out / "metrics_long.csv"), config.metrics, echo=lambda _l: None)
    records = read_records([report])
    plain = make_style(None, True)
    (out / "summary.txt").write_text(summary_text(records, plain) + "\n", encoding="utf-8")
    (out / "summary.json").write_text(summary_json(records) + "\n", encoding="utf-8")
    curves = write_curves(out, report, common, robot_config_path(config), scenario)
    blocks = physics_blocks(report)
    coverage = None
    for per_controller in blocks.values():
        for block in per_controller.values():
            coverage = (block.get("source") or {}).get("coverage")
    if physics["status"] == "available":
        physics["coverage"] = coverage
    viewer = write_viewer(out / "viewer", context, config)
    if options["frames"]:
        from .frames import render_clip

        frames = render_clip(clip, context.model, robot, out / "frames", context.method)
    else:
        frames = {"status": "not_requested", "reason": "options.frames is false"}
    provenance = json.loads(clip.provenance)
    return {
        "viewer": viewer,
        "human": provenance.get("human_import"),
        "retargeter": ((provenance.get("reference") or {}).get("provenance") or {}).get(
            "retargeter"
        ),
        "scenario": scenario.name,
        "metrics": list(keys),
        "profiles": sorted({r.profile for r in runs}),
        "physics": physics,
        "curves": curves,
        "frames": frames,
        "thresholds": settings.snapshot(),
        "inputs": {
            "robot": robot.robot,
            "robot_file": robot_file.name,
            "scenario_file": scenario_file.name,
            "scenario_origin": origin,
        },
        "options": {
            key: options[key]
            for key in ("floor_height_m", "theta_m_s", "contact_tolerance_cm", "height_ratio")
        },
        "clip": {"frames": int(clip.n_frames), "fps": float(clip.fps)},
    }


def _scenario_document(scenario: Any) -> dict[str, Any]:
    """The resolved scenario (after catalogue trigger overrides) as plain JSON values."""
    import dataclasses

    def plain(value: Any) -> Any:
        if dataclasses.is_dataclass(value) and not isinstance(value, type):
            return {f.name: plain(getattr(value, f.name)) for f in dataclasses.fields(value)}
        if isinstance(value, dict):
            return {str(k): plain(v) for k, v in value.items()}
        if isinstance(value, list | tuple):
            return [plain(v) for v in value]
        if isinstance(value, float | int | str | bool) or value is None:
            return value
        return str(value)

    return plain(scenario)  # type: ignore[no-any-return]


def physics_blocks(report: Path) -> dict[str, dict[str, Any]]:
    """{method: {controller: physics block}} of the primary-profile records of a report.json."""
    from evalkit.schemas import check_records

    found: dict[str, dict[str, Any]] = {}
    records = check_records(json.loads(report.read_text(encoding="utf-8")), "report.json")
    profiles = {r.get("keypoint_profile") for r in records}
    primary = (
        "anatomical"
        if "anatomical" in profiles
        else (records[0].get("keypoint_profile") if records else None)
    )
    for record in records:
        if record.get("keypoint_profile") == primary and "physics_ib" in record["result"]:
            found[record["variant"]] = record["result"]["physics_ib"]
    return found


def write_curves(
    out: Path, report: Path, common: Path, robot: Path, scenario: Any
) -> dict[str, Any]:
    """gap_curves.json for handshake and hug scenarios (the evaluator's per-frame hand gap), with
    one physics candidate per controller. A physics series that ends early keeps only its observed
    frames; frames after its last observed state are absent, never filled."""
    from evalkit.tools import export_gap_curves

    if scenario.name not in ("handshake", "hug"):
        return {
            "status": "not_available",
            "reason": "per-frame hand-gap curves exist for handshake and hug only, not "
            f"{scenario.name}",
        }
    import tempfile

    # The exporter writes only into a new folder below its site root and never next to the report,
    # so it writes into a temporary site; the curves are copied into the result below.
    with tempfile.TemporaryDirectory(prefix="interactionbench-curves-") as site:
        path = export_gap_curves.export(
            str(report),
            str(common),
            str(Path(site) / "export"),
            None,
            str(robot),
            site=Path(site),
            echo=lambda _line: None,
            scenario=scenario,
        )
        curves = json.loads(Path(path).read_text(encoding="utf-8"))
    from .curves import physics_candidate

    for method, per_controller in physics_blocks(report).items():
        kinematic = curves["candidates"].get(method)
        if kinematic is None:
            continue
        for controller, block in per_controller.items():
            candidate = physics_candidate(kinematic, block)
            curves["candidates"][f"{method}_physics_{controller}"] = candidate
    (out / "gap_curves.json").write_text(json.dumps(curves, allow_nan=False), encoding="utf-8")
    return {"status": "available", "file": "gap_curves.json"}


REPLAY_HEAD = {
    "schema": "interactionbench.replay.v1",
    "coordinates": "right_handed_z_up_metres",
    "pose_layout": "xyz_qw_qx_qy_qz",
}
# A replay that carries the Outcome's saved static scene (as `interactionbench replay` writes).
SCENE_REPLAY_SCHEMA = "interactionbench.replay.v2"
SCENE_ASSETS = "scene.assets"


def write_viewer(out: Path, context: RunContext, config: EvaluationConfig) -> dict[str, Any]:
    """Replays for the browser viewer at the evaluation's frames, and the model's meshes.

    `kinematic.json` is the reference at the kept frames (MuJoCo forward kinematics of its qpos);
    `physics.json` holds the Outcome's own body poses at its sampled state nearest to each kept
    frame (only within half a sampling interval; a run that ended early has fewer frames, never a
    repeated last pose). Frame i has tick i and time i / fps, so a page's frame counter drives
    both. `model.glb` holds the visual meshes of the configured geom group when trimesh is
    installed and the model has such meshes; otherwise bodies are drawn as markers.

    A trial that ran in a saved static scene keeps it: both replays are
    `interactionbench.replay.v2` documents with the verified scene document, and the scene's asset
    files are copied (each checked against its recorded SHA-256) into `scene.assets/`, which the
    replays name. A saved scene that cannot be verified gives no replay (with the reason) rather
    than a replay in the wrong world.
    """
    import mujoco
    import numpy as np

    from evalkit.adapters.common import AdapterError, stride_for
    from evalkit.ib_physics import align_samples

    from ..api import InteractionBenchError
    from ..outcomes import OutcomeReader
    from ..scenes import export_scene_assets, read_saved_scene

    assert context.reference is not None and context.model is not None
    out.mkdir(parents=True, exist_ok=True)
    reader = OutcomeReader(context.outcome)
    try:
        saved = read_saved_scene(reader.directory, reader.metadata()[0])
    except InteractionBenchError as error:
        reason = f"the outcome's saved scene cannot be verified: {error}"
        missing = {"status": "not_available", "reason": reason}
        return {"scene": missing, "kinematic": missing, "physics": missing, "model": missing}
    scene: dict[str, Any] | None = None
    if saved is None:
        meta_scene: dict[str, Any] = {"status": "none", "reason": "the trial had no saved scene"}
    else:
        scene = {"scene": dict(saved.document), "scene_assets": None}
        if saved.assets is not None:
            export_scene_assets(saved, out / SCENE_ASSETS)
            scene["scene_assets"] = SCENE_ASSETS
        meta_scene = {
            "status": "available",
            "assets": scene["scene_assets"],
            "files": len(saved.asset_files()),
            **saved.identity(),
        }
    reference = json.loads(context.reference.read_text(encoding="utf-8"))
    times = np.asarray(reference["times_ns"], dtype=np.int64)
    native = 1e9 / float(np.median(np.diff(times)))
    stride = stride_for(native, config.human_fps)
    keep = np.arange(0, len(times), stride["stride"])
    fps = float(stride["output_fps"])
    model = mujoco.MjModel.from_xml_path(str(context.model))
    group = int(config.options["viewer_mesh_group"])
    meta: dict[str, Any] = {
        "fps": fps,
        "frames": int(len(keep)),
        "actors": list(context.actors),
        "scene": meta_scene,
    }
    mesh = out / "model.glb"
    try:
        from evalkit.third_party.ib_viewer import visuals

        # The group is passed to this export only: concurrent evaluations with other groups never
        # change each other's export.
        visuals.export(context.model, mesh, group=group)
        meta["model"] = {"status": "available", "file": "model.glb", "mesh_group": group}
    except ImportError:
        meta["model"] = {
            "status": "not_available",
            "reason": "trimesh is not installed (interactionbench[evaluation-web]); bodies are "
            "drawn as markers",
        }
    except ValueError as error:
        mesh.unlink(missing_ok=True)
        meta["model"] = {"status": "not_available", "reason": f"{error}; bodies are markers"}
    with_mesh = sorted(
        {
            int(model.geom_bodyid[g])
            for g in range(model.ngeom)
            if model.geom_bodyid[g] != 0
            and model.geom_group[g] == group
            and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH
        }
    )
    # Body roles and offsets come from this evaluation's robot profile, including marker-only
    # robots. The shared browser build contains no robot-specific measurement assumptions.
    from evalkit.robot_config import load_robot_config

    robot = untyped(load_robot_config)(robot_config_path(config))
    profiles = config.keypoint_profiles or robot.profile_names()
    robot = robot.with_profile("anatomical" if "anatomical" in profiles else profiles[0])
    wrists = {side: robot.keypoints.get(side + "_wrist") for side in ("left", "right")}
    bodies = {model.body(b).name: b for b in range(1, model.nbody)}
    measurement = None
    if all(name in bodies for name in wrists.values()):
        palm = {
            side: {
                "body": name,
                "offset": list(robot.hand_offset_m.get(side + "_wrist", [0, 0, 0])),
            }
            for side, name in wrists.items()
        }
        measurement = {"schema": "ib.measure.v1", "wrist": wrists, "palm": palm}
    (out / "measure.json").write_text(
        json.dumps(measurement or {"schema": "ib.measure.v1", "wrist": {}}), encoding="utf-8"
    )
    meta["measure"] = {
        "status": "available" if measurement else "not_available",
        "file": "measure.json",
    }
    ids = with_mesh if meta["model"]["status"] == "available" else list(range(1, model.nbody))
    if measurement:
        ids = sorted(set(ids) | {bodies[name] for name in wrists.values()})
    names = [model.body(b).name for b in ids]
    data = mujoco.MjData(model)
    frames = []
    for i, k in enumerate(keep):
        actors = {}
        for actor in context.actors:
            data.qpos[:] = reference["actors"][actor]["qpos"][int(k)]
            mujoco.mj_kinematics(model, data)
            actors[actor] = {
                "body_poses": {
                    n: [*map(float, data.xpos[b]), *map(float, data.xquat[b])]
                    for n, b in zip(names, ids, strict=True)
                }
            }
        frames.append({"tick": i, "time_s": i / fps, "actors": actors})
    _write_replay(out / "kinematic.json", f"{context.run_id}:reference", "completed", frames, scene)
    meta["kinematic"] = {"status": "available", "file": "kinematic.json", "frames": len(frames)}
    states = [row["state"] for row in reader.intervals() if row["state"] is not None]
    try:
        aligned = align_samples(
            times[keep].astype(np.float64) / 1e9, [float(s["time_s"]) for s in states], fps
        )
    except AdapterError as error:
        meta["physics"] = {"status": "not_available", "reason": str(error)}
        return meta
    physics = []
    for i, j in enumerate(aligned["sample_index"]):
        state = states[int(j)]
        physics.append(
            {
                "tick": i,
                "time_s": i / fps,
                "actors": {
                    actor: {
                        "body_poses": {
                            n: state["actors"][actor]["body_poses"][n]
                            for n in names
                            if n in state["actors"][actor]["body_poses"]
                        }
                    }
                    for actor in context.actors
                },
            }
        )
    status = str(context.execution_status)
    _write_replay(out / "physics.json", context.run_id, status, physics, scene)
    meta["physics"] = {
        "status": "available",
        "file": "physics.json",
        "frames": len(physics),
        "execution_status": status,
        "complete": bool(aligned["complete"]),
        "frames_total": int(aligned["frames_total"]),
    }
    return meta


def _write_replay(
    path: Path,
    run_id: str,
    status: str,
    frames: list[dict[str, Any]],
    scene: dict[str, Any] | None = None,
) -> None:
    """A replay.v1 document, or replay.v2 with `scene` ({scene, scene_assets}) when the trial had
    a saved scene."""
    document: dict[str, Any] = {
        **REPLAY_HEAD,
        "run_id": run_id,
        "execution_status": status,
        "frames": frames,
    }
    if scene is not None:
        document["schema"] = SCENE_REPLAY_SCHEMA
        document.update(scene)
    path.write_text(json.dumps(document, allow_nan=False), encoding="utf-8")
