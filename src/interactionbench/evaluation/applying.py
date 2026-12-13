"""Apply an edited scenario to one clip of an evaluation set: the evaluations, computed again.

The results page's Rules tab (and its scenario builder) send a scenario for one clip of the set.
Apply recomputes every evaluation of that clip exactly as `evaluate` computed it, changing only the
scenario: each evaluation's own converted clip, robot profile, keypoint profiles, numerical
options and metric selection; its own height ratio (one report per evaluation, as `evaluate`
writes it, never one ratio shared across methods); and, for every physics run, the physics
section read again from the run's Outcome (`evalkit.ib_physics.attach_outcomes`, with the run's
model, whose bundle digest must still match). The per-frame hand-gap curves are exported again
for the applied scenario, for every evaluation with its own report, converted clip and robot
profile (and the exporter's self-check against that report), each physics run's series on its own
run's curve metadata, then combined without dropping a column or a run; every curve keeps its
evaluation's own height ratio and scaled-human series (`curves.merge`). Nothing is reused from the
stored evaluation that depends on the scenario: if a physics run cannot be recomputed, Apply fails
and says why instead of showing the old numbers beside new ones.

The work runs in a child process (`python -m interactionbench.evaluation.applying JOB.json`) so
the server can stop it after its time limit; it writes into the applied folder of the server's
state folder only:

- `report.json` (+ `report.txt`, `report.csv`): one record per profile of the newest evaluation
  of each column (as the page shows the column), with its physics section;
- `physics.json`: {column: {mode: physics block}} for every physics run of the clip, the mode
  being the run's ID on the page, so runs keep their identity;
- `curves.json`: {"status": "available", "curves": gap curves (one candidate per column and per
  physics run, each with its own `human_scaled`)} or {"status": "not_available", "reason": ...};
- `units.json`: every unit computed again, by the identity of its evaluation (its evaluation key,
  column and mode): its own report records (with its own physics section) and its own kinematic
  curve, so the page's Full results export of a physics run is that run's applied report, never
  the column's newest one;
- `clips/CLIP_COLUMN.npz`: the converted clips the report and the curves read.

The Rules tab's scenario document has the layout of a scenario file (`scenario_from_dict`), plus
the page's own `hard_limits` (pass/fail lines it checks itself). Share of window uses the
distance_share success rule. Arbitrary user metric definitions are still not executed.
"""

import json
import math
import sys
from pathlib import Path
from typing import Any

from .engine import untyped

# The keys of the scenario file the Rules tab writes (41_scenario.js SCENARIO_KEYS).
SCENARIO_KEYS = (
    "name", "tuned", "expect_contact", "contact_pairs", "trigger", "phases", "success",
    "torso_box", "sanity", "metric_scope", "hard_limits", "basis", "provenance",
)  # fmt: skip
CURVED = ("handshake", "hug")


def scenario_document(value: Any, name: str) -> dict[str, Any]:
    """A scenario document from the page, checked by the evaluator's own scenario loader, with its
    `name` set to `name` (the interaction type the clip was evaluated as, so the report's headline
    rows and per-frame curves are that type's). Raises ValueError with what is wrong."""
    from evalkit.scenarios.scenario import scenario_from_dict

    if not isinstance(value, dict):
        raise ValueError("the scenario must be an object")
    unknown = sorted(set(value) - set(SCENARIO_KEYS))
    if unknown:
        raise ValueError(f"unknown scenario keys {unknown}; a scenario has {list(SCENARIO_KEYS)}")
    document: dict[str, Any] = json.loads(json.dumps(value, allow_nan=False))
    document["name"] = name
    try:
        scenario_from_dict(document)
    except (KeyError, TypeError, AttributeError) as error:
        raise ValueError(f"the scenario is incomplete or malformed ({error})") from error
    return document


def scenario_text(document: dict[str, Any], note: str) -> str:
    """The scenario as a YAML file the evaluator loads (one `key: JSON` line per key, as the Rules
    tab writes it)."""
    lines = [f"# {note}"]
    lines += [
        f"{key}: {json.dumps(document[key], allow_nan=False)}"
        for key in SCENARIO_KEYS
        if key in document
    ]
    return "\n".join(lines) + "\n"


def _cm(metres: Any) -> str:
    value = float(metres) * 100.0
    return f"{value:g}" if math.isfinite(value) else "?"


def scenario_sentence(document: dict[str, Any]) -> str:
    """The applied scenario in words: the pairs, the trigger and the success rule."""
    pairs = ", ".join(
        f"{p.get('a')} to {p.get('b')}" + (" (both ways)" if p.get("symmetric") else "")
        for p in document.get("contact_pairs") or []
    )
    trigger = document.get("trigger") or {}
    success = document.get("success") or {}
    words = (
        f"{document.get('name')}: {pairs or 'no body-part pair'}; the window opens below "
        f"{_cm(trigger.get('tau_m', 0))} cm for {trigger.get('k_frames')} frames"
        f" (leniency {_cm(trigger.get('margin_m', 0))} cm, trim "
        f"{float((document.get('phases') or {}).get('hold_trim_frac', 0)) * 100:g}%)"
    )
    kind = success.get("type")
    if kind == "distance_duration":
        words += (
            f"; success: within {_cm(success.get('dist_m', 0))} cm for "
            f"{success.get('min_frames')} frames in a row"
        )
    elif kind == "distance_share":
        words += (
            f"; success: within {_cm(success.get('dist_m', 0))} cm on at least "
            f"{float(success['share_of_window']) * 100:g}% of the human window frames"
            " (not necessarily consecutive)"
        )
    elif kind == "none":
        words += "; no success task"
    else:
        words += f"; success: the {kind} rule"
    return words + "."


# ---- the child process ---------------------------------------------------------------------------


def _primary(runs: list[Any]) -> Any:
    profiles = [r.profile for r in runs]
    return "anatomical" if "anatomical" in profiles else (profiles[0] if profiles else None)


def unit_thresholds(unit: dict[str, Any]) -> Any:
    """Effective settings from this evaluation; legacy records retain their numerical options."""
    from evalkit.thresholds import ThresholdSettings

    from .engine import THRESHOLD_OPTIONS

    if unit.get("thresholds") is not None:
        return untyped(ThresholdSettings.from_snapshot)(unit["thresholds"])
    options = unit.get("options") or {}
    return ThresholdSettings.load(
        cli={
            threshold: (options[key], "saved evaluation option " + key)
            for key, threshold in THRESHOLD_OPTIONS.items()
            if options.get(key) is not None
        }
    )


def run_job(job: dict[str, Any]) -> None:
    """Compute the applied evaluations described by `job` (see `ResultsApp.apply`)."""
    import dataclasses

    from evalkit.cli_util import to_jsonable
    from evalkit.ib_physics import attach_outcomes, physics_text
    from evalkit.io import load_npz, save_npz
    from evalkit.registry import DEFAULT_SELECTION, resolve
    from evalkit.report import json_records, run_report
    from evalkit.report_workflow import report_text, write_outputs
    from evalkit.robot_config import load_robot_config
    from evalkit.scenarios.scenario import load_scenario

    out = Path(job["out"])
    scenario = untyped(load_scenario)(job["scenario"])
    clips = out / "clips"
    clips.mkdir(parents=True, exist_ok=True)
    shown: list[Any] = []
    physics: dict[str, dict[str, Any]] = {}
    keys: tuple[str, ...] | None = None
    computed: list[tuple[dict[str, Any], list[Any], Any]] = []
    for unit in job["units"]:
        robot = untyped(load_robot_config)(unit["robot"])
        clip = dataclasses.replace(untyped(load_npz)(unit["npz"]), method=unit["column"])
        options = unit.get("options") or {}
        settings = unit_thresholds(unit)
        from .engine import THRESHOLD_OPTIONS

        options = dict(options)
        options.update(
            {key: settings.value(threshold) for key, threshold in THRESHOLD_OPTIONS.items()}
        )
        unit["options"] = options
        unit["thresholds"] = settings.snapshot()
        recorded = list(unit.get("profiles") or [])
        profiles = [p for p in robot.profile_names() if p in recorded] or None
        runs = untyped(run_report)(
            [clip],
            scenario,
            robot,
            profiles,
            height_ratio=options.get("height_ratio"),
            source_files=[f"outcome {unit['run']}"],
            floor_height=settings.value("floor.height_m"),
            theta=settings.value("skating.theta_m_s"),
            contact_tolerance_cm=settings.value("contact.tolerance_cm"),
            near_ground_m=settings.value("skating.near_ground_m"),
            f1_taus=settings.value("f1.taus_m"),
            settings=settings,
        )
        if unit.get("outcome"):
            attach_outcomes(
                runs,
                [clip],
                [(unit["outcome"], unit["model"])],
                lambda profile, robot=robot: robot.with_profile(profile),
                lambda _clip: scenario,
                settings=settings,
            )
            primary = _primary(runs)
            blocks = next((r.result.get("physics_ib") or {}) for r in runs if r.profile == primary)
            if len(blocks) != 1:
                raise ValueError(f"run {unit['run']}: expected one physics section")
            physics.setdefault(unit["column"], {})[unit["mode"]] = next(iter(blocks.values()))
        if unit.get("representative"):
            save_npz(clip, clips / f"{clip.clip_id}_{unit['column']}.npz")
            shown += runs
            if keys is None and unit.get("metrics"):
                keys = tuple(unit["metrics"])
        computed.append((unit, runs, clip))
    from .definitions import normalization, thresholds_yaml

    selected = keys or tuple(resolve(DEFAULT_SELECTION))
    text = report_text(
        shown,
        selected,
        origins=[f"SCENARIO: applied on the results page ({job['scenario_name']})"],
        physics_part=physics_text(shown),
    )
    write_outputs(shown, out, selected, text, plots=False)
    own: dict[int, dict[str, Any]] = {}
    curves = _curves(scenario, computed, physics, own)
    units = [
        {
            "evaluation": unit.get("evaluation"),
            "evaluation_id": unit.get("evaluation_id"),
            "column": unit["column"],
            "mode": unit["mode"],
            "run": unit["run"],
            "thresholds": unit["thresholds"],
            "settings": {
                "schema": "interactionbench.scored-settings.v1",
                "scenario_yaml": Path(job["scenario"]).read_text(encoding="utf-8"),
                "robot_yaml": Path(unit["robot"]).read_text(encoding="utf-8"),
                "options": unit.get("options") or {},
                "profiles": unit.get("profiles") or [],
                "metrics": unit.get("metrics") or [],
                "thresholds": unit["thresholds"],
                "thresholds_yaml": thresholds_yaml(unit["thresholds"]),
                "normalization": normalization(untyped(json_records)(runs)),
            },
            "representative": bool(unit.get("representative")),
            "physics": bool(unit.get("outcome")),
            "records": untyped(json_records)(runs),
            "curves": own.get(index) if curves.get("status") == "available" else None,
        }
        for index, (unit, runs, _clip) in enumerate(computed)
    ]
    (out / "physics.json").write_text(
        json.dumps(untyped(to_jsonable)(physics), allow_nan=False), encoding="utf-8"
    )
    (out / "curves.json").write_text(
        json.dumps(untyped(to_jsonable)(curves), allow_nan=False), encoding="utf-8"
    )
    (out / "units.json").write_text(
        json.dumps(untyped(to_jsonable)(units), allow_nan=False), encoding="utf-8"
    )


def _curves(
    scenario: Any,
    computed: list[tuple[dict[str, Any], list[Any], Any]],
    physics: dict[str, dict[str, Any]],
    own: dict[int, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """The per-frame hand-gap curves of the applied evaluations, or why there are none.

    Each unit is exported as `evaluate` exports an evaluation (`write_curves`): its own report
    records, converted clip and robot profile (so its own keypoints and hand offsets, and the
    exporter's self-check against its own report), with its physics run's series on its own
    kinematic curve metadata. The units' curves are then combined (`curves.merge`) without
    dropping a column or a run, each keeping its own height ratio and scaled-human series.
    `own`, when given, receives each unit's own kinematic curve under its column (by the unit's
    index), what that unit's own passing targets are computed from."""
    import tempfile

    from evalkit.io import save_npz
    from evalkit.report import write_json
    from evalkit.tools import export_gap_curves

    from .curves import merge, physics_candidate

    if scenario.name not in CURVED:
        return {
            "status": "not_available",
            "reason": f"per-frame hand-gap curves exist for handshake and hug only, not "
            f"{scenario.name}",
        }
    parts = []
    with tempfile.TemporaryDirectory(prefix="interactionbench-applied-curves-") as work:
        for index, (unit, runs, clip) in enumerate(computed):
            column = unit["column"]
            # the unit's report and clip, and (apart: the exporter never writes next to a
            # report) the site folder its curves are exported into
            folder, site = Path(work) / "units" / str(index), Path(work) / "sites" / str(index)
            (folder / "clips").mkdir(parents=True)
            site.mkdir(parents=True)
            untyped(write_json)(folder / "report.json", runs)
            untyped(save_npz)(clip, folder / "clips" / f"{clip.clip_id}_{column}.npz")
            try:
                path = export_gap_curves.export(
                    str(folder / "report.json"),
                    str(folder / "clips"),
                    str(site / "export"),
                    None,
                    unit["robot"],
                    site=site,
                    echo=lambda _line: None,
                    scenario=scenario,
                )
                document = json.loads(Path(path).read_text(encoding="utf-8"))
            except (export_gap_curves.ExportError, ValueError, KeyError, OSError) as error:
                return {
                    "status": "not_available",
                    "reason": f"no per-frame curve for this scenario (run {unit['run']}): {error}",
                }
            kinematic = document["candidates"].get(column)
            if own is not None and kinematic is not None:
                own[index] = merge([(document, {column: column})]) or {}
            keys = {column: column} if unit.get("representative") else {}
            block = (physics.get(column) or {}).get(unit["mode"]) if unit.get("outcome") else None
            if kinematic is not None and block is not None:
                key = f"{column}_physics_{unit['mode']}"
                document["candidates"][key] = physics_candidate(kinematic, block)
                keys[key] = key
            parts.append((document, keys))
    curves = merge(parts)
    if curves is None:
        return {"status": "not_available", "reason": "no evaluation of the clip has a curve"}
    return {"status": "available", "curves": curves}


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print("usage: python -m interactionbench.evaluation.applying JOB.json", file=sys.stderr)
        return 2
    run_job(json.loads(Path(args[0]).read_text(encoding="utf-8")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
