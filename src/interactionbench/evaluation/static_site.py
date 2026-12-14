"""The static results site of an evaluation set, made by the evaluator's `export-site`.

`evalkit export-site` writes `manifest.json` (values from report.json, per-frame arrays from the
converted clips), the evaluation viewer `index.html` that reads it, `overview.html` with
`overview_data.js` (per-clip scenario check on the human, hand-gap series) and the scenario
builder files. The results server makes the same site for an evaluation set: one report per clip
with every evaluated method as a variant (named by the page's column) and the converted clips of
those methods. Each method's per-frame arrays are computed with the robot profile and the scenario
file its own evaluation kept (`inputs/robot.yaml`, `inputs/scenario.yaml`, at the trigger values
its report stores), never with another evaluation's profile or a packaged scenario of the same
name, so a custom scenario file (its own name, or a built-in name with its own pairs, phases or
success rule) is shown as it was evaluated.

The overview is the set's own (`evalkit.overview_site.build_overview` with the set's data): its
method columns, names and colours are the set's methods, each method lists its physics runs (the
controller and run of every evaluated Outcome) with their per-frame hand gap where the scenario
has one, and the key metrics table holds the set's kinematic metrics and physics headline values.
The scenario builder's presets are checked on the set's own clips. The site is assembled in a
staging folder and published atomically with `site-files.json`, the SHA-256 of every file, which
the server checks before it serves one.
"""

import csv
import dataclasses
import hashlib
import json
import logging
import re
import shutil
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Any

from ..files import publish_directory
from .redact import redact

LISTING = "site-files.json"


@lru_cache(maxsize=1)
def source_identity() -> str:
    """Cache exported pages per installed presentation, without hashing on every frame request.

    A server restart after an upgrade reads the new templates and builder code once. Old
    generated sites stay intact, but cannot mask the upgraded pages for unchanged run data.
    """
    from evalkit import builder_site, overview_site, site
    from evalkit.resources import WEB_DIR

    digest = hashlib.sha256()
    for path in sorted(WEB_DIR.rglob("*")):
        if path.is_file() and path.suffix in (".html", ".js", ".css", ".json"):
            digest.update(path.relative_to(WEB_DIR).as_posix().encode() + b"\0")
            digest.update(path.read_bytes())
    for name, path in (
        ("integration", Path(__file__)),
        ("builder", Path(builder_site.__file__)),
        ("overview", Path(overview_site.__file__)),
        ("site", Path(site.__file__)),
    ):
        digest.update(name.encode() + b"\0" + path.read_bytes())
    return digest.hexdigest()


def _public_data(text: str, suffix: str, roots: tuple[Path, ...]) -> str:
    """Redact data values, preserving JSON escaping and the site's static JavaScript.

    Generated data scripts are one `window.NAME = JSON;` assignment. Redacting their
    serialized text can consume one of a Windows path's escaped backslashes, leaving
    invalid JavaScript/JSON. Packaged program scripts contain no run-specific data.
    """
    if suffix == ".json":
        return json.dumps(redact(json.loads(text), roots), allow_nan=False) + "\n"
    assignment = re.fullmatch(r"(\s*window\.[\w.]+\s*=\s*)(.*?)(;\s*)", text, re.DOTALL)
    if assignment is None:
        return text
    value = json.loads(assignment[2])
    return assignment[1] + json.dumps(redact(value, roots), allow_nan=False) + assignment[3]


LIVE_COMMAND = (
    "interactionbench run SETUP --run-id RUN_ID --viewer godot "
    "--registry integrations/godot/viewers.toml"
)
LIVE_NOTE = (
    f"Live viewing belongs to a running trial: `{LIVE_COMMAND}` (from a source checkout; with "
    "your own registry file, give its path and one of its viewer names) opens the native Godot "
    "viewer on the trial's stream, and when the trial finalizes the viewer switches to its saved "
    "replay. Saved runs of this set replay in the 3D panes of the metrics page (Viewer tab); the "
    "run catalogue lists every run and its saved replay."
)
PHYSICS_LABEL = "Physics runs (InteractionBench outcomes)"
PHYSICS_NOTE = (
    "Physics runs are saved InteractionBench outcomes (root not pinned). A run's hand gap covers "
    "the frames its outcome observed; frames after its last state are absent, never filled."
)


def site_files(folder: Path) -> dict[str, str]:
    """{relative file name: SHA-256} of a built site (its `site-files.json`)."""
    listing = json.loads((folder / LISTING).read_text(encoding="utf-8"))
    if not isinstance(listing, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in listing.items()
    ):
        raise ValueError(f"{LISTING} is malformed")
    return listing


def build_site(page: Any, out: Path, log: logging.Logger, roots: tuple[Path, ...] = ()) -> Path:
    """Write the site of a built page (`webui.Page`) into the new folder `out`. Local folders in
    the written data (`roots`, the home folder) are redacted, as on every page of the server."""
    from evalkit.builder_site import write_builder_files
    from evalkit.io import load_npz, save_npz
    from evalkit.overview_site import build_overview
    from evalkit.resources import WEB_DIR
    from evalkit.site import export_site, scenario_from_file, stored_trigger

    from .webui import _columns, _records

    columns = _columns(page.items)
    out.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=".site-work-", dir=out.parent))
    staging = Path(tempfile.mkdtemp(prefix=".site-staging-", dir=out.parent))
    try:
        common = work / "common"
        common.mkdir()
        report_dirs = []
        catalogue: dict[str, Any] = {}
        # (clip, column) -> the robot profile and scenario file its evaluation kept
        kept: dict[tuple[str, str], tuple[Path, Path]] = {}
        for clip, items in sorted(page.clips.items()):
            records: list[dict[str, Any]] = []
            seen: set[str] = set()
            for item in sorted(items, key=lambda i: str(i.record.get("finished_at")), reverse=True):
                column = columns[item.key]
                if column in seen:
                    continue
                seen.add(column)
                own = [_kept_input(item, name) for name in ("robot.yaml", "scenario.yaml")]
                kept[(clip, column)] = (own[0], own[1])
                for record in _records(item, column):
                    record["result"]["meta"]["method"] = column
                    records.append(record)
                source = load_npz(item.folder / "common" / f"{item.clip}_{item.method}.npz")
                save_npz(
                    dataclasses.replace(source, method=column), common / f"{clip}_{column}.npz"
                )
                # The overview and the builder check the clip's human reference with the kept
                # scenario at the trigger it was evaluated with (a catalogue's overrides too).
                catalogue.setdefault(
                    clip,
                    {"scenario": str(own[1]), "trigger": stored_trigger(records[-1]["result"])},
                )
            folder = work / "reports" / clip
            folder.mkdir(parents=True)
            (folder / "report.json").write_text(json.dumps(records), encoding="utf-8")
            report_dirs.append(folder)

        def inputs_of(record: dict[str, Any]) -> tuple[Path, Any]:
            """Each record's arrays with its own evaluation's robot profile and scenario."""
            robot, scenario = kept[(str(record["clip_id"]), record["result"]["meta"]["method"])]
            return robot, scenario_from_file(scenario, record["result"])

        export_site(
            report_dirs,
            staging,
            npz_dir=common,
            metrics="full",
            index=WEB_DIR / "index.html",
            echo=log.info,
            inputs_of=inputs_of,
        )
        clips_config = work / "clips.yaml"
        clips_config.write_text(json.dumps({"clips": catalogue}), encoding="utf-8")
        # The builder's presets are checked on the set's own clips (export-site used the packaged
        # clips catalogue, whose clips this set need not have), keyed by the interaction type as
        # the set's own builder keys them.
        write_builder_files(staging, common, clips_config, echo=log.info)
        _key_presets_by_type(staging / "builder_presets.js")
        manifest = json.loads((staging / "manifest.json").read_text(encoding="utf-8"))
        overview_inputs = _overview_inputs(page, columns)
        build_overview(
            manifest,
            staging,
            None,
            common,
            clips_config,
            echo=log.info,
            physics_label=PHYSICS_LABEL,
            pd_note=PHYSICS_NOTE,
            live={
                "note": LIVE_NOTE,
                "links": [
                    {"label": "Metrics page of this set (3D replays)", "href": "../"},
                    {"label": "Run catalogue", "href": "/"},
                ],
            },
            **overview_inputs,
        )
        overview = staging / "overview_data.js"
        prefix = "window.OVERVIEW = "
        data = json.loads(overview.read_text(encoding="utf-8")[len(prefix) :].rstrip().rstrip(";"))
        for clip, entry in data["clips"].items():
            # The overview names each clip's scenario; the catalogue held the kept file's path.
            entry["scenario"] = (
                manifest["clips"].get(clip, {}).get("scenario") or Path(entry["scenario"]).stem
            )
        overview.write_text(prefix + json.dumps(data, allow_nan=False) + ";\n", encoding="utf-8")
        for path in staging.rglob("*"):
            if path.suffix in (".json", ".js") and path.is_file():
                path.write_text(
                    _public_data(path.read_text(encoding="utf-8"), path.suffix, roots),
                    encoding="utf-8",
                )
        listing = {
            path.relative_to(staging).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(staging.rglob("*"))
            if path.is_file() and not path.is_symlink()
        }
        (staging / LISTING).write_text(json.dumps(listing, indent=1) + "\n", encoding="utf-8")
        publish_directory(staging, out)
    finally:
        shutil.rmtree(work, ignore_errors=True)
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
    return out


def _kept_input(item: Any, name: str) -> Path:
    """A file the evaluation kept in `inputs/` (its robot profile or scenario), reached without a
    link; its bytes were checked against the record with the evaluation's other outputs."""
    from . import artifacts

    path = artifacts.contained_file(item.folder, f"inputs/{name}")
    if path is None:
        raise ValueError(f"the evaluation {item.folder.name} did not keep inputs/{name}")
    return path


def _key_presets_by_type(path: Path) -> None:
    """The builder's preset results keyed by the interaction type (the scenario name) the page
    looks them up by: the catalogue the site's builder read names each clip's kept scenario file
    by its path."""
    prefix = "window.BUILDER_PRESETS = "
    presets = json.loads(path.read_text(encoding="utf-8")[len(prefix) :].rstrip().rstrip(";"))
    keyed: dict[str, Any] = {}
    for value in presets.values():
        keyed.setdefault(str(value["scenario"]), value)
    path.write_text(prefix + json.dumps(keyed, allow_nan=False) + ";\n", encoding="utf-8")


def _overview_inputs(page: Any, columns: dict[str, str]) -> dict[str, Any]:
    """The set's own overview data (see `evalkit.overview_site.build_overview`)."""
    from .webui import _column_names, _controller, _display, _physics, _run_labels

    run_labels = _run_labels(page.items)
    order = sorted(set(columns.values()))
    display: dict[str, str] = _column_names(page.items, columns)
    physics: dict[str, dict[str, list[dict[str, Any]]]] = {}
    series: dict[str, dict[str, dict[str, Any]]] = {}
    metrics: dict[str, list[dict[str, Any]]] = {}
    newest: dict[tuple[str, str], Any] = {}
    for item in sorted(page.items, key=lambda i: str(i.record.get("finished_at")), reverse=True):
        newest.setdefault((item.clip, columns[item.key]), item)
    for (clip, column), item in sorted(newest.items()):
        metrics.setdefault(clip, []).extend(_kinematic_rows(item, column))
    for item in page.items:
        column, mode = columns[item.key], item.mode
        controller = _controller(item)
        key = f"{column}_physics_{mode}"
        label = f"{_display(controller)} · run {run_labels[item.key]}"
        status = item.results.get("physics") or {}
        block = _physics(item).get(controller)
        run: dict[str, Any] = {
            "id": key,
            "label": label,
            "controller": controller,
            "run": run_labels[item.key],
            "status": "available" if block is not None else "not_available",
            "detail": _physics_detail(block, status),
        }
        physics.setdefault(item.clip, {}).setdefault(column, []).append(run)
        if block is None:
            continue
        metrics.setdefault(item.clip, []).extend(_physics_rows(block, key, column, label))
        curve = _physics_curve(item, controller)
        if curve is not None:
            series.setdefault(item.clip, {})[key] = {
                "label": f"{display[column]}, {label}",
                "method": column,
                "gap_cm": curve,
                # the run's own frame rate: evaluations of one clip may be made at different rates
                "fps": (item.results.get("clip") or {}).get("fps"),
            }
    return {
        "methods": order,
        "display": display,
        "physics": physics,
        "physics_series": series,
        "metrics": metrics,
    }


def _physics_detail(block: dict[str, Any] | None, status: dict[str, Any]) -> str:
    if block is None:
        return str(status.get("reason") or "this run has no physics section")
    source = block.get("source") or {}
    coverage = source.get("coverage") or {}
    fall = block.get("fall") or {}
    fell = fall.get("first_fall_time_s")
    parts = [
        f"status {source.get('status')}",
        f"frames observed {coverage.get('frames_observed', source.get('kept_frames'))} of "
        f"{source.get('kept_frames')}",
        "no fall" if fell is None else f"first fall at {fell:.2f} s",
    ]
    return "; ".join(parts)


def _kinematic_rows(item: Any, column: str) -> list[dict[str, Any]]:
    path = item.folder / "metrics_long.csv"
    try:
        with path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
    except OSError:
        return []
    return [
        {
            "group": "kinematic",
            "metric_label": str(row.get("metric", "")).replace("_", " "),
            "metric": row.get("metric"),
            "variant": column,
            "method": column,
            "value": row.get("value"),
            "unit": row.get("unit", ""),
            "better": row.get("better", ""),
            "degenerate": row.get("degenerate", "0"),
            "status": "ok",
        }
        for row in rows
        if row.get("stage", "kinematic") == "kinematic"
    ]


def _physics_rows(
    block: dict[str, Any], variant: str, column: str, label: str
) -> list[dict[str, Any]]:
    """Headline values of one physics block, exactly as the report stores them."""
    fall = block.get("fall") or {}
    gap = (block.get("interaction") or {}).get("hand_gap_cm") or {}
    tracking = (block.get("tracking") or {}).get("all_frames") or {}
    mpjpe = [
        float(robot["mpjpe_m"])
        for robot in tracking.values()
        if isinstance(robot, dict) and isinstance(robot.get("mpjpe_m"), int | float)
    ]
    values = [
        ("physics_hand_gap_window_mean", "hand gap in the window (physics)", "cm", "lower",
         gap.get("physics_window_mean")),
        ("fell", "a robot fell (1 = yes)", "", "lower",
         1.0 if fall.get("first_fall_time_s") is not None else 0.0),
        ("first_fall_time_s", "first fall time", "s", "higher", fall.get("first_fall_time_s")),
        ("mpjpe_mean_of_robots", "mean joint-position error (mean of the robots)", "m", "lower",
         sum(mpjpe) / len(mpjpe) if mpjpe else None),
    ]  # fmt: skip
    return [
        {
            "group": "physics",
            "metric_label": text,
            "metric": key,
            "variant": variant,
            "variant_label": label,
            "method": column,
            "value": value,
            "unit": unit,
            "better": better,
            "degenerate": "0",
            "status": "ok",
        }
        for key, text, unit, better, value in values
        if value is not None
    ]


def _physics_curve(item: Any, controller: str) -> list[float | None] | None:
    """The per-frame physics hand gap (cm) of one run from the evaluation's gap_curves.json, its
    unobserved frames null."""
    path = item.folder / "gap_curves.json"
    try:
        curves = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    from evalkit.schemas import check

    check(curves, "gap_curves", "gap_curves.json")  # another or a newer version is never read
    candidate = (curves.get("candidates") or {}).get(f"{item.method}_physics_{controller}")
    if not isinstance(candidate, dict) or not isinstance(candidate.get("values"), list):
        return None
    values: list[float | None] = [float(v) for v in candidate["values"]]
    total = len((curves.get("candidates") or {}).get(item.method, {}).get("values") or values)
    return values + [None] * max(0, total - len(values))
