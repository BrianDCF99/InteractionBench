"""The evaluator's four-tab metrics page (Library, Rules, Viewer, Results) for saved evaluations.

The page is the evaluator's own (`evalkit/web/metrics_prototype` with `demo_page.js`), unchanged
except for its `results` mode, which keeps the full Library and Rules menus. This module builds
the three generated scripts the page reads: `config.js` (the page configuration), `data.js` (the
report tables, library, viewer options, presets and scenario builder spec) and `demo.js` (the runs
behind each viewer, their physics blocks, the rendered frames and wrist overlays, the 3D replays
and the human provenance labels), plus the map from every URL the page can ask for to the result
file that answers it.

An evaluation set is all completed evaluations with one configuration name. For every Outcome the
newest valid result is used. Rows are clips (evaluations of the same human motion share a clip);
columns are the evaluated retargeting methods; each Outcome is one physics run of its clip and
method. Values come from the stored reports only; nothing is recomputed. Local paths are redacted.

Viewer panes: "Human mocap" shows the rendered stick figures of the human motion and "Retargeted
robot" the kinematic reference (rendered frames, or the 3D viewer when a browser viewer build is
available) or a physics run (the 3D viewer). The hand gap is drawn on rendered frames and written
beside 3D panes, from the same per-frame series as the charts.
"""

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..files import read_bytes
from . import artifacts
from .catalog import Catalog, Entry, evaluation_key
from .curves import merge as merge_curves
from .curves import problem as curves_problem
from .redact import redact

KIN_COLORS = ["#D85A30", "#378ADD", "#6b7280", "#B07C2A"]
PHYS_COLORS = ["#8F6FD0", "#1D9E75", "#B07C2A", "#C0508F", "#4c9f6b", "#5B8DB8"]
CONFIG_FILES = ("theme", "tabs", "metrics", "viewer")
SOURCE = "InteractionBench outcomes"
TEXT = {
    "physicsTitle": "Physics results (saved InteractionBench outcomes)",
    "physicsCardSuffix": ": InteractionBench outcome",
    "viewerIntro": "Saved InteractionBench runs in the InteractionBench viewer",
}
HOWTO = [
    ["Pick the clip.", " Library lists the interaction types and clips that have evaluations."],
    [
        "Pick the metrics and the scenario.",
        " Rules: choose metrics, pass/fail lines and the scenario; Apply to clip computes the"
        " clip's evaluations (kinematic and physics runs) again with it.",
    ],
    ["Open the Viewer.", " Choose a retargeting method and a physics run for each viewer."],
    ["Find the frames.", " Jump to flagged or worst frames; one timeline drives every viewer."],
    ["Export.", " Results: charts of the chosen metrics; Export downloads the numbers."],
]
# The page sends its requests to /api/...; on the results server each evaluation set has its own
# endpoints beside its page, so the generated script points those requests there.
FETCH_SHIM = (
    "(() => { const f = window.fetch.bind(window); window.fetch = (u, o) => "
    'f(typeof u === "string" && u.startsWith("/api/") ? "api/" + u.slice(5) : u, o); })();\n'
)


@dataclass(frozen=True)
class Item:
    """One completed evaluation of one Outcome."""

    entry: Entry
    folder: Path
    record: dict[str, Any]
    key: str
    summary: dict[str, Any]
    # the file-system signature of evaluation.json when the record was read (`record_unchanged`)
    stamp: tuple[int, ...] | None = None

    @property
    def clip(self) -> str:
        return str((self.record.get("outcome") or {}).get("clip"))

    @property
    def method(self) -> str:
        return str((self.record.get("outcome") or {}).get("method"))

    @property
    def results(self) -> dict[str, Any]:
        return dict(self.record.get("results") or {})

    @property
    def reference(self) -> str:
        return str((self.record.get("outcome") or {}).get("reference_sha256") or "")

    @property
    def mode(self) -> str:
        return "run" + self.entry.run_key[1:13]


@dataclass
class Page:
    """A built page: its scripts and every result file a URL below the page may return, as
    (evaluation, the output name its record lists). Files are read and checked against the
    record's SHA-256 when they are requested."""

    name: str
    scripts: dict[str, str]
    items: list[Item]
    # replay name -> the replay JSON, the model's meshes, the scene asset folder of the replay
    replays: dict[str, tuple[Item, str]] = field(default_factory=dict)
    meshes: dict[str, tuple[Item, str]] = field(default_factory=dict)
    assets: dict[str, tuple[Item, str]] = field(default_factory=dict)
    # (clip, viewer) -> the folder of its rendered frames
    frames: dict[tuple[str, str], tuple[Item, str]] = field(default_factory=dict)
    clips: dict[str, list[Item]] = field(default_factory=dict)
    fingerprint: str = ""
    snapshot: dict[str, Any] = field(default_factory=dict)


def collect(catalog: Catalog, name: str) -> list[Item]:
    """The newest valid completed evaluation named `name` of every Outcome. Output files are
    hashed again only when they changed (`artifacts.OutputVerifier`)."""
    return collect_set(catalog, name)[0]


def collect_set(catalog: Catalog, name: str) -> tuple[list[Item], list[dict[str, str]]]:
    """(the items of `collect`, the results of this set that were left out, with why): a result
    folder of this set whose record is damaged, a completed result whose files changed after the
    evaluation, or whose files the page reads are malformed (`item_problem`). One bad result never
    takes the set down; the page says what it left out."""
    items: list[Item] = []
    left_out: list[dict[str, str]] = []
    for entry in catalog.entries():
        if not catalog.valid(entry):
            continue
        run = _where(entry)
        found = False
        for folder, record, damage in artifacts.scan_results(entry.directory):
            if record is None:
                if folder.name.startswith(f"{name}-"):
                    left_out.append(
                        {"run": run, "reason": "the record is damaged: " + "; ".join(damage)}
                    )
                continue
            if record.get("name") != name or record.get("status") != "completed" or found:
                continue
            problems = catalog.verifier.problems(folder, record)
            if problems:
                left_out.append(
                    {"run": run, "reason": "its files changed after the evaluation: " + problems[0]}
                )
                continue
            key = evaluation_key(entry, folder.name)
            item = Item(entry, folder, record, key, catalog.summary(entry), record_stamp(folder))
            problem = item_problem(item)
            if problem is not None:
                left_out.append({"run": run, "reason": problem})
                continue
            items.append(item)
            found = True
    return items, left_out


def record_stamp(folder: Path) -> tuple[int, ...] | None:
    """The signature of a result's evaluation.json (device, inode, size, modification and change
    times), or None when it cannot be read."""
    import os

    try:
        info = os.lstat(folder / artifacts.RECORD_FILE)
    except OSError:
        return None
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def record_unchanged(item: Item) -> bool:
    """Whether the item's record file is still the one the page read (no file is read: a single
    frame request stays one file)."""
    return item.stamp is not None and record_stamp(item.folder) == item.stamp


def _where(entry: Entry) -> str:
    where = entry.relative if entry.relative != "." else ""
    return f"{entry.root.label}: {where}" if where else entry.root.label


def fingerprint(items: list[Item], extra: str = "") -> str:
    """The identity of a page's inputs: each evaluation's complete record (so an edited label,
    status or block rebuilds the page even when its ID and time stay) and `extra` (the library
    and what was left out). Output files are covered by their SHA-256 in the record, which the
    verifier checks against the files."""
    text = "\n".join(
        f"{i.key}:{i.folder.name}:{hashlib.sha256(_canonical(i.record)).hexdigest()}" for i in items
    )
    return hashlib.sha256((text + "\n" + extra).encode()).hexdigest()


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()


def record_text(record: dict[str, Any]) -> bytes:
    """The record as the page fingerprint sees it (for readers that compare it again)."""
    return _canonical(record)


# ---- the files of a result the page reads: checked before the page is built -------------------


def _block(value: Any, *path: str) -> Any:
    for key in path:
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return value


# Nested parts of a physics block the page dereferences (Viewer cards, Results table, export).
_PHYSICS_OBJECTS = (
    ("source",), ("fall",), ("fall", "robot1"), ("fall", "robot2"),
    ("fall", "robot1", "pelvis_m_first_second"), ("fall", "robot2", "pelvis_m_first_second"),
    ("interaction",), ("interaction", "hand_gap_cm"), ("interaction", "success"),
    ("interaction", "success", "physics"), ("tracking",), ("tracking", "all_frames"),
    ("tracking", "all_frames", "robot1"), ("tracking", "all_frames", "robot2"),
    ("contact_force",), ("contact_force", "robot1"), ("contact_force", "robot2"),
    ("contact_force", "robot_robot"), ("contact_force", "robot_robot", "contact_force_symmetry"),
    ("not_available",),
)  # fmt: skip


def physics_problem(block: Any) -> str | None:
    """Why a physics block cannot be shown, or None."""
    if not isinstance(block, dict):
        return "a physics block is not an object"
    for path in _PHYSICS_OBJECTS:
        if not isinstance(_block(block, *path), dict):
            return f"physics {'.'.join(path)} is not an object"
    for path in (("source", "reference_sha256"), ("source", "database_sha256")):
        if not isinstance(_block(block, *path), str):
            return f"physics {'.'.join(path)} is not text"
    if not all(isinstance(v, dict) for v in block["not_available"].values()):
        return "physics not_available lists something that is not an object"
    success = block["interaction"]["success"]["physics"]
    status = success.get("status")
    if status not in ("available", "partial", "not_available", "not_applicable"):
        return "physics success has an unknown status"
    if not isinstance(success.get("reason"), str):
        return "physics success reason is not text"
    if status in ("available", "partial"):
        if not isinstance(success.get("results"), dict):
            return "physics success results are not an object"
        if status == "available" and not any(
            isinstance(value, dict) and type(value.get("success")) is bool
            for value in success["results"].values()
        ):
            return "physics success has no available verdict"
        if not _positive(success.get("height_ratio_robot_over_human")):
            return "physics success has no valid fixed reference ratio"
        fields = ("window_frames", "window_frames_observed", "window_frames_not_observed")
        if any(type(success.get(key)) is not int or success[key] < 0 for key in fields):
            return "physics success window counts are malformed"
        if (
            success["window_frames"]
            != success["window_frames_observed"] + success["window_frames_not_observed"]
        ):
            return "physics success window counts disagree"
        for key, value in success["results"].items():
            if key == "note" and isinstance(value, str):
                continue
            if not isinstance(value, dict):
                return "physics success contains a malformed result"
            verdict = value.get("success")
            if (status == "available" and type(verdict) is not bool) or (
                status == "partial" and verdict is not None
            ):
                return "physics success verdict disagrees with its coverage"
            for count in ("n_window_frames", "n_frames_under_threshold", "required_window_frames"):
                if count in value and (type(value[count]) is not int or value[count] < 0):
                    return "physics success contains malformed frame counts"
    return None


def item_problem(item: Item) -> str | None:
    """Why the page cannot show this result, or None: its report.json, physics blocks, gap curves
    and rendered-frame index must have the shapes the page and the static site read. (Their bytes
    were checked against the record already; this catches a result that is consistent but
    malformed.) A document of another schema or a newer version is named as such."""
    from evalkit.page_data import page_data_from_records
    from evalkit.schemas import SchemaError

    try:
        records = _report(item)
        if not records or not all(
            isinstance(r, dict) and isinstance(r.get("result"), dict) for r in records
        ):
            return "report.json holds no records"
        page_data_from_records(_records(item, item.method))
        blocks = _physics(item)
        for block in blocks.values():
            problem = physics_problem(block)
            if problem is not None:
                return problem
        if (item.folder / "gap_curves.json").is_file():
            curves = json.loads(read_bytes(item.folder / "gap_curves.json").decode("utf-8"))
            problem = curves_problem(curves)
            if problem is not None:
                return problem
        _frames_info(item)
        from .definitions import saved_settings

        settings = saved_settings(item.folder, item.results)
        if settings.get("scenario_yaml"):
            import yaml

            from evalkit.scenarios.scenario import scenario_from_dict

            scenario_from_dict(yaml.safe_load(settings["scenario_yaml"]))
    except SchemaError as error:
        return str(error)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, IndexError) as error:
        return f"its files are malformed ({type(error).__name__})"
    return None


def library_text(library: Any) -> str:
    """The library as it enters a page's fingerprint (before the page adds the set's clips)."""
    return json.dumps(library, sort_keys=True)


def page_fingerprint(
    items: list[Item], library: Any, left_out: list[dict[str, str]] | None = None
) -> str:
    """The fingerprint of a page built from exactly these inputs (`build_page` sets it)."""
    return fingerprint(items, library_text(library) + "\n" + json.dumps(left_out or []))


def evaluation_sets(catalog: Catalog) -> list[dict[str, Any]]:
    """Every evaluation name with completed results: how many Outcomes and which clips."""
    found: dict[str, dict[str, Any]] = {}
    for entry in catalog.entries():
        names_seen: set[str] = set()
        for _folder, record in artifacts.list_results(entry.directory):
            name = record.get("name")
            if record.get("status") != "completed" or not isinstance(name, str):
                continue
            if name in names_seen:
                continue
            names_seen.add(name)
            item = found.setdefault(name, {"name": name, "outcomes": 0, "clips": set()})
            item["outcomes"] += 1
            item["clips"].add(str((record.get("outcome") or {}).get("clip")))
    return [
        {"name": v["name"], "outcomes": v["outcomes"], "clips": sorted(v["clips"])}
        for v in sorted(found.values(), key=lambda v: str(v["name"]))
    ]


def _display(name: str) -> str:
    from evalkit.tools.ib_manifest import display

    return str(display(name))


# Separates a method from the reference prefix in a column ID. An evaluated method is a name
# (letters, digits, `_`, `.`, `-`), so `~` never occurs in one; the uniqueness pass below still
# separates a column from any method an evaluation record names, whatever it is spelled like.
COLUMN_SEPARATOR = "~"
REFERENCE_PREFIX = 6


def _identity(item: Item, split: bool) -> tuple[str, str | None]:
    """What a column stands for: the method, and the full reference when one method has several
    references on one clip."""
    return (item.method, item.reference if split else None)


def _columns(items: list[Item]) -> dict[str, str]:
    """evaluation key -> column ID. A column is a method, or a method and its reference where one
    method has several references on a clip. Columns are distinct exactly when what they stand
    for is distinct: reference prefixes grow (up to the full SHA-256) until no two references of a
    method share one, and an ID that still equals another column's (a method spelled like a
    method and a reference) is numbered. The reference stays readable as a prefix."""
    references: dict[tuple[str, str], set[str]] = {}
    for item in items:
        references.setdefault((item.clip, item.method), set()).add(item.reference)
    identity = {
        item.key: _identity(item, len(references[(item.clip, item.method)]) > 1) for item in items
    }
    wanted = sorted(set(identity.values()), key=lambda i: (i[0], i[1] is not None, i[1] or ""))
    length = {i: REFERENCE_PREFIX for i in wanted if i[1] is not None}

    def name(i: tuple[str, str | None]) -> str:
        method, reference = i
        if reference is None:
            return method
        return f"{method}{COLUMN_SEPARATOR}{reference[: length[i]]}"

    while True:
        groups: dict[str, list[tuple[str, str | None]]] = {}
        for i in wanted:
            groups.setdefault(name(i), []).append(i)
        clashes = [group for group in groups.values() if len(group) > 1]
        grown = False
        for group in clashes:
            for i in group:
                if i[1] is not None and length[i] < len(i[1]):
                    length[i] += 1
                    grown = True
        if not grown:
            break
    taken: dict[str, tuple[str, str | None]] = {}
    final: dict[tuple[str, str | None], str] = {}
    for i in wanted:
        column, n = name(i), 1
        while column in taken:
            n += 1
            column = f"{name(i)}{COLUMN_SEPARATOR}{n}"
        taken[column] = i
        final[i] = column
    return {key: final[i] for key, i in identity.items()}


def retargeter_name(results: dict[str, Any]) -> str | None:
    """The retargeter's name an evaluation recorded (`results.retargeter`, the reference's saved
    provenance): the `name` InteractionBench writes beside the retargeter's identity, else the
    identity's own `name` (a provenance that records only `identity`, as
    `evalkit.tools.ib_manifest.retargeter_of` reads it); None when neither is recorded.
    InteractionBench writes both with the same value."""
    block = results.get("retargeter")
    if not isinstance(block, dict):
        return None
    identity = block.get("identity")
    for name in (block.get("name"), identity.get("name") if isinstance(identity, dict) else None):
        if isinstance(name, str) and name:
            return name
    return None


def _column_names(items: list[Item], columns: dict[str, str]) -> dict[str, str]:
    """column -> the label shown for it: the retargeter's display name (`retargeter_name`, else
    the method), with the reference prefix the column ID carries (and its number when a method
    name looked like another column). Labels only: the column IDs are `_columns`'."""
    labels = {}
    for column in sorted(set(columns.values())):
        sample = next(i for i in items if columns[i.key] == column)
        label = _display(retargeter_name(sample.results) or sample.method)
        if column != sample.method:
            extra = column[len(sample.method) :].lstrip(COLUMN_SEPARATOR)
            label += f" ({extra.replace(COLUMN_SEPARATOR, ' #')})"
        labels[column] = label
    return labels


def _report(item: Item) -> list[dict[str, Any]]:
    """The evaluation's report records, their versions and their physics blocks' checked."""
    from evalkit.schemas import check_records

    records = json.loads(read_bytes(item.folder / "report.json").decode("utf-8"))
    return list(check_records(records, "report.json"))


def _records(item: Item, column: str) -> list[dict[str, Any]]:
    records = _report(item)
    for record in records:
        record["variant"] = column
        if isinstance(record.get("result"), dict):
            meta = record["result"].get("meta")
            if isinstance(meta, dict):
                meta["variant"] = column
    return records


def own_table(
    records: list[dict[str, Any]], clip: str, curves: dict[str, Any] | None
) -> dict[str, Any] | None:
    """One evaluation's own table (one column) built from its own report records, with its own
    kinematic curve when there is one: what its passing-target verdicts are computed from, never
    the table of another evaluation of its column."""
    from evalkit.page_data import page_data_from_records

    table = next(
        (t for t in page_data_from_records(records)["tables"] if t["clip_id"] == clip), None
    )
    if table is not None and curves is not None:
        table["curves"] = curves
    return table


def _own_curves(item: Item, column: str) -> dict[str, Any] | None:
    """The evaluation's own kinematic curve under its column (from its gap_curves.json), or None."""
    path = item.folder / "gap_curves.json"
    if not path.is_file():
        return None
    try:
        loaded = json.loads(read_bytes(path).decode("utf-8"))
    except (OSError, ValueError):
        return None
    if curves_problem(loaded) is not None or item.method not in loaded["candidates"]:
        return None
    return merge_curves([(loaded, {item.method: column})])


def evaluation_entries(
    items: list[Item],
    columns: dict[str, str],
    run_labels: dict[str, str],
    representative: dict[tuple[str, str], Item],
) -> list[dict[str, Any]]:
    """Every evaluation of the page by its stable identity (its evaluation key), for the Full
    results export: the clip, column and physics mode (the run) it is shown as, and its own full
    report records with its own table. A column's newest evaluation (whose records are the
    column's, in `reports`) names them instead of holding a second copy (`records_in`); every
    other evaluation (an older run of the column, a repeat of the same controller) keeps its own,
    so a physics viewer of that run exports that run's report, never the column's newest."""
    from .definitions import saved_settings

    shown = {item.key for item in representative.values()}
    entries = []
    for item in items:
        column = columns[item.key]
        entry: dict[str, Any] = {
            "id": item.key,
            "outcome_key": item.entry.run_key,
            "clip": item.clip,
            "column": column,
            "mode": item.mode,
            "run": run_labels[item.key],
            "evaluation_id": item.record.get("evaluation_id"),
            "representative": item.key in shown,
            "settings": saved_settings(item.folder, item.results),
        }
        if entry["representative"]:
            entry["records_in"] = "reports"
        else:
            records = _records(item, column)
            entry["records"] = records
            entry["table"] = own_table(records, item.clip, _own_curves(item, column))
        entries.append(entry)
    return entries


def _physics(item: Item) -> dict[str, Any]:
    records = _report(item)
    profiles = {r.get("keypoint_profile") for r in records}
    primary = (
        "anatomical"
        if "anatomical" in profiles
        else (records[0].get("keypoint_profile") if records else None)
    )
    for record in records:
        if record.get("keypoint_profile") == primary and "physics_ib" in record["result"]:
            return dict(record["result"]["physics_ib"])
    return {}


def _controller(item: Item) -> str:
    blocks = _physics(item)
    return next(iter(blocks), None) or str(item.summary.get("controller") or "run")


def _embed(data: Any) -> str:
    from evalkit.tools.build_metrics_page import embed

    return str(embed(data))


def page_config(scenarios: list[str]) -> dict[str, Any]:
    from evalkit.resources import PROTOTYPE_DIR

    config = {
        name: json.loads((PROTOTYPE_DIR / "config" / f"{name}.json").read_text(encoding="utf-8"))
        for name in CONFIG_FILES
    }
    known = config["tabs"]["scenarios"]
    for scenario in scenarios:
        if scenario not in known:
            known[scenario] = scenario.replace("_", " ").capitalize()
    config["theme"]["tag"] = "Saved InteractionBench outcomes"
    config["theme"]["licence"] = (
        "Derived from your saved outcomes and human motion imports; keep their licences."
    )
    return config


def _human_banner(labels: dict[str, str]) -> tuple[str, str]:
    """(page-wide short label, banner) from each run's human provenance label."""
    distinct = sorted(set(labels.values()))
    if not distinct:
        return "human: no runs", "No evaluated runs in this set."
    if len(distinct) == 1:
        return distinct[0], f"InteractionBench results. {distinct[0]}."
    parts = "; ".join(
        f"{label}: {', '.join(sorted(k for k, v in labels.items() if v == label))}"
        for label in distinct
    )
    return "human: sources differ between runs (see each viewer)", (
        "InteractionBench results. The human motion does not come from one extraction: " + parts
    )


def _run_labels(items: list[Item]) -> dict[str, str]:
    """evaluation key -> run label: the recorded run ID, with the folder (relative to its run
    root) where several Outcomes recorded the same run ID."""
    ids: dict[str, int] = {}
    for item in items:
        run_id = str(item.summary.get("run_id") or item.entry.relative)
        ids[run_id] = ids.get(run_id, 0) + 1
    labels = {}
    for item in items:
        run_id = str(item.summary.get("run_id") or item.entry.relative)
        if ids[run_id] > 1:
            where = item.entry.relative if item.entry.relative != "." else item.entry.root.label
            labels[item.key] = f"{run_id} ({item.entry.root.label}: {where})"
        else:
            labels[item.key] = run_id
    return labels


def _frames_info(item: Item) -> dict[str, Any] | None:
    frames = item.results.get("frames") or {}
    if frames.get("status") != "available":
        return None
    folder = item.folder / "frames"
    try:
        index = json.loads(read_bytes(folder / "frames.json").decode("utf-8"))
        overlay = json.loads(read_bytes(folder / "overlay.json").decode("utf-8"))
    except (OSError, ValueError):
        return None
    # The page reads each view's frame count and rate and each overlay's image size and wrists
    # (four projected [x, y] points per frame), and embeds both as strict JSON.
    if not isinstance(index, dict) or not isinstance(overlay, dict):
        raise ValueError("the rendered-frame index is not an object")
    for part in ("kinematic", "human"):
        view = index.get(part)
        if view is not None and not (
            isinstance(view, dict)
            and isinstance(view.get("n_frames"), int)
            and not isinstance(view["n_frames"], bool)
            and view["n_frames"] > 0
        ):
            raise ValueError(f"the rendered {part} frames have no frame count")
        if view is not None and "fps" in view and not _positive(view["fps"]):
            raise ValueError(f"the rendered {part} frames have no frame rate")
        drawn = overlay.get(part)
        if drawn is not None and not (
            isinstance(drawn, dict)
            and isinstance(drawn.get("size"), list)
            and len(drawn["size"]) == 2
            and all(_positive(v) for v in drawn["size"])
            and isinstance(drawn.get("wrists"), list)
            and all(_points(frame) for frame in drawn["wrists"])
        ):
            raise ValueError(f"the {part} overlay is malformed")
        json.dumps([view, drawn], allow_nan=False)
    return {"index": index, "overlay": overlay, "folder": folder}


def _positive(value: Any) -> bool:
    return (
        isinstance(value, int | float)
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value > 0
    )


def _points(frame: Any) -> bool:
    """One frame of an overlay: the four wrists, each an [x, y] pair of numbers."""
    return (
        isinstance(frame, list)
        and len(frame) == 4
        and all(
            isinstance(p, list)
            and len(p) == 2
            and all(
                isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(v)
                for v in p
            )
            for p in frame
        )
    )


def library_for_items(items: list[Item], library: dict[str, Any]) -> dict[str, Any]:
    """Annotate a library with this set's saved clips, including kept custom scenarios."""
    import copy

    import yaml

    library = copy.deepcopy(library)
    clips_by_type: dict[str, list[str]] = {}
    for item in items:
        kind = str(item.results.get("scenario"))
        clips_by_type.setdefault(kind, [])
        if item.clip not in clips_by_type[kind]:
            clips_by_type[kind].append(item.clip)
    known_types = {kind["id"] for kind in library["types"]}
    for kind in library["types"]:
        kind["clips"] = [{"clip": c, "source": SOURCE} for c in clips_by_type.get(kind["id"], [])]
    for kind_id, clips in clips_by_type.items():
        if kind_id not in known_types:
            # A custom scenario file evaluated under its own name gets its own interaction type,
            # described by the scenario the evaluation kept (inputs/scenario.yaml).
            sample = next(i for i in items if str(i.results.get("scenario")) == kind_id)
            try:
                text = read_bytes(sample.folder / "inputs" / "scenario.yaml").decode("utf-8")
                doc = yaml.safe_load(text)
            except (OSError, yaml.YAMLError):
                text, doc = None, None
            library["types"].append(
                {
                    "id": kind_id,
                    "name": kind_id.replace("_", " ").capitalize(),
                    "also_known_as": [],
                    "stub": text is None,
                    "based_on": None,
                    "scenario": text,
                    "doc": doc,
                    "clips": [{"clip": c, "source": SOURCE} for c in clips],
                }
            )
    library["sources"] = [SOURCE]
    return library


def build_page(
    catalog: Catalog,
    name: str,
    user_dir: Path,
    *,
    web_viewer: bool,
    viewer_note: str = "",
    roots: tuple[Path, ...] = (),
    items: list[Item] | None = None,
    library: dict[str, Any] | None = None,
    left_out: list[dict[str, str]] | None = None,
) -> Page:
    """The page of one evaluation set (see the module docstring). `items`, `library` and
    `left_out` are the collected evaluations, the interaction library and the results of the set
    that were left out (`collect_set`) when the caller already has them; the page's fingerprint is
    made from exactly these inputs (`page_fingerprint`)."""
    import yaml

    from evalkit.data_sources import data_sources
    from evalkit.library import library_data
    from evalkit.page_data import page_data_from_records
    from evalkit.resources import CONFIG_DIR, PRESETS_DIR, SCENARIOS_DIR
    from evalkit.schemas import stamp as schema_stamp
    from evalkit.viewer_options import viewer_options

    if items is None:
        items, left_out = collect_set(catalog, name)
    left_out = list(left_out or [])
    if library is None:
        library = library_data(user_dir=user_dir)
    stamp = page_fingerprint(items, library, left_out)
    columns = _columns(items)
    run_labels = _run_labels(items)
    by_clip: dict[str, list[Item]] = {}
    for item in items:
        by_clip.setdefault(item.clip, []).append(item)
    representative: dict[tuple[str, str], Item] = {}
    for item in sorted(items, key=lambda i: str(i.record.get("finished_at")), reverse=True):
        representative.setdefault((item.clip, columns[item.key]), item)
    records: list[dict[str, Any]] = []
    for (_clip, column), item in sorted(representative.items()):
        records += _records(item, column)
    data = (
        page_data_from_records(records)
        if records
        else {**schema_stamp("page_data"), "tables": [], "labels": {}}
    )
    scenarios = sorted({str(item.results.get("scenario")) for item in items})
    config = page_config(scenarios)
    demo_menu = yaml.safe_load((CONFIG_DIR / "demo.yaml").read_text(encoding="utf-8"))
    library = library_for_items(items, library)
    clips_by_type = {
        kind["id"]: [clip["clip"] for clip in kind["clips"]]
        for kind in library["types"]
        if kind["clips"]
    }
    fps = next((float(i.results.get("clip", {}).get("fps", 30.0)) for i in items), 30.0)
    sources = [
        {
            "name": SOURCE,
            "skeleton": "SMPL 22-joint body (InteractionBench motion import)",
            "fps": fps,
            "basis": "the human motion imports the evaluated references were retargeted from",
        }
    ]
    sources += [s for s in data_sources() if s["name"] != SOURCE]
    page = Page(name=name, scripts={}, items=items, clips=by_clip)
    viewer_meta: dict[str, int] = {}
    # replay -> its own frame count and rate: evaluations of one clip may be made at different
    # rates, and every pane is placed on the page's shared timeline by its own rate
    timing: dict[str, dict[str, Any]] = {}
    replays: dict[str, dict[str, dict[str, str]]] = {}
    runs: dict[str, dict[str, Any]] = {}
    human_runs: dict[str, dict[str, str]] = {}
    human_labels: dict[str, str] = {}
    physics: dict[str, dict[str, dict[str, Any]]] = {}
    choices: dict[str, dict[str, dict[str, str | None]]] = {}
    names: dict[str, str] = {}
    colors: dict[str, str] = {}
    method_names: dict[str, str] = {}
    mode_names: dict[str, str] = {"kinematic": "None (kinematic)"}
    modes: list[str] = []
    frames_meta: dict[str, dict[str, Any]] = {}
    overlay: dict[str, dict[str, Any]] = {}
    all_columns = sorted(set(columns.values()))
    labels = _column_names(items, columns)
    for index, column in enumerate(all_columns):
        label = labels[column]
        method_names[column] = label
        names[column] = f"{label}, kinematic"
        colors[column] = KIN_COLORS[index % len(KIN_COLORS)]
    for (clip, column), rep in representative.items():
        viewer = rep.results.get("viewer") or {}
        if web_viewer and (viewer.get("kinematic") or {}).get("status") == "available":
            replay = "k" + rep.key[1:]
            replays.setdefault(clip, {}).setdefault(column, {})["kinematic"] = replay
            viewer_meta[replay] = int(viewer["kinematic"]["frames"])
            timing[replay] = {"n_frames": viewer_meta[replay], "fps": viewer.get("fps")}
            _register_replay(page, replay, rep, "kinematic")
        runs.setdefault(
            clip, {"n_frames": int(viewer.get("frames") or 0), "fps": viewer.get("fps")}
        )
        rendered = _frames_info(rep)
        if rendered is not None:
            kinematic = rendered["index"].get("kinematic")
            version = str(rep.record.get("evaluation_id"))[:16]
            if isinstance(kinematic, dict):
                frames_meta.setdefault(clip, {})[column] = {**kinematic, "v": version}
                page.frames[(clip, column)] = (rep, "frames/kinematic")
                if "kinematic" in rendered["overlay"]:
                    overlay.setdefault(clip, {})[column] = rendered["overlay"]["kinematic"]
            human = rendered["index"].get("human")
            if isinstance(human, dict) and (clip, "human") not in page.frames:
                frames_meta.setdefault(clip, {})["human"] = {**human, "v": version}
                page.frames[(clip, "human")] = (rep, "frames/human")
                if "human" in rendered["overlay"]:
                    overlay.setdefault(clip, {})["human"] = rendered["overlay"]["human"]
    for k, item in enumerate(items):
        column, mode = columns[item.key], item.mode
        controller = _controller(item)
        mode_names[mode] = f"{_display(controller)} · run {run_labels[item.key]}"
        modes.append(mode)
        names[f"{column}_physics_{mode}"] = f"{method_names[column]}, {mode_names[mode]}"
        colors[f"{column}_physics_{mode}"] = PHYS_COLORS[k % len(PHYS_COLORS)]
        viewer = item.results.get("viewer") or {}
        if web_viewer and (viewer.get("physics") or {}).get("status") == "available":
            replay = "p" + item.key[1:]
            replays.setdefault(item.clip, {}).setdefault(column, {})[mode] = replay
            viewer_meta[replay] = int(viewer["physics"]["frames"])
            timing[replay] = {"n_frames": viewer_meta[replay], "fps": viewer.get("fps")}
            _register_replay(page, replay, item, "physics")
        human = (item.results.get("human") or {}).get("label") or "human: provenance not recorded"
        human_runs.setdefault(item.clip, {})[column] = human
        human_labels[f"clip {item.clip} {method_names[column]}"] = human
        blocks = _physics(item)
        if controller in blocks:
            block = json.loads(json.dumps(blocks[controller]))
            block.get("interaction", {}).pop("series_cm", None)
            physics.setdefault(item.clip, {}).setdefault(column, {})[mode] = block
    for clip in by_clip:
        for column in all_columns:
            entry = choices.setdefault(clip, {}).setdefault(column, {})
            has_column = (clip, column) in representative
            kinematic_view = "kinematic" in replays.get(clip, {}).get(
                column, {}
            ) or column in frames_meta.get(clip, {})
            if not has_column:
                entry["kinematic"] = f"no {method_names[column]} evaluation for clip {clip}"
            elif not kinematic_view:
                entry["kinematic"] = "no view of this kinematic reference: " + _no_view_reason(
                    representative[(clip, column)], web_viewer, viewer_note
                )
            else:
                entry["kinematic"] = None
            for item in items:
                mode = item.mode
                if item.clip != clip or columns[item.key] != column:
                    entry[mode] = (
                        f"{mode_names[mode]} is not a {method_names[column]} run of clip {clip}"
                    )
                elif mode not in physics.get(clip, {}).get(column, {}):
                    entry[mode] = (item.results.get("physics") or {}).get(
                        "reason"
                    ) or "this run has no physics section"
                elif mode not in replays.get(clip, {}).get(column, {}):
                    entry[mode] = "no 3D replay of this run: " + _no_view_reason(
                        item, web_viewer, viewer_note
                    )
                else:
                    entry[mode] = None
    unshown: list[str] = []
    for table in data["tables"]:
        # Every evaluation's curves keep their own metadata, scaled-human series and frame rate
        # (`curves.merge`): evaluations of one clip may use different height ratios and rates.
        clip = table["clip_id"]
        parts = []
        for item in sorted(
            by_clip.get(clip, []), key=lambda i: str(i.record.get("finished_at")), reverse=True
        ):
            path = item.folder / "gap_curves.json"
            if not path.is_file():
                continue
            # checked when the result was collected (`item_problem`); a file replaced since then
            # is checked again and, if it no longer reads, named instead of breaking the page
            try:
                loaded = json.loads(read_bytes(path).decode("utf-8"))
            except (OSError, ValueError):
                loaded = None
            why = curves_problem(loaded)
            if why is not None:
                unshown.append(f"{run_labels[item.key]} ({why})")
                continue
            column = columns[item.key]
            keys = {}
            for key in loaded["candidates"]:
                if key == item.method:
                    keys[key] = column
                elif key.startswith(f"{item.method}_physics_"):
                    keys[key] = f"{column}_physics_{item.mode}"
            if not keys:
                # a document whose curves are of other runs: named, never shown as this run's
                unshown.append(f"{run_labels[item.key]} (gap_curves.json has no curve of this run)")
                continue
            parts.append((loaded, keys))
        curves = merge_curves(parts)
        if curves is not None:
            table["curves"] = curves
    defaults: list[str] = []
    first_clip = next(iter(by_clip), None)
    if first_clip is not None:
        if "human" in frames_meta.get(first_clip, {}):
            defaults.append("human")
        first_column = next(
            (c for c in all_columns if choices[first_clip][c]["kinematic"] is None), None
        )
        if first_column is not None:
            defaults.append(f"{first_column}:kinematic")
            first_mode = next(
                (m for m in modes if choices[first_clip][first_column].get(m) is None), None
            )
            if first_mode is not None:
                defaults.append(f"{first_column}:{first_mode}")
    label, banner = _human_banner(human_labels)
    if not web_viewer and viewer_note:
        banner += " 3D viewer: " + viewer_note + "."
    if unshown:
        banner += " Hand-gap curves not shown: " + "; ".join(unshown) + "."
    if left_out:
        banner += (
            " Left out of this set: "
            + "; ".join(f"{x['run']} ({x['reason']})" for x in left_out)
            + "."
        )
    demo = {
        "mode": "results",
        "set": name,
        "clips": {
            kind: {"clip": clips[0], "clips": clips} for kind, clips in clips_by_type.items()
        },
        "source": SOURCE,
        "hold_frames": demo_menu["hold_frames"],
        "success_cm": demo_menu["success_cm"],
        "lines": {kind["id"]: demo_menu["lines"].get(kind["id"], []) for kind in library["types"]},
        "not_in_demo": [],
        "frames": frames_meta,
        "overlay": overlay,
        "viewer": {
            "methods": all_columns,
            "modes": ["kinematic", *modes],
            "defaults": defaults or ["human"],
            "count": max(1, len(defaults)),
            "method_label": "Retargeting",
            "mode_label": "Physics run",
            "method_names": method_names,
            "mode_names": mode_names,
            "names": names,
            "colors": colors,
            "chartLeft": 150,
        },
        "choices": choices,
        "labels": names,
        "viewer3d": {
            "replays": replays,
            "runs": runs,
            "frames": viewer_meta,
            "timing": timing,
            "caption": label,
            "label": label,
            "human": human_runs,
        },
        "physics": physics,
        "banner": banner,
        "left_out": left_out,
        "fingerprint": stamp,
        "footer": f"InteractionBench results: evaluation set {name}, {len(items)} outcomes",
        "text": TEXT,
        "howto": HOWTO,
        "howtoTitle": "How to use this page",
        # Two or three 3D panes compile the same 43 MB WebAssembly module at once; on a laptop
        # without a GPU that can take longer than the demo's 15 s before a pane falls back.
        "v3_wait_ms": 90_000,
    }
    presets = {
        p.stem: json.loads(p.read_text(encoding="utf-8"))
        for p in sorted(PRESETS_DIR.glob("*.json"))
    }
    spec = json.loads((SCENARIOS_DIR / "builder_spec.json").read_text(encoding="utf-8"))
    page_data = {
        **data,
        "library": library,
        "viewer": viewer_options(),
        "sources": sources,
        "reports": records,
        # every evaluation's own full records by its identity (the Full results export)
        "evaluations": evaluation_entries(items, columns, run_labels, representative),
    }
    page.scripts = page_scripts(
        config, redact(page_data, roots), spec, presets, redact(demo, roots)
    )
    page.snapshot = {
        "fingerprint": stamp,
        "config": config,
        "data": redact(page_data, roots),
        "demo": redact(demo, roots),
    }
    page.fingerprint = stamp
    return page


def _register_replay(page: Page, replay: str, item: Item, kind: str) -> None:
    """The files of one 3D pane: its replay, the model's meshes (when exported) and the folder of
    the verified scene assets the replay names (a saved scene with assets)."""
    viewer = item.results.get("viewer") or {}
    file = (viewer.get(kind) or {}).get("file")
    if not (isinstance(file, str) and artifacts.safe_relative(file) and "/" not in file):
        file = f"{kind}.json"
    page.replays[replay] = (item, f"viewer/{file}")
    if (viewer.get("model") or {}).get("status") == "available":
        page.meshes[replay] = (item, "viewer/model.glb")
    scene = viewer.get("scene") or {}
    folder = scene.get("assets") if scene.get("status") == "available" else None
    if isinstance(folder, str) and artifacts.safe_relative(folder) and "/" not in folder:
        page.assets[replay] = (item, f"viewer/{folder}")


def _no_view_reason(item: Item, web_viewer: bool, note: str) -> str:
    frames = item.results.get("frames") or {}
    parts = []
    if frames.get("status") != "available":
        parts.append("no rendered frames (" + str(frames.get("reason") or "not rendered") + ")")
    if not web_viewer:
        parts.append(note or "no browser viewer build")
    return "; ".join(parts) or "not available"


def page_scripts(
    config: dict[str, Any],
    data: dict[str, Any],
    spec: Any,
    presets: dict[str, Any],
    demo: dict[str, Any],
) -> dict[str, str]:
    """config.js, data.js and demo.js of a built page (demo.js ends with the page code)."""
    from evalkit.resources import WEB_DIR

    demo_code = (WEB_DIR / "demo_page.js").read_text(encoding="utf-8")
    return {
        "config.js": '"use strict";\nwindow.EM_CONFIG = ' + _embed(config) + ";\n",
        "data.js": '"use strict";\nwindow.EM_DATA = {};\nwindow.EM_DATA.data = '
        + _embed(data)
        + ";\nwindow.EM_DATA.spec = "
        + _embed(spec)
        + ";\nwindow.EM_DATA.presets = "
        + _embed(presets)
        + ";\n",
        "demo.js": '"use strict";\n'
        + FETCH_SHIM
        + "window.EM_DEMO = "
        + _embed(demo)
        + ";\n"
        + demo_code,
    }


def page_index() -> str:
    """The page's index.html, loading demo.js after data.js (as the demo build does)."""
    from evalkit.resources import PROTOTYPE_DIR

    html = (PROTOTYPE_DIR / "index.html").read_text(encoding="utf-8")
    return (
        html.replace(
            '<script defer src="data.js"></script>',
            '<script defer src="data.js"></script>\n<script defer src="demo.js"></script>',
        )
        .replace("</body>", '<script defer src="discovery.js"></script>\n</body>')
        .replace("<title>Metrics prototype</title>", "<title>InteractionBench results</title>")
    )


def page_asset(name: str) -> bytes | None:
    """css/page.css and js/*.js of the page, including the three scripts kept in evalkit/web."""
    from evalkit.resources import PROTOTYPE_DIR, WEB_DIR

    shared = {
        "js/00_schemas.js": WEB_DIR / "schema_core.js",
        "js/05_builder.js": WEB_DIR / "builder_core.js",
        "js/10_rules.js": WEB_DIR / "rules_core.js",
    }
    if name in shared:
        return shared[name].read_bytes()
    allowed = {"css/page.css", "css/help.css"} | {
        f"js/{p.name}" for p in (PROTOTYPE_DIR / "js").glob("*.js")
    }
    if name not in allowed:
        return None
    return (PROTOTYPE_DIR / name).read_bytes()
