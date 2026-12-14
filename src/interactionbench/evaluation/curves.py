"""The per-frame hand-gap curves of several evaluations of one clip, shown on one page.

Each evaluation's `gap_curves.json` (`evalkit.tools.export_gap_curves`, run with that evaluation's
own report, converted clip, robot profile and scenario) holds the curves of its runs and one
scaled-human series: the human gap times that evaluation's height ratio. Evaluations of one clip
may use different ratios, robot profiles and frame rates (each evaluation, and each unit Apply
computes again, keeps its own), so when their curves are combined every candidate keeps the
scaled-human series of the evaluation it comes from (`candidate["human_scaled"]`: its ratio, the
ratio's source and the values, exactly as exported) and that evaluation's frame rate
(`candidate["fps"]`: frame i of the candidate is at time i / fps), and the page compares each run
with its own series and places it on the shared timeline by time. The document's top-level
`human_scaled`, `human_raw` and `fps` stay (the newest part's), the layout of a single export,
which the evaluator's own pages read; a candidate without its own series or rate falls back to
them. No stored array is changed, resampled or extended.

`problem` checks a stored document before a page uses it: its version (`evalkit.schemas`; an
unstamped document is a legacy one), every field the results page, the merge and the static site
read must have the type they read, and every number must be finite (the page embeds the document
as strict JSON). A combined document is written in the current version and stamped with it.
"""

import json
import math
from typing import Any


def merge(parts: list[tuple[dict[str, Any], dict[str, str]]]) -> dict[str, Any] | None:
    """One curves document from `parts`, newest first: each is (a curves document, {the key of a
    candidate in it: its key on the page}). The first part gives the shared fields (clip, fps,
    pair, threshold, rule, the raw human series); a page key already taken by a newer part is
    kept. Each candidate keeps its own metadata and gains its document's `human_scaled` and
    `fps`, and its self-check is kept under its page key. A part of another schema or a newer
    version is refused (`evalkit.schemas.SchemaError`); the combined document is stamped with the
    current version. None when there is no part."""
    from evalkit.schemas import check, stamp

    merged: dict[str, Any] | None = None
    for document, keys in parts:
        check(document, "gap_curves", "gap_curves.json")
        if merged is None:
            shared = {k: v for k, v in document.items() if k not in ("schema", "schema_version")}
            merged = {**stamp("gap_curves"), **shared, "candidates": {}, "self_check": {}}
        own = document.get("human_scaled")
        rate = document.get("fps")
        checks = document.get("self_check")
        if not isinstance(checks, dict):
            checks = {}
        for key, page_key in keys.items():
            candidate = (document.get("candidates") or {}).get(key)
            if not isinstance(candidate, dict) or page_key in merged["candidates"]:
                continue
            entry = dict(candidate)
            for field in ("threshold_cm", "threshold_source", "rule", "metric"):
                if field in document and field not in entry:
                    entry[field] = document[field]
            if isinstance(own, dict) and "human_scaled" not in entry:
                entry["human_scaled"] = own
            if _rate(rate) and "fps" not in entry:
                entry["fps"] = rate
            merged["candidates"][page_key] = entry
            if key in checks:
                merged["self_check"][page_key] = checks[key]
    return merged


def physics_candidate(kinematic: dict[str, Any], block: dict[str, Any]) -> dict[str, Any]:
    """The curve of one physics run: the run's own kinematic curve metadata (its windows, frame
    count, height ratio) with the per-frame physics series of its physics block. A series that
    ends early keeps only its observed frames; frames after its last observed state are absent,
    never filled."""
    series = block["interaction"]["series_cm"]
    coverage = (block.get("source") or {}).get("coverage") or {}
    return {
        **kinematic,
        "values": [round(float(v), 4) for v in series["physics"]],
        "pair_idx": None,
        "fall_s": block["fall"]["first_fall_time_s"],
        "fall_frame": block["fall"]["first_fall_frame"],
        "frames_observed": coverage.get("frames_observed", len(series["physics"])),
        "coverage_note": coverage.get("note"),
    }


# ---- checking a stored document ------------------------------------------------------------------

# The wrist pairs a pair index names (`export_gap_curves.PAIRS4`): agent 1 side x agent 2 side.
PAIRS = 4


def _number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def _rate(value: Any) -> bool:
    return _number(value) and value > 0


def _count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _numbers(value: Any) -> bool:
    return isinstance(value, list) and all(_number(v) for v in value)


def _pairs(value: Any, empty: bool) -> bool:
    """A per-frame pair index: a list of indices (None for a frame without one), or None when
    `empty` allows a series without any (a physics run)."""
    if value is None:
        return empty
    return isinstance(value, list) and all(v is None or (_count(v) and v < PAIRS) for v in value)


def _scaled(value: Any) -> str | None:
    if not isinstance(value, dict):
        return "is not an object"
    if not _numbers(value.get("values")):
        return "has values that are not a list of numbers"
    if not _number(value.get("ratio")):
        return "has no numeric ratio"
    if "source" in value and not isinstance(value["source"], str):
        return "has a source that is not text"
    return None


def _optional(candidate: dict[str, Any], key: str, check: Any) -> bool:
    return key not in candidate or check(candidate[key])


def _candidate(key: str, candidate: Any) -> str | None:
    name = f"gap curve {key}"
    if not isinstance(candidate, dict) or not isinstance(candidate.get("values"), list):
        return "a gap curve has no values"
    if not _numbers(candidate["values"]):
        return f"{name} has a value that is not a number"
    windows = candidate.get("windows")
    if not isinstance(windows, list) or not all(
        isinstance(w, list) and len(w) == 2 and _count(w[0]) and _count(w[1]) and w[0] <= w[1]
        for w in windows
    ):
        return f"{name} has windows that are not [start, end) frame pairs"
    if "pair_idx" in candidate and not _pairs(candidate["pair_idx"], empty=True):
        return f"{name} has a pair index that is not a list of wrist pairs"
    if "human_scaled" in candidate:
        why = _scaled(candidate["human_scaled"])
        if why is not None:
            return f"{name}'s own scaled human series {why}"
    checks = {
        "fps": _rate,
        "n_frames": _count,
        "ratio": _number,
        "threshold_cm": _number,
        "threshold_source": lambda v: isinstance(v, str),
        "rule": lambda v: isinstance(v, dict),
        "metric": lambda v: isinstance(v, str),
        "ratio_source": lambda v: isinstance(v, str),
        "fall_s": lambda v: v is None or (_number(v) and v >= 0),
        "fall_frame": lambda v: v is None or _count(v),
        "frames_observed": lambda v: v is None or _count(v),
        "coverage_note": lambda v: v is None or isinstance(v, str),
    }
    for field, check in checks.items():
        if not _optional(candidate, field, check):
            return f"{name} has a malformed {field}"
    return None


def _self_check(value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, dict):
        return "gap_curves.json self_check is not an object of checks by candidate"
    for key, check in value.items():
        if not isinstance(check, dict):
            return f"gap_curves.json self_check of {key} is not an object"
        for field in ("mean_over_window_cm", "stored_in_report_cm"):
            if check.get(field) is not None and not _number(check[field]):
                return f"gap_curves.json self_check of {key} has a malformed {field}"
        if "note" in check and not isinstance(check["note"], str):
            return f"gap_curves.json self_check of {key} has a note that is not text"
    return None


def problem(curves: Any) -> str | None:
    """Why a stored gap-curves document cannot be shown, or None. Legitimate variants pass: a
    single export (no per-candidate series or rate), hug curves (four wrist pairs, a self-check
    without a window), physics candidates (no pair index, a fall time or none)."""
    from evalkit.schemas import SchemaError, check

    if isinstance(curves, dict):
        try:
            check(curves, "gap_curves", "gap_curves.json")
        except SchemaError as error:
            return str(error)
    # an export always holds a curve per run it was made from (the page draws the first one)
    if (
        not isinstance(curves, dict)
        or not isinstance(curves.get("candidates"), dict)
        or not curves["candidates"]
    ):
        return "gap_curves.json has no candidates"
    for key, candidate in curves["candidates"].items():
        why = _candidate(str(key), candidate)
        if why is not None:
            return why
    if not _rate(curves.get("fps")):
        return "gap_curves.json has no frame rate"
    if not _numbers(curves.get("human_raw")):
        return "gap_curves.json human_raw is not a list of numbers"
    why = _scaled(curves.get("human_scaled"))
    if why is not None:
        return f"gap_curves.json human_scaled {why}"
    if "human_pair_idx" in curves and not _pairs(curves["human_pair_idx"], empty=False):
        return "gap_curves.json human_pair_idx is not a list of wrist pairs"
    if not _number(curves.get("threshold_cm")):
        return "gap_curves.json has no numeric threshold_cm"
    for field, kind in (("threshold_source", str), ("metric", str), ("rule", dict)):
        if field in curves and not isinstance(curves[field], kind):
            return f"gap_curves.json {field} is malformed"
    why = _self_check(curves.get("self_check"))
    if why is not None:
        return why
    try:
        json.dumps(curves, allow_nan=False)
    except ValueError:
        return "gap_curves.json holds a number that is not finite"
    return None
