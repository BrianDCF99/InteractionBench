"""`evalkit export-long`: headline values of the selected metrics from a report.json, in the long
format plot_metrics.py reads.

Columns: clip, variant, stage, metric, value, unit, better, degenerate, source, threshold,
threshold_basis, threshold_origin (the thresholds the
metric depends on, each one's basis and whether its value is the shipped default or a user value).
Values are read from report.json and written
unchanged (the only conversion is metres -> cm for the gap metrics, which report.json stores in
metres). Primary keypoint
profile only. A selected metric that cannot run gets no row, and ONE reason line is printed for it
(never silent).
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

from .registry import DEFAULT_SELECTION, effective_key, load_registry, resolve
from .schemas import check_records
from .selection import applies, headline, metric_status
from .thresholds import describe_for_metric

PRIMARY_PROFILE = "anatomical"
LONG_COLUMNS = [
    "clip",
    "variant",
    "stage",
    "metric",
    "value",
    "unit",
    "better",
    "degenerate",
    "source",
    "threshold",
    "threshold_basis",
    "threshold_origin",
]


def long_rows(records: list, keys, profile: str = PRIMARY_PROFILE):
    """(rows, not_run) where not_run = {(metric key, reason): [clip/variant, ...]}."""
    reg = load_registry()
    rows, not_run = [], {}
    for rec in records:
        if rec.get("keypoint_profile") != profile:
            continue
        res = rec["result"]
        stage = (
            "pd_pinned_root"
            if "pd_pinned_root" in rec["variant"] or res["meta"].get("root_pinned")
            else "kinematic"
        )
        for k0 in keys:
            if not applies(k0, res, reg):
                continue  # not defined for this scenario: skipped silently
            k = effective_key(k0, res["meta"]["scenario"], reg)
            why = metric_status(k, res, reg)
            if why:
                not_run.setdefault((k, why), []).append(f"{rec['clip_id']}/{rec['variant']}")
                continue
            for metric, value, unit, better, degen in headline(k, res):
                if any(
                    r["clip"] == rec["clip_id"]
                    and r["variant"] == rec["variant"]
                    and r["metric"] == metric
                    for r in rows
                ):
                    continue  # an alias and its explicit key selected together
                th, basis, origin = describe_for_metric(k, res["meta"].get("thresholds"))
                rows.append(
                    {
                        "key": k,
                        "clip": rec["clip_id"],
                        "variant": rec["variant"],
                        "stage": stage,
                        "metric": metric,
                        "value": value,
                        "unit": unit,
                        "better": better,
                        "degenerate": degen,
                        "source": res["meta"]["source"],
                        "threshold": th,
                        "threshold_basis": basis,
                        "threshold_origin": origin,
                    }
                )
    return rows, not_run


def not_run_lines(not_run: dict) -> list:
    return [f"not run: {k}: {why} ({', '.join(who)})" for (k, why), who in not_run.items()]


def export_long(report_json, out, metrics=None, echo=print) -> Path:
    keys = resolve(metrics or DEFAULT_SELECTION)
    records = check_records(json.loads(Path(report_json).read_text()), str(report_json))
    rows, not_run = long_rows(records, keys)
    out = Path(out)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=LONG_COLUMNS, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            v = row["value"]
            row["value"] = (
                "" if v is None or (isinstance(v, float) and math.isnan(v)) else repr(float(v))
            )
            w.writerow(row)
    for line in not_run_lines(not_run):
        echo(line)
    return out
