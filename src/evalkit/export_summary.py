"""`evalkit export-summary`: one filtered CSV (one row per clip x method x metric) from existing
report.json files.

Columns: clip, method, scenario, metric, value, unit, better, degenerate. Values are the headline
values `export-long` would
write (primary profile, `full` metric set by default), copied unchanged; only the listed methods
are kept. A selected metric
that cannot run gets no row and ONE `not run:` line is printed for it. No metric code is involved.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import yaml

from .export_long import long_rows, not_run_lines
from .registry import resolve
from .scenarios.scenario import DEFAULT_CLIPS_CONFIG
from .schemas import check_records

SUMMARY_COLUMNS = ["clip", "method", "scenario", "metric", "value", "unit", "better", "degenerate"]


def summary_rows(reports_dir, clips, methods, clips_config, metrics="full", echo=print) -> list:
    scenarios = yaml.safe_load(Path(clips_config or DEFAULT_CLIPS_CONFIG).read_text())["clips"]
    keys = resolve(metrics)
    out = []
    for clip in clips:
        path = Path(reports_dir) / clip / "report.json"
        records = check_records(json.loads(path.read_text()), str(path))
        records = [r for r in records if r["variant"] in methods]
        rows, not_run = long_rows(records, keys)
        for r in rows:
            v = r["value"]
            out.append(
                {
                    "clip": clip,
                    "method": r["variant"],
                    "scenario": scenarios[clip]["scenario"],
                    "metric": r["metric"],
                    "value": ""
                    if v is None or (isinstance(v, float) and math.isnan(v))
                    else repr(float(v)),
                    "unit": r["unit"],
                    "better": r["better"],
                    "degenerate": r["degenerate"],
                }
            )
        for line in not_run_lines(not_run):
            echo(line)
    return out


def export_summary(
    reports_dir, out, clips, methods, clips_config=None, metrics="full", echo=print
) -> Path:
    rows = summary_rows(reports_dir, clips, set(methods), clips_config, metrics, echo)
    out = Path(out)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=SUMMARY_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    return out
