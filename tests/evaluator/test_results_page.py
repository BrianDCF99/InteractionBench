"""The Results tab: its export files (CSV and ZIP built by js/46_export_core.js, run under node and
read back with Python) and the page."""

import csv
import io
import json
import subprocess
import zipfile

from evaluator_paths import PKG as ROOT_PKG
from test_apply import _page_run
from test_metrics_page import needs_node
from test_viewer_page import TO_LINES

WEB = ROOT_PKG / "web" / "metrics_prototype"
CORE = r"""
const C = require(process.argv[1]), job = JSON.parse(require('fs').readFileSync(0, 'utf8'));
const z = C.zipStore([{ name: 'a.csv', data: 'x,y\n1,2\n' }, { name: 'sub/é.png', data: Uint8Array.from([137, 80, 78, 71, 0, 255, 1]) }]);
console.log(JSON.stringify({ table: C.tableCsv(job.runs, job.rows), long: C.longCsv(job.runs, job.rows), flagged: C.flaggedCsv(job.runs, job.flags), zip: Buffer.from(z).toString('base64'), crc: C.crc32(Buffer.from('123456789')) }));
"""  # noqa: E501 (embedded fixture source kept verbatim)
RUNS = [
    {
        "viewer": 2,
        "source": "InterHuman",
        "type": "handshake",
        "clip": "377",
        "method": "gmr",
        "mode": "kinematic",
        "policy": "",
    },
    {
        "viewer": 3,
        "source": "InterHuman",
        "type": "handshake",
        "clip": "377",
        "method": "omni",
        "mode": "kinematic",
        "policy": "Policy 1",
    },
]
ROWS = [
    {
        "group": "Matches the human",
        "metric": "Hand gap",
        "unit": "cm",
        "line": "at most 30 cm",
        "cells": [{"value": 29.4, "status": "met"}, {"value": 15.4, "status": "met"}],
    },
    {
        "group": "Contact cost",
        "metric": "Robot overlap, max",
        "unit": "cm",
        "line": "no line",
        "cells": [{"value": 10.2, "status": "no line"}, {"value": None, "status": "no data"}],
    },
]


@needs_node
def test_export_core_writes_csv_with_run_lines_and_a_zip_python_can_open():
    out = subprocess.run(
        ["node", "-e", CORE, str(WEB / "js" / "46_export_core.js")],
        input=json.dumps(
            {
                "runs": RUNS,
                "rows": ROWS,
                "flags": [
                    {
                        "run": RUNS[0],
                        "metric": "Hand gap",
                        "frame": 68,
                        "time_s": "2.269",
                        "value": 32.1,
                    }
                ],
            }
        ),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert out.returncode == 0, out.stderr
    r = json.loads(out.stdout)
    assert r["crc"] == 0xCBF43926  # the standard CRC-32 check value
    for text in (r["table"], r["long"], r["flagged"]):
        assert (
            text.startswith(
                "# Viewer 2: source=InterHuman; type=handshake; clip=377; "
                "method=gmr; mode=kinematic; policy=none\n# Viewer 3:"
            )
            and "policy=Policy 1" in text
        )
    t = list(csv.reader(line for line in r["table"].splitlines() if not line.startswith("#")))
    assert t[0] == [
        "group",
        "metric",
        "unit",
        "your line",
        "thresholds used",
        "threshold basis",
        "threshold origin",
        "tool default threshold (basis)",
        "Viewer 2 value",
        "Viewer 2 status",
        "Viewer 2 yours (closest, window frames, margin)",
        "Viewer 2 tool default verdict",
        "Viewer 3 value",
        "Viewer 3 status",
        "Viewer 3 yours (closest, window frames, margin)",
        "Viewer 3 tool default verdict",
    ]
    assert (
        t[1][8:10] == ["29.4", "met"]
        and t[1][12:14] == ["15.4", "met"]
        and t[2][12:14] == ["", "no data"]
    )
    long = list(csv.DictReader(line for line in r["long"].splitlines() if not line.startswith("#")))
    assert (
        len(long) == 4
        and long[1]["viewer"] == "Viewer 3"
        and long[1]["policy"] == "Policy 1"
        and long[1]["value"] == "15.4"
        and long[2]["status"] == "no line"
    )
    assert (
        r["flagged"].splitlines()[-1] == "Viewer 2,Hand gap,68,2.269,32.1,,"
    )  # the two new threshold columns are empty when the flag carries none
    import base64

    z = zipfile.ZipFile(io.BytesIO(base64.b64decode(r["zip"])))
    assert (
        z.testzip() is None
        and z.namelist() == ["a.csv", "sub/é.png"]
        and z.read("a.csv") == b"x,y\n1,2\n"
        and z.read("sub/é.png") == bytes([137, 80, 78, 71, 0, 255, 1])
    )


@needs_node
def test_results_shows_viewer_cards_ticked_charts_and_a_dashed_line_for_your_line(
    tmp_path, page_report
):
    acts = [
        *TO_LINES,
        {"change": "Metric", "target": {"value": "awd"}},
        {"input": "Value", "value": "0.2"},
        {"button": "Add line"},
        {"hash": "#results"},
    ]
    s = _page_run(tmp_path, page_report, {"actions": acts})["snaps"][-1]["rootText"]
    for w in (
        "What each viewer is showing",
        "Human Mocap Reference",
        "Not scored: the reference has no bars.",
        "GMR · kinematic",
        "OmniRetarget · kinematic",
        "Policy: No policy (kinematic replay)",
        "InterHuman · Handshake · clip 377",
        "ticked",
        "Average workspace distance",
        "your line 0.2",
        "Physical (physics runs only)",
        "Placeholder: no physics results exist yet",
    ):
        assert w in s, w
    assert (
        "Viewer 2" in s
        and "Viewer 3" in s
        and "Viewer 1"
        not in s.split("What each viewer is showing")[1]
        .split("Metrics")[0]
        .replace("Human Mocap Reference", "")
    )


@needs_node
def test_results_checklist_follows_the_ticks(tmp_path, page_report):
    acts = [
        {"hash": "#results"},
        {"change": "Jerk", "target": {"checked": True}},
        {"change": "Hand gap", "target": {"checked": False}},
    ]
    s = [x["rootText"] for x in _page_run(tmp_path, page_report, {"actions": acts})["snaps"]]
    import re

    n0, n1, n2 = (int(re.search(r"Metrics(\d+) of \d+ ticked", t).group(1)) for t in s)
    assert (n1, n2) == (n0 + 1, n0)


@needs_node
def test_export_panel_downloads_one_file_with_the_runs_recorded_or_several_as_one_zip(
    tmp_path, page_report
):
    acts = [
        {"hash": "#results"},
        {"button": "Export"},
        {"button": "One row per metric per run"},
        {"button": "Download"},
        {"change": "Scenario and rules files", "target": {"checked": True}},
        {"change": "Viewer 3", "target": {"checked": False}},
        {"button": "Download"},
    ]
    res = _page_run(tmp_path, page_report, {"actions": acts})
    s = [x["rootText"] for x in res["snaps"]]
    for w in (
        "What to include",
        "Metrics summary (CSV)",
        "Flagged frames (CSV)",
        "Charts (PNG)",
        "Full results (report.json)",
        "Scenario and rules files",
        "Which runs",
        "Human mocap values, where available",
        "CSV layout",
        "Download",
        "Cancel",
    ):
        assert w in s[1], w
    assert (
        res["downloads"][0] == "interactionbench_handshake_377_metrics_summary.csv"
        and "Downloaded interactionbench_handshake_377_metrics_summary.csv." in s[3]
    )
    first = res["blobs"][0]
    assert (
        first.startswith(
            "# Viewer 2: source=InterHuman; type=handshake; clip=377; "
            "method=gmr; mode=kinematic; policy=none\n# Viewer 3:"
        )
        and "viewer,source,type,clip,method,mode,policy,value,status" in first
    )
    assert (
        res["downloads"][1] == "interactionbench_handshake_377_export.zip"
        and "Downloaded 3 files as one zip." in s[6]
    )
