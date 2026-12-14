"""Imported window-share passing targets survive actual Chrome report downloads, and equal what
`evalkit summary --targets-report` computes in Python from the same evaluation's own files."""

import json
from pathlib import Path

import pytest
from test_browser_results import Page
from test_physics_success_browser import client as _client
from test_results_server import SET, _demo
from test_results_server import tree as _tree

from evalkit.cli import main as evalkit

client = _client
tree = _tree


def _evaluation_files(roots, evaluation_id):
    """(report.json, gap_curves.json) of the evaluation the export names, found on disk."""
    folders = [
        path.parent
        for root in roots
        for path in Path(root).rglob("evaluation.json")
        if json.loads(path.read_text()).get("evaluation_id") == evaluation_id
    ]
    (folder,) = folders
    (report,) = folder.rglob("report.json")
    (curves,) = folder.rglob("gap_curves.json")
    return report, curves


def _import_rules(page, path):
    root = page.browser.call("DOM.getDocument")["root"]["nodeId"]
    node = page.browser.call(
        "DOM.querySelector",
        nodeId=root,
        selector='input[aria-label="Import a scenario or rules file"]',
    )["nodeId"]
    assert node
    page.browser.call("DOM.setFileInputFiles", nodeId=node, files=[str(path)])


@pytest.mark.godot
def test_downloaded_passing_targets_equal_the_command_line_on_each_evaluations_own_files(
    client, tree, tmp_path
):
    """Kinematic and every physics viewer: each record of the actual Full results download
    carries exactly the passing targets that Python computes from that record's own evaluation
    folder (its report.json and gap_curves.json), with a share, a hard limit on the share and a
    whole-clip target with a per-frame hard limit."""
    page = Page(f"{client.base}/sets/{SET}/#rules", tmp_path / "downloads")
    try:
        info = page.js(
            "(() => { const r=rl(),ty=typeById(r.type),t=rlTable(ty,r); "
            "return {type:ty.id,curves:t.curves,columns:t.columns}; })()"
        )
        curve = info["curves"]["candidates"][info["columns"][0]]
        values = sorted(curve["values"][i] for a, b in curve["windows"] for i in range(a, b))
        assert len(values) > 2 and values[0] < values[-1]
        middle = values[len(values) // 2]

        def value(x):
            return {"value": x, "unit": "cm", "source": "guess"}

        share = {"value": 50, "unit": "percent", "source": "guess"}
        metric = info["curves"]["metric"]
        document = {
            "rules_version": 1,
            "interaction_type": info["type"],
            "rules": [
                {"id": "half", "metric": metric, "must_be": "at_most", "value": value(middle),
                 "share_of_window": share},
                {"id": "capped", "metric": metric, "must_be": "at_most", "value": value(middle),
                 "share_of_window": share, "hard_limit": value((middle + values[-1]) / 2)},
                {"id": "whole", "metric": metric, "must_be": "at_least", "value": value(middle),
                 "hard_limit": value(values[0])},
            ],
        }  # fmt: skip
        rules = tmp_path / "reader-rules.json"
        rules.write_text(json.dumps(document))
        _import_rules(page, rules)
        page.wait("rl().note === 'Imported 3 line(s).'")
        clip = client.json("/api/sets")[0]["clips"][0]
        modes = ["kinematic", *_demo(client)["physics"][clip]["ib_fixture"]]
        assert len(modes) > 2
        compared, by_mode = set(), {}
        for mode in modes:
            page.viewers([("ib_fixture", mode)])
            records, _ = page.full()
            assert records
            for n, record in enumerate(records):
                source = record["exported_from"]
                report, curves = _evaluation_files(tree["roots"], source["evaluation_id"])
                out = tmp_path / f"targets {mode} {n}.json"
                argv = ["summary", str(report), "--rules", str(rules), "--curves", str(curves)]
                assert evalkit([*argv, "--targets-report", str(out), "--json"]) == 0
                (expected,) = [
                    r
                    for r in json.loads(out.read_text())
                    if r["keypoint_profile"] == record["keypoint_profile"]
                ]
                browser, python = record["passing_targets"], expected["passing_targets"]
                assert browser["column"] == record["variant"]
                assert python["column"] == expected["variant"]
                assert browser["targets"] == python["targets"], (mode, source)
                assert browser["counts"] == python["counts"]
                # independently, from the evaluation's own stored curve of this run
                own = json.loads(curves.read_text())["candidates"][expected["variant"]]
                frames = [own["values"][i] for a, b in own["windows"] for i in range(a, b)]
                half, capped, whole = browser["targets"]
                percent = 100 * sum(v <= middle for v in frames) / len(frames)
                assert (half["value"], half["value_unit"]) == (percent, "percent")
                assert half["state"] == (
                    "meets target" if percent >= 50 else "does not meet target"
                )
                limit = (middle + values[-1]) / 2
                assert capped["state"] == ("fails" if max(frames) > limit else half["state"])
                assert capped["value_unit"] == ("cm" if capped["state"] == "fails" else "percent")
                assert whole["worst_value"] == min(frames) and "value_unit" not in whole
                assert all(t["state"] != "not evaluated" for t in browser["targets"])
                compared.add((source["evaluation_id"], record["keypoint_profile"]))
                by_mode.setdefault(mode, set()).add(source["evaluation_id"])
        # each physics run exports its own evaluation; the kinematic column exports the column's
        # newest evaluation, which is one of them
        physics = [by_mode[mode] for mode in modes[1:]]
        assert all(len(ids) == 1 for ids in by_mode.values())
        assert len(set().union(*physics)) == len(physics)
        assert by_mode["kinematic"] <= set().union(*physics)
        assert {evaluation for evaluation, _ in compared} == set().union(*physics)
        # the Metrics summary CSV of the kinematic viewer: the hand gap's line is the first rule
        # with its share, its status is that rule's verdict, and the frames meeting it are the
        # share's frame count
        page.viewers([("ib_fixture", "kinematic")])
        (record,) = [r for r in page.full()[0] if r["keypoint_profile"] == "anatomical"]
        half = record["passing_targets"]["targets"][0]
        row = _summary_row(page)
        line = f"at most {_fmt(page, middle)} cm, for at least 50% of the window"
        assert row["your line"] == line
        assert row["Viewer 1 status"] == {"meets target": "Meets target"}.get(
            half["state"], "Does not meet target"
        )
        _, curves = _evaluation_files(tree["roots"], record["exported_from"]["evaluation_id"])
        own = json.loads(curves.read_text())["candidates"][record["variant"]]
        frames = [own["values"][i] for a, b in own["windows"] for i in range(a, b)]
        hits = sum(v <= middle for v in frames)
        assert (
            f"{hits} of {len(frames)} window frames meet it"
            in row["Viewer 1 yours (closest, window frames, margin)"]
        )
        assert not [line for line in page.browser.console() if line.startswith("exception")]
    finally:
        page.close()


def _fmt(page, x):
    return page.js(f"fmt({json.dumps(x)})")


def _summary_row(page):
    """The hand-gap row of an actual Metrics summary (CSV) download (table layout)."""
    import csv
    import io

    name, data, _ = page.export({"Metrics summary (CSV)": True})
    assert name.endswith("_metrics_summary.csv")
    lines = [line for line in data.decode().splitlines() if not line.startswith("#")]
    rows = [r for r in csv.DictReader(io.StringIO("\n".join(lines))) if r["your line"] != "no line"]
    (row,) = rows
    return row


@pytest.mark.godot
def test_imported_share_targets_export_percent_and_hard_failure_metric_units(client, tmp_path):
    page = Page(f"{client.base}/sets/{SET}/#rules", tmp_path / "downloads")
    try:
        info = page.js(
            "(() => { const r=rl(),ty=typeById(r.type),t=rlTable(ty,r); "
            "return {type:ty.id,curves:t.curves,columns:t.columns}; })()"
        )
        curves = info["curves"]
        candidate = curves["candidates"][info["columns"][0]]
        values = [candidate["values"][i] for a, b in candidate["windows"] for i in range(a, b)]
        assert len(values) > 1 and min(values) < max(values)
        target = min(values)
        rule = {
            "id": "window",
            "metric": curves["metric"],
            "must_be": "at_most",
            "value": {"value": target, "unit": "cm", "source": "guess"},
            "share_of_window": {"value": 50, "unit": "percent", "source": "guess"},
        }
        failure = {
            **rule,
            "id": "ceiling",
            "hard_limit": {"value": (target + max(values)) / 2, "unit": "cm", "source": "guess"},
        }
        document = {"rules_version": 1, "interaction_type": info["type"], "rules": [rule, failure]}
        path = tmp_path / "reader-rules.json"
        path.write_text(json.dumps(document))
        root = page.browser.call("DOM.getDocument")["root"]["nodeId"]
        node = page.browser.call(
            "DOM.querySelector",
            nodeId=root,
            selector='input[aria-label="Import a scenario or rules file"]',
        )["nodeId"]
        assert node
        page.browser.call("DOM.setFileInputFiles", nodeId=node, files=[str(path)])
        page.wait("rl().note === 'Imported 2 line(s).'")
        page.viewers([("ib_fixture", "kinematic")])
        records, _ = page.full()
        assert records
        for record in records:
            curve = curves["candidates"][record["variant"]]
            series = [(i, curve["values"][i]) for a, b in curve["windows"] for i in range(a, b)]
            percent = 100 * sum(value <= target for _, value in series) / len(series)
            targets = record["passing_targets"]["targets"]
            share, failed = targets
            assert share["value"] == percent and share["value_unit"] == "percent"
            assert share["share_of_window"] == rule["share_of_window"]
            assert share["state"] == ("meets target" if percent >= 50 else "does not meet target")
            worst_frame, worst = max(series, key=lambda pair: pair[1])
            assert failed["state"] == "fails" and failed["value_unit"] == "cm"
            assert failed["value"] == worst and failed["worst_frame"] == worst_frame
        assert not [line for line in page.browser.console() if line.startswith("exception")]
    finally:
        page.close()


@pytest.mark.godot
def test_a_page_without_stored_curves_exports_share_targets_as_not_evaluated(tree, tmp_path):
    """The evaluator's standalone page built from an evaluation's report.json alone, without its
    gap_curves.json (as a page built without --curves): the actual download keeps the share target
    not evaluated, with no value or worst frame, while a whole-clip target is still judged on its
    whole-clip number; the command line without --curves writes the same passing targets."""
    from evalkit.tools.build_metrics_page import build_page

    first = sorted(p for root in tree["roots"] for p in Path(root).rglob("evaluation.json"))[0]
    (report,) = first.parent.rglob("report.json")
    index = build_page([str(report)], tmp_path / "page")
    page = Page(Path(index).as_uri() + "#rules", tmp_path / "downloads")
    try:
        info = page.js(
            "(() => { const r=rl(),ty=typeById(r.type),t=rlTable(ty,r),"
            "row=RulesCore.metricRows(t)['hand_gap_wrist_rr_handshake']; "
            "return {type:ty.id,curves:t.curves||null,columns:t.columns,"
            "cells:row.cells.map(c=>[c.status,c.value])}; })()"
        )
        assert info["curves"] is None and info["columns"]
        assert all(status == "ok" for status, _ in info["cells"])
        whole_values = [v for _, v in info["cells"]]

        def value(x):
            return {"value": x, "unit": "cm", "source": "guess"}

        gap, limit = "hand_gap_wrist_rr_handshake", min(whole_values) / 2
        document = {
            "rules_version": 1,
            "interaction_type": info["type"],
            "rules": [
                {"id": "half", "metric": gap, "must_be": "at_most", "value": value(limit),
                 "share_of_window": {"value": 50, "unit": "percent", "source": "guess"},
                 "hard_limit": value(limit)},
                {"id": "whole", "metric": gap, "must_be": "at_most", "value": value(limit),
                 "hard_limit": value(limit)},
            ],
        }  # fmt: skip
        rules = tmp_path / "rules.json"
        rules.write_text(json.dumps(document))
        _import_rules(page, rules)
        page.wait("rl().note === 'Imported 2 line(s).'")
        text = page.js("document.body.innerText")
        for column in info["columns"]:
            assert f"share of window needs a complete valid per-frame curve for {column}" in text
        records, _ = page.full()
        out = tmp_path / "targets.json"
        assert evalkit(["summary", str(report), "--rules", str(rules),
                        "--targets-report", str(out), "--json"]) == 0  # fmt: skip
        python = {r["keypoint_profile"]: r["passing_targets"] for r in json.loads(out.read_text())}
        assert records and len(records) == len(python)
        for record in records:
            targets = record["passing_targets"]
            assert targets == python[record["keypoint_profile"]]
            share, whole = targets["targets"]
            assert share["state"] == "not evaluated" and share["value"] is None
            assert share["worst_frame"] is None and share["value_unit"] == "percent"
            # the whole-clip number is past the hard limit; no per-frame value is invented
            column = info["columns"].index(record["variant"])
            assert (whole["state"], whole["value"]) == ("fails", whole_values[column])
            assert whole["worst_frame"] is None and whole["worst_value"] is None
        # the Viewer summary and the Metrics summary CSV name the line and say it is not
        # evaluated (never "no line"), with no closeness figures of their own
        page.go("#viewer")
        viewer = page.js("document.body.innerText")
        assert "not evaluated" in viewer and "(1 not evaluated)" in viewer
        row = _summary_row(page)
        shown = _fmt(page, limit)
        assert row["your line"] == (
            f"at most {shown} cm, for at least 50% of the window; fails past {shown} cm"
        )
        statuses = [v for k, v in row.items() if k.endswith(" status")]
        assert statuses and set(statuses) == {"not evaluated"}
        assert {v for k, v in row.items() if " yours " in k} == {""}
        assert not [line for line in page.browser.console() if line.startswith("exception")]
    finally:
        page.close()
