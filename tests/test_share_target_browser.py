"""Imported window-share passing targets survive actual Chrome report downloads."""

import json

import pytest
from test_browser_results import Page
from test_physics_success_browser import client as _client
from test_results_server import SET
from test_results_server import tree as _tree

client = _client
tree = _tree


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
