"""A reader's share choice reaches Apply and actual downloaded scenario/report files."""

import io
import json
import zipfile

import pytest
import yaml
from test_browser_results import Page
from test_results_server import SET
from test_results_server import client as _client
from test_results_server import tree as _tree

client = _client
tree = _tree


@pytest.mark.godot
def test_share_apply_and_download_keep_the_scored_fraction_and_frame_counts(client, tmp_path):
    page = Page(f"{client.base}/sets/{SET}/#rules", tmp_path / "downloads")
    try:
        page.click("Next: When it happens")
        page.click("Next: How long it holds")
        page.click("At least a share of the window")
        assert page.js("__set('Share of window', '70')") == "70"
        assert page.js("__set('Success distance', '25')") == "25"
        clip = page.js("rlTable(typeById(rl().type), rl()).clip_id")
        page.click(f"Apply to clip {clip}")
        page.wait("!st.applying && st.applied && st.applied.kind === 'rules'", 90)
        applied = page.js("({doc:st.applied.scenarioDoc,reports:st.applied.reports})")
        assert applied["doc"]["success"] == {
            "type": "distance_share",
            "dist_m": 0.25,
            "share_of_window": 0.7,
            "pairs": "any",
            "agents": "any",
        }
        assert applied["reports"]
        for record in applied["reports"]:
            success = record["result"]["in_window"]["success"]["distance_share"]
            assert success["share_of_window"] == 0.7
            assert success["required_window_frames"] == (7 * success["n_window_frames"] + 9) // 10
        name, data, message = page.export(
            {
                "Full results (report.json)": True,
                "Scenario and rules files": True,
            }
        )
        assert name.endswith(".zip") and "Downloaded" in message
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            assert archive.testzip() is None
            scenarios = [n for n in archive.namelist() if n.endswith("_scenario.yaml")]
            assert scenarios
            for name in scenarios:
                assert yaml.safe_load(archive.read(name))["success"] == applied["doc"]["success"]
            report = json.loads(
                archive.read(next(n for n in archive.namelist() if n.endswith("_report.json")))
            )
            assert report
            for record in report:
                assert record["result"]["scenario"]["success"] == applied["doc"]["success"]
                assert (
                    record["result"]["in_window"]["success"]["distance_share"]["share_of_window"]
                    == 0.7
                )
        assert not [line for line in page.browser.console() if line.startswith("exception")]
    finally:
        page.close()
