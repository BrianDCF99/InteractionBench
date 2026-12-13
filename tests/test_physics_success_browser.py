"""Actual browser readouts and downloaded CSV keep the physics outcome's success verdicts."""

import csv
import io

import pytest
from test_browser_results import Page
from test_results_server import SET, Client, _demo, _viewer_build
from test_results_server import tree as _tree

from interactionbench.evaluation.server import ResultsApp

tree = _tree


@pytest.fixture
def client(tree, tmp_path):
    # A public test runtime enables run selection. This test checks controls/exports, not 3D.
    app = ResultsApp(
        tree["roots"], state=tmp_path / "state", web_viewer=_viewer_build(tmp_path / "test runtime")
    )
    client = Client(app)
    yield client
    client.close()


@pytest.mark.godot
def test_physics_success_csv_matches_the_selected_run_and_partial_verdicts_stay_empty(
    client, tmp_path
):
    demo = _demo(client)
    clip = client.json("/api/sets")[0]["clips"][0]
    blocks = demo["physics"][clip]["ib_fixture"]
    page = Page(f"{client.base}/sets/{SET}/#viewer", tmp_path / "downloads")
    try:
        assert any(
            b["interaction"]["success"]["physics"]["status"] == "available" for b in blocks.values()
        )
        assert any(
            b["interaction"]["success"]["physics"]["status"] == "partial" for b in blocks.values()
        )
        for mode, block in blocks.items():
            page.viewers([("ib_fixture", mode)])
            name, data, _ = page.export({"Physics results (CSV)": True})
            assert name.endswith("_physics_results.csv")
            rows = list(
                csv.DictReader(
                    io.StringIO(
                        "\n".join(
                            line for line in data.decode().splitlines() if not line.startswith("#")
                        )
                    )
                )
            )
            rows = [
                row for row in rows if row["metric"].startswith("Success on the physics output")
            ]
            assert rows
            task = block["interaction"]["success"]["physics"]
            if task["status"] == "available":
                values = {
                    key: value
                    for key, value in task["results"].items()
                    if isinstance(value, dict) and "success" in value
                }
                assert len(rows) == len(values)
                for row in rows:
                    key = row["metric"].split("(", 1)[1].rstrip(")")
                    assert int(row["value"]) == int(values[key]["success"])
                    assert row["run_id"] == block["source"]["run_id"]
                    assert "fixed reference height ratio" in row["note"]
            else:
                assert all(row["value"] == "" for row in rows)
                assert task["reason"] in rows[0]["note"]
        assert not [line for line in page.browser.console() if line.startswith("exception")]
    finally:
        page.close()
