"""Document versions in actual Chrome (evalkit.schemas, evalkit/web/schema_core.js).

A built page whose data is newer than this evaluator reads says why on every route and shows no
results; the same page from legacy (unstamped) data shows exactly what the current one shows; an
Apply whose job wrote a newer report is refused by the results server, and an Apply answer the
page cannot read is refused by the page, each with the versions named and nothing applied.
"""

import json
import re
from pathlib import Path

import pytest
from test_browser_results import Page
from test_physics_success_browser import client as _client
from test_results_server import SET, _page_data
from test_results_server import tree as _tree

client = _client
tree = _tree

UNREAD = "These results cannot be shown: "
NEWER_PAGE = "page data: page_data data is schema version 2; this evaluator reads up to version 1."
NEWER_REPORT = "report data is schema version 2; this evaluator reads up to version 1"
ROOT = "document.getElementById('root').innerText"


def _strip(value):
    if isinstance(value, dict):
        return {k: _strip(v) for k, v in value.items() if k not in ("schema", "schema_version")}
    if isinstance(value, list):
        return [_strip(v) for v in value]
    return value


def _page(tree, folder: Path, edit=None) -> Path:
    """The evaluator's own page of the first evaluation (its report and curves), its embedded
    data changed by `edit`."""
    from evalkit.tools.build_metrics_page import build_page, embed

    evaluation = next((tree["first"] / "evaluations").glob(f"{SET}-*"))
    index = build_page(
        [evaluation / "report.json"], folder, curves=[evaluation / "gap_curves.json"]
    )
    if edit is not None:
        path = index.parent / "data.js"
        text = path.read_text()
        raw = re.search(r"window\.EM_DATA\.data = (.*?);\n", text, re.S).group(1)
        path.write_text(text.replace(raw, embed(edit(json.loads(raw)))))
    return index


def _go(page: Page, route: str) -> str:
    page.js(f"location.hash = {json.dumps(route)}")
    page.wait(f"location.hash === {json.dumps(route)}")
    return page.js(ROOT)


@pytest.mark.godot
def test_a_page_of_newer_data_says_why_on_every_route_in_chrome(tree, tmp_path):
    def newer(data):
        return {**data, "schema": "interaction-eval.page-data.v2", "schema_version": 2}

    index = _page(tree, tmp_path / "page", newer)
    page = Page(index.as_uri() + "#results", tmp_path / "downloads")
    try:
        for route in ("#results", "#viewer", "#rules", "#library"):
            text = _go(page, route)
            assert text.startswith(UNREAD + NEWER_PAGE), (route, text)
            assert page.js("document.querySelectorAll('[role=alert]').length") == 1
            assert page.js("document.querySelectorAll('table, svg, canvas, iframe').length") == 0
        assert page.exceptions() == []
    finally:
        page.close()


@pytest.mark.godot
def test_a_page_of_legacy_data_shows_what_the_current_page_shows_in_chrome(tree, tmp_path):
    shown = []
    for name, edit in (("current", None), ("legacy", _strip)):
        page = Page(_page(tree, tmp_path / name, edit).as_uri() + "#results", tmp_path / name)
        try:
            shown.append([_go(page, route) for route in ("#results", "#rules", "#results")])
            assert page.exceptions() == []
        finally:
            page.close()
    assert all(UNREAD not in text and text for text in shown[0])
    assert shown[0] == shown[1]


def _apply_in_chrome(client, tmp_path) -> tuple[str, object]:
    page = Page(f"{client.base}/sets/{SET}/#rules", tmp_path / "downloads")
    try:
        page.wait("document.body.innerText.includes('Apply to the evaluations')")
        page.click("Apply to clip")
        page.wait("!st.applying && document.body.innerText.includes('Apply failed')", 300)
        text = page.js("document.body.innerText")
        status = next(line for line in text.splitlines() if line.startswith("Apply failed"))
        assert page.exceptions() == []
        return status, page.js("st.applied")
    finally:
        page.close()


def _newer_job_report(monkeypatch):
    """The Apply job's report.json is rewritten at version 2 as soon as the job ends."""
    from interactionbench.evaluation import server

    real = server.subprocess.run

    def run(command, *args, **kwargs):
        done = real(command, *args, **kwargs)
        if "interactionbench.evaluation.applying" in command:
            report = Path(kwargs["cwd"]) / "report.json"
            records = json.loads(report.read_text())
            report.write_text(
                json.dumps(
                    [
                        {**r, "schema": "interaction-eval.report.v2", "schema_version": 2}
                        for r in records
                    ]
                )
            )
        return done

    monkeypatch.setattr(server.subprocess, "run", run)


@pytest.mark.godot
def test_apply_of_a_newer_report_is_refused_by_the_server_in_chrome(client, tmp_path, monkeypatch):
    before = _page_data(client)
    _newer_job_report(monkeypatch)
    status, applied = _apply_in_chrome(client, tmp_path)
    assert status == "Apply failed: report.json: " + NEWER_REPORT and applied is None
    assert _page_data(client) == before


@pytest.mark.godot
def test_an_apply_answer_the_page_cannot_read_is_refused_by_the_page_in_chrome(
    client, tmp_path, monkeypatch
):
    """A server whose answer carries newer report records (its own check switched off here, as an
    older page reading a newer server would see it): the page refuses the answer itself."""
    from interactionbench.evaluation import server

    _newer_job_report(monkeypatch)
    monkeypatch.setattr(server, "check_applied", lambda *_args: None)
    status, applied = _apply_in_chrome(client, tmp_path)
    assert status == "Apply failed: Apply: report records: " + NEWER_REPORT and applied is None
