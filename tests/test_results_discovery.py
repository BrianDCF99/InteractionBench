"""Runs launched outside the server appear while the website stays open."""

import os

import pytest
from test_results_server import SET
from test_results_server import client as _results_client
from test_results_server import tree as _results_tree

from interactionbench.evaluation import evaluate
from interactionbench.evaluation.catalog import Catalog
from interactionbench.evaluation.server import ResultsApp
from interactionbench.execution import run_attempt

client = _results_client
tree = _results_tree


@pytest.mark.godot
def test_discovery_keeps_the_actual_physics_run_when_its_catalogue_key_changes(tree, tmp_path):
    from browser_cdp import Browser
    from test_results_server import Client

    chrome = os.environ.get("CHROME")
    if not chrome:
        pytest.skip("CHROME is required for actual browser discovery")
    app = ResultsApp([tree["first"]], state=tmp_path / "state")
    served = Client(app)
    browser = Browser(chrome)
    try:
        browser.call("Page.navigate", url=f"{served.base}/sets/{SET}/#viewer")
        browser.wait("typeof vw === 'function' && DATA.evaluations.length === 1", 60)
        # This test checks discovery/physics data without requiring a web runtime
        # build. Select the saved physics run directly; real 3D has its own suite.
        browser.eval(
            "(()=>{const r=vw(),e=DATA.evaluations[0];r.count=3;"
            "r.tiles[2]={...r.tiles[1],kind:'robot',method:e.column,mode:e.mode};render();})()"
        )
        assert browser.eval("!!physicsOf(vw().tiles[2])") is True
        original = browser.eval("JSON.stringify(vw().tiles[2])")
        identity = browser.eval(
            "DATA.evaluations.find(e=>e.mode===vw().tiles[2].mode).evaluation_id"
        )
        # The same physical run is now discovered from an outer root alongside
        # neighboring runs. Its opaque key and disambiguated display name change.
        app.catalog = Catalog(tree["roots"])
        browser.eval("clearTimeout(discoveryTimer); discoverResults()")
        browser.wait("DATA.evaluations.length > 1", 20)
        expected = next(
            e
            for e in served.json(f"/sets/{SET}/api/snapshot")["data"]["evaluations"]
            if e["evaluation_id"] == identity
        )
        assert browser.eval("vw().tiles[2].mode") == expected["mode"]
        assert browser.eval("vw().tiles[2].method") == expected["column"]
        assert browser.eval("!!physicsOf(vw().tiles[2])") is True
        assert browser.eval("DATA.viewer.methods.includes(vw().tiles[2].method)") is True
        assert browser.eval("DATA.viewer.modes.some(m=>m.id===vw().tiles[2].mode)") is True
        assert (
            browser.eval(
                "DATA.library.types.every(t=>Object.hasOwn(DEMO.clips,t.id)||!!t.based_on)"
            )
            is True
        )
        assert browser.eval("JSON.stringify(vw().tiles[2])") != original
        assert browser.eval("document.querySelector('footer').firstChild.textContent") == (
            browser.eval("DEMO.footer")
        )
        assert not [x for x in browser.console() if x.startswith("exception")]
    finally:
        browser.close()
        served.close()


def test_set_snapshot_is_versioned_and_matches_its_generated_page(client):
    snapshot = client.json(f"/sets/{SET}/api/snapshot")
    assert snapshot["fingerprint"] == snapshot["demo"]["fingerprint"]
    assert snapshot["data"]["evaluations"]
    assert all(e["settings"]["scenario_yaml"] for e in snapshot["data"]["evaluations"])
    assert snapshot["data"]["library"]["sources"] == ["InteractionBench outcomes"]


@pytest.mark.godot
def test_external_trial_is_discovered_without_losing_a_rules_draft_or_pane_selection(client, tree):
    from browser_cdp import Browser

    chrome = os.environ.get("CHROME")
    if not chrome:
        pytest.skip("CHROME is required for actual browser discovery")
    browser = Browser(chrome)
    try:
        browser.call("Page.navigate", url=f"{client.base}/sets/{SET}/#viewer")
        browser.wait(
            "typeof vw === 'function' && document.body.innerText.includes('How many viewers')", 60
        )
        chosen = browser.eval(
            "JSON.stringify(vw().tiles.map(t=>({type:t.type,clip:t.clip,method:t.method,mode:t.mode})))"
        )
        initial = browser.eval("DATA.evaluations.length")
        browser.eval("location.hash='#rules'")
        browser.wait("document.body.innerText.includes('Next: When it happens')", 20)
        browser.eval(
            "[...document.querySelectorAll('button')].find(b=>b.textContent.startsWith('Next: When it happens')).click()"  # noqa: E501 (retained literal/expectation)
        )
        browser.eval(
            "(()=>{const e=document.querySelector('[aria-label=\"How close\"]');e.value='17';e.dispatchEvent(new Event('change'));document.querySelector('[aria-label=\"How close\"]').focus();})()"  # noqa: E501 (retained literal/expectation)
        )
        assert browser.eval('document.activeElement.getAttribute("aria-label")') == "How close"
        draft = browser.eval("JSON.stringify(outDoc(rl()))")
        outcome, status = run_attempt(tree["setup"], "externally-launched")
        assert status["status"] == "completed"
        result = evaluate(outcome, tree["config"])
        assert result.status == "completed", result.reason
        browser.wait(f"DATA.evaluations.length === {initial + 1}", 20)
        assert browser.eval("JSON.stringify(outDoc(rl()))") == draft
        assert browser.eval('document.activeElement.getAttribute("aria-label")') == "How close"
        assert browser.eval("document.querySelector('[aria-label=\"How close\"]').value") == "17"
        assert (
            browser.eval(
                "JSON.stringify(vw().tiles.map(t=>({type:t.type,clip:t.clip,method:t.method,mode:t.mode})))"
            )
            == chosen
        )
        browser.eval("location.hash='#viewer'")
        browser.wait("document.body.innerText.includes('How many viewers')", 20)
        assert browser.eval('DATA.evaluations.some(e=>e.run === "externally-launched")')
        browser.call("Page.navigate", url=client.base)
        browser.wait("document.body.innerText.includes('externally-launched')", 20)
        another, _ = run_attempt(tree["setup"], "another-external-trial")
        browser.wait("document.body.innerText.includes('another-external-trial')", 20)
        assert another.is_dir()
        assert not [x for x in browser.console() if x.startswith("exception")]
    finally:
        browser.close()
