"""Runs launched outside the server appear while the website stays open."""

import os

import pytest
from test_results_server import SET
from test_results_server import client as _results_client
from test_results_server import tree as _results_tree

from interactionbench.evaluation import evaluate
from interactionbench.execution import run_attempt

client = _results_client
tree = _results_tree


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
