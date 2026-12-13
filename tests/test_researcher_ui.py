"""Researcher-facing help and navigation in an actual browser, not a mock DOM."""

import os

import pytest
from test_results_server import SET
from test_results_server import client as _client
from test_results_server import tree as _tree

client = _client
tree = _tree


def _browser():
    from browser_cdp import Browser

    chrome = os.environ.get("CHROME")
    if not chrome:
        pytest.skip("CHROME is required for the researcher UI checks")
    browser = Browser(chrome)
    browser.call("Emulation.setFocusEmulationEnabled", enabled=True)
    return browser


@pytest.mark.godot
def test_help_is_dismissible_hoverable_focusable_and_touch_accessible(client):
    browser = _browser()
    try:
        browser.call("Page.navigate", url=client.base)
        browser.wait("document.getElementById('status').textContent.includes('runs')")
        assert browser.eval("document.querySelectorAll('.set-card').length > 0")
        assert browser.eval("!!window.ResearchHelp")
        assert browser.eval(
            "document.querySelector('[aria-label=\"About evaluation sets\"]') !== null"
        )
        browser.eval(
            "window.hb=document.querySelector('[aria-label=\"About evaluation sets\"]'); hb.focus()"
        )
        assert browser.eval("hb.getAttribute('aria-expanded')") == "true"
        assert (
            browser.eval("document.getElementById(hb.getAttribute('aria-controls')).hidden")
            is False
        )
        assert (
            "completed evaluations"
            in browser.eval(
                "document.getElementById(hb.getAttribute('aria-controls')).textContent"
            ).lower()
        )
        browser.call("Input.dispatchKeyEvent", type="keyDown", key="Escape", code="Escape")
        assert browser.eval("hb.getAttribute('aria-expanded')") == "false"
        # Hover opens it, and moving onto its content does not dismiss it.
        box = browser.eval(
            "(()=>{let r=hb.getBoundingClientRect();return {x:r.x+r.width/2,y:r.y+r.height/2}})()"
        )
        browser.call("Input.dispatchMouseEvent", type="mouseMoved", **box)
        browser.wait("hb.getAttribute('aria-expanded') === 'true'")
        box = browser.eval(
            "(()=>{let p=document.getElementById(hb.getAttribute('aria-controls'));"
            "let r=p.getBoundingClientRect();"
            "return {x:r.x+10,y:r.y+10}})()"
        )
        browser.call("Input.dispatchMouseEvent", type="mouseMoved", **box)
        assert browser.eval("hb.getAttribute('aria-expanded')") == "true"
        browser.eval("document.body.click()")
        assert browser.eval("hb.getAttribute('aria-expanded')") == "false"
        browser.call(
            "Emulation.setDeviceMetricsOverride",
            width=390,
            height=740,
            deviceScaleFactor=1,
            mobile=True,
        )
        browser.eval("hb.click()")
        assert browser.eval("hb.getAttribute('aria-expanded')") == "true"
        assert browser.eval(
            "(()=>{let p=document.getElementById(hb.getAttribute('aria-controls'));"
            "let r=p.getBoundingClientRect();"
            "return r.x>=0&&r.right<=innerWidth&&r.y>=0&&r.bottom<=innerHeight})()"
        )
        assert browser.eval("document.documentElement.scrollWidth <= innerWidth")
        browser.eval("document.querySelector('.help-close').click()")
        assert browser.eval("hb.getAttribute('aria-expanded')") == "false"
        assert browser.eval("document.activeElement === hb")
        assert not [x for x in browser.console() if x.startswith("exception")]
    finally:
        browser.close()


@pytest.mark.godot
def test_run_details_downloads_and_contextual_navigation_remain_reachable(client):
    browser = _browser()
    try:
        browser.call("Page.navigate", url=client.base)
        browser.wait("document.getElementById('status').textContent.includes('runs')")
        assert browser.eval("document.querySelectorAll('.run-card').length > 0")
        assert "unfinished" in browser.eval("document.querySelector('#runs').innerText")
        # Files are still usable, but no longer dominate the default run view.
        assert browser.eval("document.querySelectorAll('details.run-files:not([open])').length > 0")
        href = browser.eval("document.querySelector('details.run-files a').getAttribute('href')")
        assert client.get(href)[0] == 200
        assert (
            browser.eval("document.querySelector('.set-card a.primary').getAttribute('href')")
            == f"/sets/{SET}/#viewer"
        )
        browser.call("Page.navigate", url=f"{client.base}/sets/{SET}/#viewer")
        browser.wait(
            "typeof renderViewer === 'function' && !!document.querySelector('#workspace-nav')"
        )
        assert (
            browser.eval("document.querySelector('#workspace-nav a').getAttribute('href')") == "/"
        )
        browser.eval("document.querySelector('a.skip').click()")
        assert browser.eval("location.hash") == "#viewer"
        assert browser.eval("document.activeElement.id") == "root"
        browser.eval("st.type='handshake';location.hash='#rules'")
        browser.wait(
            "location.hash === '#rules' && !!document.querySelector('[aria-label=\"About Rules\"]')"
        )
        assert browser.eval("document.querySelectorAll('.research-help').length") >= 5
        # Navigating by links uses the same app, preserving unsaved controls.
        browser.eval(
            "rl().doc.trigger.tau_m=0.123; document.querySelector('[data-next=viewer]').click()"
        )
        browser.wait("location.hash === '#viewer' && !!document.querySelector('h1')")
        browser.eval("document.querySelector('[data-next=rules]').click()")
        browser.wait("location.hash === '#rules' && !!document.querySelector('h1')")
        assert browser.eval("rl().doc.trigger.tau_m") == 0.123
        # Every secondary page has a deterministic way back, even when opened directly.
        for suffix in ("builder.html", "site/", "site/overview.html", "site/builder.html"):
            browser.call("Page.navigate", url=f"{client.base}/sets/{SET}/{suffix}")
            browser.wait("!!document.querySelector('[aria-label=\"Evaluation navigation\"]')")
            links = browser.eval(
                "[...document.querySelectorAll('[aria-label=\"Evaluation navigation\"] a')]"
                ".map(a=>a.getAttribute('href'))"
            )
            assert f"/sets/{SET}/#viewer" in links
            assert "/" in links
            for link in links:
                assert client.get(link)[0] == 200
        assert not [x for x in browser.console() if x.startswith("exception")]
    finally:
        browser.close()


@pytest.mark.godot
def test_each_run_link_selects_its_own_physics_replay_and_missing_run_is_visible(client):
    browser = _browser()
    try:
        for run in client.json("/api/runs")["runs"]:
            if not any(e["status"] == "completed" for e in run["evaluations"]):
                continue
            browser.call(
                "Page.navigate", url=f"{client.base}/sets/{SET}/?outcome={run['run']}#viewer"
            )
            browser.wait("!!document.querySelector('#workspace-nav a')")
            selected = browser.eval(
                "(()=>{let r=vw(),e=DATA.evaluations.find(e=>e.mode===r.tiles[2].mode);"
                "return {key:e.outcome_key,method:e.column,shown:r.tiles[2].method}})()"
            )
            assert selected == {
                "key": run["run"],
                "method": selected["method"],
                "shown": selected["method"],
            }
        browser.call("Page.navigate", url=f"{client.base}/sets/{SET}/?outcome=missing#viewer")
        browser.wait("document.body.innerText.includes('selected run is not available')")
        assert not [x for x in browser.console() if x.startswith("exception")]
    finally:
        browser.close()


@pytest.mark.godot
def test_exported_page_bundles_help_and_long_untrusted_text_stays_contained(client, tmp_path):
    from evalkit.tools.build_metrics_page import build_page

    run = next(
        r
        for r in client.json("/api/runs")["runs"]
        if any(e["status"] == "completed" for e in r["evaluations"])
    )
    ev = next(e for e in run["evaluations"] if e["status"] == "completed")
    report = tmp_path / "inputs" / "report.json"
    report.parent.mkdir()
    report.write_bytes(
        client.get(f"/api/runs/{run['run']}/evaluations/{ev['evaluation_key']}/files/report.json")[
            2
        ]
    )
    page = build_page([report], tmp_path / "page")
    browser = _browser()
    try:
        browser.call("Page.navigate", url=page.as_uri() + "#rules")
        browser.wait("!!document.querySelector('[aria-label=\"About Rules\"]')")
        assert browser.eval("typeof window.ResearchHelp.note") == "function"
        browser.call(
            "Emulation.setDeviceMetricsOverride",
            width=390,
            height=740,
            deviceScaleFactor=1,
            mobile=True,
        )
        browser.eval(
            "(()=>{let n=ResearchHelp.note('Long source',"
            "'<img src=x onerror=window.injected=true> ' + 'A long source. '.repeat(600));"
            "document.body.append(n);n.querySelector('button').click();})()"
        )
        assert browser.eval("window.injected === undefined")
        assert browser.eval("document.querySelector('.help-panel:not([hidden]) img') === null")
        assert browser.eval(
            "(()=>{let p=document.querySelector('.help-panel:not([hidden])'),"
            "r=p.getBoundingClientRect();return p.scrollHeight>p.clientHeight&&r.top>=0&&"
            "r.bottom<=innerHeight&&r.left>=0&&r.right<=innerWidth})()"
        )
        browser.call("Input.dispatchKeyEvent", type="keyDown", key="Escape", code="Escape")
        assert browser.eval("document.querySelector('.help-panel:not([hidden])') === null")
        assert not [x for x in browser.console() if x.startswith("exception")]
    finally:
        browser.close()


def test_ui_upgrade_rebuilds_the_static_pages_without_changing_run_data(client, monkeypatch):
    from interactionbench.evaluation import static_site

    before = client.json(f"/sets/{SET}/api/revision")
    assert client.get(f"/sets/{SET}/site/")[0] == 200
    (old,) = (client.app.state / "sites").iterdir()
    old_bytes = (old / "index.html").read_bytes()
    monkeypatch.setattr(static_site, "source_identity", lambda: "new-installed-presentation")
    assert client.get(f"/sets/{SET}/site/")[0] == 200
    assert len(list((client.app.state / "sites").iterdir())) == 2
    assert (old / "index.html").read_bytes() == old_bytes
    assert client.json(f"/sets/{SET}/api/revision") == before
    for asset in ("research-help.js", "research-help.css"):
        assert client.get(f"/sets/{SET}/site/{asset}")[0] == 200


@pytest.mark.godot
def test_workspace_tabs_fit_a_phone_and_text_fields_remain_readable_in_dark_mode(client):
    import re

    browser = _browser()
    try:
        browser.call(
            "Emulation.setEmulatedMedia",
            features=[{"name": "prefers-color-scheme", "value": "dark"}],
        )
        browser.call(
            "Emulation.setDeviceMetricsOverride",
            width=390,
            height=740,
            deviceScaleFactor=1,
            mobile=True,
        )
        browser.call("Page.navigate", url=f"{client.base}/sets/{SET}/#rules")
        browser.wait("!!document.querySelector('[aria-label=\"About Rules\"]')")
        colors = browser.eval(
            "(()=>{let s=getComputedStyle(document.querySelector('input[type=text]'));"
            "return [s.color,s.backgroundColor]})()"
        )

        def luminance(color):
            rgb = [int(x) / 255 for x in re.findall(r"\d+", color)[:3]]
            linear = [v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in rgb]
            return sum(v * k for v, k in zip(linear, [0.2126, 0.7152, 0.0722], strict=True))

        light, dark = sorted([luminance(c) for c in colors], reverse=True)
        assert (light + 0.05) / (dark + 0.05) >= 4.5, colors
        browser.eval(
            "(()=>{let r=vw();r.count=4;r.tiles[3]={...r.tiles[2]};"
            "for(let k of Object.keys(DEMO.labels))if(k.includes('_physics_'))"
            "DEMO.labels[k]+=' · source group / '+'nested_run_folder_'.repeat(12);render()})()"
        )
        for tab in ("library", "rules", "viewer", "results"):
            browser.eval(f"location.hash='#{tab}'")
            browser.wait(
                f"document.getElementById('tab-{tab}').getAttribute('aria-selected')==='true'"
            )
            assert browser.eval("document.documentElement.scrollWidth <= 390"), (
                tab,
                browser.eval(
                    "[...document.querySelectorAll('body *')].filter(e=>e.getClientRects().length&&"
                    "e.getBoundingClientRect().right>390&&!e.closest('.table-scroll')&&!e.closest('svg'))"
                    ".slice(0,15).map(e=>[e.tagName,e.className,e.getBoundingClientRect().width])"
                ),
            )
        browser.eval(
            "document.querySelectorAll('details.threshold-details').forEach(e=>e.open=true)"
        )
        assert browser.eval("document.documentElement.scrollWidth <= 390")
        browser.eval(
            "[...document.querySelectorAll('button')].find(b=>b.textContent==='Export').click()"
        )
        browser.wait("!!document.querySelector('[role=dialog][aria-label=Export]')")
        assert browser.eval("document.documentElement.scrollWidth <= 390")
        assert browser.eval("document.querySelector('details.export-preview').open") is False
        assert not [x for x in browser.console() if x.startswith("exception")]
    finally:
        browser.close()


@pytest.mark.godot
def test_rejected_evaluation_keeps_its_error_visible_and_allows_a_second_attempt(
    client, monkeypatch
):
    from interactionbench.evaluation.server import HTTPError

    browser = _browser()
    real_post = client.app._post

    def reject(parts, body):
        if parts == ["api", "evaluate"]:
            raise HTTPError(409, "The evaluation settings changed. Refresh and try again.")
        return real_post(parts, body)

    try:
        monkeypatch.setattr(client.app, "_post", reject)
        browser.call("Page.navigate", url=client.base)
        browser.wait("document.querySelectorAll('.run-card').length > 0")
        click = (
            "[...document.querySelectorAll('.run-card .actions button')]"
            ".find(b=>!b.disabled).click()"
        )
        browser.eval(click)
        browser.wait("document.getElementById('action-status').getAttribute('role')==='alert'")
        assert "evaluation settings changed" in browser.eval(
            "document.getElementById('action-status').innerText"
        )
        browser.eval("RB.refresh()")
        assert "evaluation settings changed" in browser.eval(
            "document.getElementById('action-status').innerText"
        )
        assert browser.eval(
            "[...document.querySelectorAll('.run-card .actions button')].some(b=>!b.disabled)"
        )
        monkeypatch.setattr(client.app, "_post", real_post)
        browser.eval(click)
        browser.wait(
            "document.getElementById('action-status').innerText.includes('Evaluation queued')"
        )
        assert (
            browser.eval("document.getElementById('action-status').getAttribute('role')")
            == "status"
        )
        assert not [x for x in browser.console() if x.startswith("exception")]
    finally:
        browser.close()
