"""The reusable browser runtime draws the same wrist measure as real evaluated reports."""

import json
import os

import pytest
from test_web_runtime import runtime as _runtime
from test_web_runtime import served as _served

runtime = _runtime
served = _served


@pytest.mark.godot
def test_generic_runtime_uses_each_saved_runs_measurement_and_neutral_target(served):
    from browser_cdp import Browser

    chrome = os.environ.get("CHROME")
    if not chrome:
        pytest.skip("Chrome is required for the real 3D measurement check")
    browser = Browser(chrome)
    try:
        browser.call("Page.navigate", url=f"{served.base}/sets/handshake-mini/#viewer")
        browser.wait(
            "typeof ui !== 'undefined' && (ui.v3||[]).length === 2 && ui.v3.every(x=>x.ready && x.canLine)",  # noqa: E501 (embedded JavaScript)
            90,
        )
        for frame in (0, 15, 30):
            browser.eval(f"vw().frame={frame};vsync()")
            browser.wait(
                f"ui.v3.every(x=>JSON.parse(x.frame.contentWindow.ibViewer.measureInfo()).frame === {frame})",  # noqa: E501 (embedded JavaScript)
                30,
            )
            values = browser.eval(
                "JSON.stringify(ui.v3.map(x=>({info:JSON.parse(x.frame.contentWindow.ibViewer.measureInfo()),expected:x.s.vals["
                + str(frame)
                + "]})))"
            )
            for value in json.loads(values):
                assert value["info"]["available"] and value["info"]["visible"]
                assert value["info"]["value_cm"] == pytest.approx(value["expected"], abs=0.00051)
        browser.eval("vw().showGap=false;vsync()")
        browser.wait(
            "ui.v3.every(x=>!JSON.parse(x.frame.contentWindow.ibViewer.measureInfo()).visible)", 30
        )
        browser.eval("vw().showGap=true;vsync()")
        browser.wait(
            "ui.v3.every(x=>JSON.parse(x.frame.contentWindow.ibViewer.measureInfo()).visible)", 30
        )
        assert not [entry for entry in browser.console() if entry.startswith("exception")]
    finally:
        browser.close()
