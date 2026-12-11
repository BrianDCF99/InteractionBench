"""Real 30/25 fps trials share time without extending the shorter run's measurements."""

import csv
import io
import json

import pytest
import yaml
from evaluation_fixtures import MESH_MJCF, write_trial
from test_browser_results import Page
from test_results_server import Client
from test_web_runtime import runtime as _runtime

from evalkit.resources import SCENARIOS_DIR
from interactionbench.evaluation import evaluate
from interactionbench.evaluation.server import ResultsApp
from interactionbench.execution import run_attempt

runtime = _runtime


@pytest.mark.godot
def test_nondividing_rates_seek_the_exact_endpoint_in_3d_and_download_native_flags(
    runtime, tmp_path
):
    roots, results = [], {}
    for method, frames, step, fps in [("a", 31, 33_333_333, 30), ("b", 25, 40_000_000, 25)]:
        paths = write_trial(tmp_path / method, frames=frames, step_ns=step, mjcf=MESH_MJCF)
        scenario = yaml.safe_load((SCENARIOS_DIR / "handshake.yaml").read_text())
        scenario["trigger"].update(tau_m=5, k_frames=1, hysteresis=False)
        scenario["success"].update(dist_m=0.01, min_frames=1)
        definition = paths["config"].parent / "whole-clip.yaml"
        definition.write_text(yaml.safe_dump(scenario))
        config = yaml.safe_load(paths["config"].read_text())
        config.update(method=method, scenario=definition.name)
        config["human"]["fps"] = fps
        config["options"].update(plots=False)
        paths["config"].write_text(yaml.safe_dump(config))
        outcome, execution = run_attempt(paths["setup"], method)
        assert execution["status"] == "completed"
        result = evaluate(outcome, paths["config"])
        assert result.status == "completed", result.reason
        results[method] = result
        roots.append(paths["runs"])
    served = Client(ResultsApp(roots, state=tmp_path / "state", web_viewer=runtime))
    page = Page(f"{served.base}/sets/handshake-mini/#viewer", tmp_path / "downloads")
    try:
        page.viewers(["human", ("a", "kinematic"), ("b", "kinematic")])
        page.wait("(ui.v3||[]).length===2 && ui.v3.every(x=>x.ready && x.canLine)", 90)
        page.js("__set('Jump using the flags of','3')")
        page.wait("(ui.v3||[]).length===2 && ui.v3.every(x=>x.ready && x.canLine)", 90)
        page.js("vw().frame=29;vsync()")
        page.wait(
            "ui.v3.filter(x=>x.tl.method==='b').every(x=>x.ready && x.frame.contentWindow.ibViewer.currentFrame===24)",  # noqa: E501 (embedded JavaScript)
            30,
        )
        ended = json.loads(
            page.js(
                "JSON.stringify((()=>{const x=ui.v3.find(x=>x.tl.method==='b');return {cap:x.cap.textContent,gap:x.gap.textContent,info:JSON.parse(x.frame.contentWindow.ibViewer.measureInfo())}})())"  # noqa: E501 (embedded JavaScript)
            )
        )
        assert "run ended" in ended["cap"]
        assert "no data" in ended["gap"] and ended["info"]["visible"] is False
        page.js("vw().frame=28;vsync()")
        page.click("Next flagged frame")
        endpoint = page.js("vw().frame / ui.v.g.fps")
        assert endpoint == pytest.approx(24 / 25, abs=1e-12)
        page.wait(
            "ui.v3.filter(x=>x.tl.method==='b').every(x=>JSON.parse(x.frame.contentWindow.ibViewer.measureInfo()).frame===24 && JSON.parse(x.frame.contentWindow.ibViewer.measureInfo()).visible)",  # noqa: E501 (embedded JavaScript)
            30,
        )
        own = json.loads((results["b"].directory / "gap_curves.json").read_text())["candidates"][
            "b"
        ]["values"]
        shown = page.js(
            "JSON.parse(ui.v3.find(x=>x.tl.method==='b').frame.contentWindow.ibViewer.measureInfo()).value_cm"
        )
        assert shown == pytest.approx(own[24], abs=0.00051)
        page.click("Previous flagged frame")
        assert page.js("vw().frame / ui.v.g.fps") == pytest.approx(23 / 25, abs=1e-12)
        page.click("Next flagged frame")
        assert page.js("vw().frame / ui.v.g.fps") == pytest.approx(24 / 25, abs=1e-12)
        name, data, _ = page.export({"Flagged frames (CSV)": True})
        assert name.endswith(".csv")
        rows = list(
            csv.DictReader(
                io.StringIO(
                    "\n".join(
                        line for line in data.decode().splitlines() if not line.startswith("#")
                    )
                )
            )
        )
        native = [row for row in rows if row["viewer"] == "Viewer 3"]
        assert native[-1]["frame"] == "24" and float(native[-1]["time_s"]) == 0.96
        assert float(native[-1]["value"]) == own[24]
        assert not [line for line in page.browser.console() if line.startswith("exception")]
    finally:
        page.browser.close()
        served.close()
