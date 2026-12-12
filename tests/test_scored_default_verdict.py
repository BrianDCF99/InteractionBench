"""The default verdict beside a reader's target belongs to the displayed computed table."""

import dataclasses
import json
import subprocess

from evalkit.page_data import page_data_from_records
from evalkit.report import json_records, run_report
from evalkit.resources import PROTOTYPE_DIR
from evalkit.robot_config import find_robot_config
from evalkit.scenarios.scenario import load_scenario
from evalkit.synthetic import make_clip


def test_applied_table_does_not_take_its_default_verdict_from_the_old_report():
    clip = make_clip(clip_id="one", method="test")
    robot = find_robot_config("synthetic_g1")
    scenario = load_scenario("handshake")
    old = json_records(run_report([clip], scenario, robot))
    changed = dataclasses.replace(
        scenario, success={**scenario.success, "dist_m": 0.001, "min_frames": 1}
    )
    applied = json_records(run_report([clip], changed, robot))
    key = "distance_std"
    expected = applied[0]["result"]["in_window"]["success"][key]
    assert old[0]["result"]["in_window"]["success"][key]["success"] is True
    assert expected["success"] is False
    data = page_data_from_records(old)
    table = page_data_from_records(applied)["tables"][0]
    js = r"""
const vm=require('vm'),fs=require('fs'),p=JSON.parse(fs.readFileSync(0,'utf8'));
const c={DATA:p.data,tableThr:(t,k)=>t.thresholds[k]};vm.createContext(c);
vm.runInContext(fs.readFileSync(process.argv[1],'utf8'),c);c.t=p.table;
console.log(vm.runInContext("JSON.stringify(defaultVerdict(t,'test','hand_gap_wrist_rr_handshake'))",c));
"""
    done = subprocess.run(
        [
            "node",
            "-e",
            js,
            str(PROTOTYPE_DIR / "js/47_results_page.js"),
        ],
        # Keep the full report while respecting Windows' command-line limit.
        input=json.dumps({"data": {**data, "reports": old}, "table": table}),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert done.returncode == 0, done.stderr
    verdict = json.loads(done.stdout)
    assert verdict["success"] is False
    assert verdict["closest"] == expected["closest_gap_m"] * 100
    assert "0.001 m" in verdict["label"]
