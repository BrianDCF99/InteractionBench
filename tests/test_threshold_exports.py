"""A multi-run export never attributes the first run's thresholds to other runs."""

import csv
import io
import json
import subprocess

from evalkit.resources import PROTOTYPE_DIR


def test_each_csv_row_and_viewer_keeps_its_own_thresholds():
    javascript = r"""
const vm=require('vm'),fs=require('fs'),c={};vm.createContext(c);
vm.runInContext(fs.readFileSync(process.argv[1],'utf8'),c);
const runs=[1,2].map(viewer=>({viewer,source:'synthetic',type:'handshake',clip:'one',method:'m'+viewer,mode:'kinematic'}));
const a=['skating.theta_m_s=0.2 m/s','reported','default'],b=['skating.theta_m_s=0.4 m/s','calibrated','user'];
c.runs=runs;c.rows=[{group:'whole',metric:'Foot skating',unit:'s',line:'',thr:a,cells:[{value:1,status:'ok',thr:a},{value:2,status:'ok',thr:b}]}];
c.rows.push({group:'whole',metric:'Jerk',unit:'m/s3',line:'',thr:['','',''],cells:[{value:1,status:'ok',thr:['','','']},{value:2,status:'ok',thr:['','','']}]});
console.log(vm.runInContext('JSON.stringify({table:tableCsv(runs,rows),long:longCsv(runs,rows)})',c));
"""  # noqa: E501 (embedded JavaScript)
    done = subprocess.run(
        ["node", "-e", javascript, str(PROTOTYPE_DIR / "js/46_export_core.js")],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert done.returncode == 0, done.stderr
    output = json.loads(done.stdout)

    def rows(text):
        return list(
            csv.DictReader(
                io.StringIO(
                    "\n".join(line for line in text.splitlines() if not line.startswith("#"))
                )
            )
        )

    long = rows(output["long"])
    assert [r["thresholds used"] for r in long[:2]] == [
        "skating.theta_m_s=0.2 m/s",
        "skating.theta_m_s=0.4 m/s",
    ]
    assert [r["threshold origin"] for r in long[:2]] == ["default", "user"]
    table = rows(output["table"])[0]
    assert table["thresholds used"] == "varies by viewer"
    assert table["Viewer 1 thresholds used"] == "skating.theta_m_s=0.2 m/s"
    assert table["Viewer 2 thresholds used"] == "skating.theta_m_s=0.4 m/s"
    assert table["Viewer 2 threshold basis"] == "calibrated"

    assert rows(output["table"])[1]["thresholds used"] == ""
