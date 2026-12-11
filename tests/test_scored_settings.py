"""Saved scoring definitions belong to their evaluation, independent of current UI drafts."""

import json

import yaml
from evaluation_fixtures import write_trial

from interactionbench.evaluation import evaluate
from interactionbench.evaluation.server import ResultsApp
from interactionbench.execution import run_attempt


def test_page_keeps_each_evaluations_effective_scenario_and_robot(tmp_path):
    paths = write_trial(tmp_path)
    outcome, _ = run_attempt(paths["setup"], "own-settings")
    config = yaml.safe_load(paths["config"].read_text())
    scenario_path = paths["config"].parent / "own-scenario.yaml"
    from evalkit.resources import SCENARIOS_DIR

    definition = yaml.safe_load((SCENARIOS_DIR / "handshake.yaml").read_text())
    definition["trigger"].update(tau_m=0.12, k_frames=3)
    scenario_path.write_text(yaml.safe_dump(definition))
    config.update(scenario=scenario_path.name)
    config["options"].update(plots=False, frames=False)
    paths["config"].write_text(yaml.safe_dump(config))
    result = evaluate(outcome, paths["config"])
    assert result.status == "completed", result.reason
    app = ResultsApp([outcome.parent], state=tmp_path / "state", web_viewer=None)
    try:
        page = app.page(config["name"])
        data = json.JSONDecoder().raw_decode(
            page.scripts["data.js"].split("window.EM_DATA.data = ", 1)[1]
        )[0]
        settings = data["evaluations"][0]["settings"]
        effective = yaml.safe_load(settings["scenario_yaml"])
        assert effective["trigger"]["tau_m"] == 0.12
        assert effective["trigger"]["k_frames"] == 3
        assert effective["success"] == definition["success"]
        assert yaml.safe_load(settings["robot_yaml"]) == yaml.safe_load(
            (result.directory / "inputs/robot.yaml").read_text()
        )
        assert settings["thresholds"]["fall_rule"] == "A"
        from evalkit.thresholds import ThresholdSettings

        threshold_file = tmp_path / "exported-thresholds.yaml"
        threshold_file.write_text(settings["thresholds_yaml"])
        rerun = ThresholdSettings.load(threshold_file)
        for key, entry in settings["thresholds"]["entries"].items():
            assert rerun.value(key) == entry["value"]
        stored = json.loads((result.directory / "report.json").read_text())[0]
        profile = stored["keypoint_profile"]
        assert (
            settings["normalization"][profile]["height_ratio_robot_over_human"]
            == stored["result"]["meta"]["height_ratio_robot_over_human"]
        )
        assert settings["options"]["height_ratio"] == config["options"].get("height_ratio")

        # Execute the real export module with a genuine evaluation's data. A pending Rules
        # draft must never replace the scenario that produced the selected measurements.
        import subprocess

        from evalkit.resources import PROTOTYPE_DIR

        module = (PROTOTYPE_DIR / "js/47_results_page.js").read_text()
        item = data["evaluations"][0]
        ty = next(t for t in data["library"]["types"] if t["id"] == "handshake")
        payload = {"data": data, "item": item, "ty": ty, "module": module}
        javascript = r"""
const vm=require('vm'),p=JSON.parse(require('fs').readFileSync(0,'utf8'));
const tl={clip:p.item.clip,method:p.item.column,mode:'kinematic',type:'handshake',src:'synthetic',policy:''};
const selected=[{i:0,tl}], c={DATA:p.data,DEMO:{},st:{rs:{inc:{files:true}},rl:{type:'handshake'}},
 linesDoc:()=>({rules:[]}),RulesCore:{dump:()=>''},em:{sel:selected,kin:selected,phys:[]},
 scenarioText:()=>{throw Error('a draft was substituted for scored settings')},outDoc:()=>({trigger:{tau_m:99}})};
vm.createContext(c);vm.runInContext(p.module,c);vm.runInContext('exportModel=()=>em',c);
(async()=>{
 const original=await vm.runInContext('exportFiles({ety:'+JSON.stringify(p.ty)+'})',c);
 const another=JSON.parse(JSON.stringify(p.item));another.id+='-other';another.column+='-other';
 another.settings.scenario_yaml='name: handshake\ntrigger: {tau_m: 0.23, k_frames: 7}\n';
 c.DATA.evaluations.push(another);selected.push({i:1,tl:{...tl,method:another.column}});
 selected[0].tl.type='../../unsafe';
 const safe=await vm.runInContext('exportFiles({ety:'+JSON.stringify(p.ty)+'})',c);
 selected[0].tl.type='handshake';
 const multiple=await vm.runInContext('exportFiles({ety:'+JSON.stringify(p.ty)+'})',c);
 process.stdout.write(JSON.stringify({original,multiple,safe}));
})().catch(e=>{console.error(e);process.exitCode=1});
"""  # noqa: E501 (retained literal/expectation)
        done = subprocess.run(
            ["node", "-e", javascript],
            input=json.dumps(payload),
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert done.returncode == 0, done.stderr
        exported = json.loads(done.stdout)
        assert all(
            "/" not in file["name"] and "\\" not in file["name"]
            for file in exported["safe"]["files"]
        )
        original = next(
            f for f in exported["original"]["files"] if f["name"].endswith("_scenario.yaml")
        )
        assert yaml.safe_load(original["data"]) == effective
        variants = [
            f for f in exported["multiple"]["files"] if f["name"].endswith("_scenario.yaml")
        ]
        assert len(variants) == 2 and len({f["name"] for f in variants}) == 2
        assert sorted(yaml.safe_load(f["data"])["trigger"]["tau_m"] for f in variants) == [
            0.12,
            0.23,
        ]
        settings_files = [
            f for f in exported["multiple"]["files"] if f["name"].endswith("_settings.json")
        ]
        assert len(settings_files) == 2
        assert {
            json.loads(f["data"])["exported_from"][0]["evaluation"] for f in settings_files
        } == {item["id"], item["id"] + "-other"}
    finally:
        app.close()
