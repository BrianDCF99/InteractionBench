"""The web page renders YAML and the sentence in JS (evalkit/web/builder_core.js) from the same
builder_spec.json as Python.
These tests run the JS under node and require byte-identical output, so the preview cannot drift
from `evalkit new-scenario`."""

import itertools
import json
import shutil
import subprocess

import pytest
from evaluator_paths import PKG as ROOT_PKG

from evalkit.scenarios.builder import scenario_yaml, sentence

CORE = ROOT_PKG / "web" / "builder_core.js"
SPEC = ROOT_PKG / "scenarios" / "builder_spec.json"
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")


def cases():
    out = []
    for inter, pair, agents, pairs, n in itertools.product(
        ["hug", "handshake", "reach", "dance", "custom"],
        ["right_wrist_to_right_wrist", "either_wrist", "wrist_to_partner_torso"],
        ["any", "all"],
        ["any", "all"],
        [1, 7],
    ):
        c = {
            "name": "x_" + inter,
            "interaction": inter,
            "contact_pair": pair,
            "trigger_cm": 32.5,
            "trigger_min_frames": n,
            "forbidden_pairs": ["either_wrist"] if n == 7 else [],
        }
        if inter == "reach":
            c["forbidden_cm"] = 17.5
        else:
            c["success"] = {"cm": 22.5, "min_frames": n * 3, "pairs": pairs, "agents": agents}
        out.append(c)
        if inter != "reach":
            out.append({**c, "success": None})
    return out


def run_js(cs):
    script = (
        "const B=require(process.argv[1]);const "
        "spec=JSON.parse(require('fs').readFileSync(process.argv[2]));"
        "const cs=JSON.parse(require('fs').readFileSync(0));"
        "console.log(JSON.stringify(cs.map(c=>B.build(spec,c))));"
    )
    p = subprocess.run(
        ["node", "-e", script, str(CORE), str(SPEC)],
        input=json.dumps(cs),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert p.returncode == 0, p.stderr
    return json.loads(p.stdout)


def test_js_and_python_produce_identical_yaml_and_sentence():
    cs = cases()
    assert len(cs) > 100
    for c, r in zip(cs, run_js(cs), strict=False):
        assert r["ok"], (c, r["errors"])
        assert r["yaml"] == scenario_yaml(c), c
        assert r["sentence"] == sentence(c), c


def test_js_refuses_what_python_refuses():
    bad = [
        {"name": "Bad Name", "interaction": "hug", "trigger_cm": 30, "trigger_min_frames": 5},
        {"name": "a", "interaction": "wave", "trigger_cm": 30, "trigger_min_frames": 5},
        {"name": "a", "interaction": "hug", "trigger_cm": 0, "trigger_min_frames": 5},
        {"name": "a", "interaction": "hug", "trigger_cm": 30, "trigger_min_frames": 2.5},
        {
            "name": "a",
            "interaction": "hug",
            "trigger_cm": 30,
            "trigger_min_frames": 5,
            "success": {"cm": 20, "min_frames": 5, "agents": "both"},
        },
        {
            "name": "a",
            "interaction": "reach",
            "trigger_cm": 30,
            "trigger_min_frames": 5,
            "forbidden_cm": 20,
            "success": {"cm": 20, "min_frames": 5},
        },
        {
            "name": "a",
            "interaction": "hug",
            "trigger_cm": 30,
            "trigger_min_frames": 5,
            "forbidden_pairs": ["knee"],
        },
    ]
    for c, r in zip(bad, run_js(bad), strict=False):
        assert not r["ok"] and r["errors"], c
        with pytest.raises(ValueError):
            scenario_yaml(c)
