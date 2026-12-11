"""Rules Apply changes selected fall rules in actual saved-outcome scoring."""

from test_results_server import SET, _handshake
from test_results_server import client as _results_client
from test_results_server import tree as _results_tree

client = _results_client
tree = _results_tree


def test_apply_fall_rule_recomputes_every_run_and_keeps_threshold_provenance(client):
    clip = client.json("/api/sets")[0]["clips"][0]
    payload = {
        "clip": clip,
        "scenario": _handshake(),
        "thresholds": {
            "thresholds_version": 1,
            "fall_rule": "custom",
            "values": {
                "fall.custom.pelvis_z_m": {
                    "value": 5,
                    "basis": "guess",
                    "source": "synthetic regression",
                },
                "fall.custom.min_duration_s": 0.001,
            },
        },
    }
    status, body = client.post(f"/sets/{SET}/api/apply", payload)
    assert status == 200, body
    assert body["evaluations"]
    for unit in body["evaluations"]:
        assert unit["thresholds"]["fall_rule"] == "custom"
        for record in unit.get(
            "records", [r for r in body["reports"] if r["variant"] == unit["column"]]
        ):
            for physics in record["result"].get("physics_ib", {}).values():
                assert physics["fall"]["rule_selected"]["rule"] == "custom"
                assert physics["fall"]["first_fall_time_s"] == 0
                entry = physics["thresholds"]["fall.custom.pelvis_z_m"]
                assert entry["origin"]["kind"] == "user"
                assert entry["basis_source"] == "synthetic regression"
    bad = {**payload, "thresholds": {"fall_rule": "custom"}}
    status, error = client.post(f"/sets/{SET}/api/apply", bad)
    assert status == 400, error
    assert "custom" in error["error"]
