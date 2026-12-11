"""Rules Apply changes selected fall rules in actual saved-outcome scoring."""

from test_evaluation_rates import _live, needs_node
from test_results_server import SET, _handshake
from test_results_server import client as _results_client
from test_results_server import tree as _results_tree

client = _results_client
tree = _results_tree


@needs_node
def test_rules_card_reads_the_applied_fall_and_reset_reads_the_original(client, tmp_path):
    result = _live(
        client,
        SET,
        [
            {"hash": "#rules"},
            {"button": "5"},
            {"button": "My own rule"},
            {"input": "Pelvis height (m)", "value": "5"},
            {"input": "Minimum time below it (s)", "value": "0.001"},
            {"button": "Apply to clip", "enabled": True},
            {"button": "Reset to the evaluated results"},
        ],
        tmp_path,
    )
    applied, reset = result["snaps"][-2:]
    assert "Every evaluation of the clip was computed again" in applied["text"]
    assert "first fall 0 s by rule custom (your rule)" in applied["text"]
    assert "The numbers on this page were made with the rule you picked." in applied["text"]
    assert "The numbers on this page were made with a different rule." not in applied["text"]
    assert "by rule A" in reset["text"]
    assert "by rule custom" not in reset["text"]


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
