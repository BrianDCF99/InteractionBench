"""Set-scoped type refresh and persistence retain actual evaluated clip membership."""

from test_results_server import SET
from test_results_server import client as _results_client
from test_results_server import tree as _results_tree

client = _results_client
tree = _results_tree


def test_refresh_and_saving_a_type_keep_the_sets_real_source_clips(client):
    clips = next(s["clips"] for s in client.json("/api/sets") if s["name"] == SET)
    url = f"/sets/{SET}/api/types"
    types = client.json(url)["types"]
    handshake = next(t for t in types if t["id"] == "handshake")
    expected = [{"clip": c, "source": "InteractionBench outcomes"} for c in clips]
    assert handshake["clips"] == expected
    assert all(not t["clips"] for t in types if t["id"] != "handshake")
    status, saved = client.post(url, {"name": "My handshake", "based_on": "handshake"})
    assert status == 200
    assert next(t for t in saved["types"] if t["id"] == "handshake")["clips"] == expected
    again = client.json(url)["types"]
    assert next(t for t in again if t["id"] == "my_handshake")["based_on"] == "handshake"
    assert next(t for t in again if t["id"] == "handshake")["clips"] == expected


def test_a_kept_custom_scenario_can_be_copied_and_reopened(tmp_path):
    import yaml
    from evaluation_fixtures import write_trial
    from test_results_server import Client

    from evalkit.resources import SCENARIOS_DIR
    from interactionbench.evaluation import evaluate
    from interactionbench.evaluation.server import ResultsApp
    from interactionbench.execution import run_attempt

    paths = write_trial(tmp_path)
    document = yaml.safe_load((SCENARIOS_DIR / "handshake.yaml").read_text())
    document["name"] = "custom_handshake"
    scenario = tmp_path / "custom.yaml"
    scenario.write_text(yaml.safe_dump(document))
    config = yaml.safe_load(paths["config"].read_text())
    config["scenario"] = str(scenario)
    config["options"].update(plots=False, frames=False)
    paths["config"].write_text(yaml.safe_dump(config))
    outcome, _ = run_attempt(paths["setup"], "custom")
    result = evaluate(outcome, paths["config"])
    assert result.status == "completed", result.reason
    state = tmp_path / "state"
    served = Client(ResultsApp([paths["runs"]], state=state, web_viewer=None))
    url = f"/sets/{config['name']}/api/types"
    try:
        status, body = served.post(url, {"name": "Custom copy", "based_on": "custom_handshake"})
        assert status == 200, body
        copy = next(t for t in body["types"] if t["id"] == "custom_copy")
        assert copy["based_on"] == "custom_handshake"
        assert yaml.safe_load(copy["scenario"])["success"] == document["success"]
    finally:
        served.close()
    reopened = Client(ResultsApp([paths["runs"]], state=state, web_viewer=None))
    try:
        copy = next(t for t in reopened.json(url)["types"] if t["id"] == "custom_copy")
        assert yaml.safe_load(copy["scenario"])["name"] == "custom_copy"
        original = next(t for t in reopened.json(url)["types"] if t["id"] == "custom_handshake")
        assert original["clips"] == [
            {"clip": config["clip"], "source": "InteractionBench outcomes"}
        ]
    finally:
        reopened.close()
