"""Second-resolution legacy timestamps must not make catalogue order depend on hashes."""

import os

import yaml
from evaluation_fixtures import write_trial

from interactionbench.evaluation import artifacts, evaluate, list_evaluations
from interactionbench.execution import run_attempt


def test_equal_completion_times_choose_the_later_record_not_the_first_folder(tmp_path, monkeypatch):
    paths = write_trial(tmp_path)
    config = yaml.safe_load(paths["config"].read_text())
    config["options"].update(plots=False, frames=False)
    paths["config"].write_text(yaml.safe_dump(config))
    outcome, execution = run_attempt(paths["setup"], "ordering")
    assert execution["status"] == "completed"
    monkeypatch.setattr(artifacts, "now", lambda: "2026-01-01T00:00:00+00:00")
    older = evaluate(outcome, paths["config"])
    assert older.status == "completed", older.reason
    config["options"]["theta_m_s"] = 0.7
    paths["config"].write_text(yaml.safe_dump(config))
    newer = evaluate(outcome, paths["config"])
    assert newer.status == "completed", newer.reason
    assert newer.evaluation_id != older.evaluation_id
    # Force the hash-like folder ordering to disagree with publication order.
    first = older.directory.with_name(config["name"] + "-" + "0" * 16)
    last = newer.directory.with_name(config["name"] + "-" + "f" * 16)
    older.directory.rename(first)
    newer.directory.rename(last)
    os.utime(first / "evaluation.json", ns=(1_000_000_000, 1_000_000_000))
    os.utime(last / "evaluation.json", ns=(2_000_000_000, 2_000_000_000))
    assert [item["evaluation_id"] for item in list_evaluations(outcome)] == [
        newer.evaluation_id,
        older.evaluation_id,
    ]

    from test_results_server import Client

    from interactionbench.evaluation.server import ResultsApp

    client = Client(ResultsApp([paths["runs"]], state=tmp_path / "state", web_viewer=None))
    try:
        snapshot = client.json(f"/sets/{config['name']}/api/snapshot")
        assert {unit["evaluation_id"] for unit in snapshot["data"]["evaluations"]} == {
            newer.evaluation_id
        }
    finally:
        client.close()
