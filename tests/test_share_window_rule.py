"""A share rule counts qualifying frames across the human window, not consecutive runs."""

from importlib.resources import files

import numpy as np
import pytest
import yaml

from evalkit.scenarios.scenario import PairSeries, evaluate_success, scenario_from_dict
from evalkit.scenarios.windows import distance_share_success


def share_scenario(share=0.7):
    document = yaml.safe_load(files("evalkit").joinpath("scenarios/handshake.yaml").read_text())
    document["success"] = {
        "type": "distance_share",
        "dist_m": 0.3,
        "share_of_window": share,
        "pairs": "any",
        "agents": "any",
    }
    return scenario_from_dict(document)


def test_scattered_qualifying_frames_count_towards_the_window_share():
    distances = np.array([0.1, 0.1, 0.4, 0.1, 0.1, 0.4, 0.1, 0.1, 0.4, 0.1])
    series = [PairSeries(1, "right_wrist", "right_wrist", distances)]
    result = evaluate_success(share_scenario(), series, np.ones(10, dtype=bool))
    assert result["success"] is True
    assert result["n_frames_under_threshold"] == 7
    assert result["n_window_frames"] == 10
    assert result["required_window_frames"] == 7
    assert result["longest_run_frames"] == 2
    assert result["share_of_window"] == 0.7


def test_exact_decimal_fraction_and_missing_frames_keep_the_full_window_denominator():
    distances = np.full(54, np.nan)
    distances[:8] = 0.1  # frame zero lies outside the window and must not count
    mask = np.zeros(54, dtype=bool)
    mask[1:51] = True
    result = evaluate_success(
        share_scenario(0.14), [PairSeries(1, "right_wrist", "right_wrist", distances)], mask
    )
    assert result["success"] is True
    assert result["required_window_frames"] == 7  # ceil(float(.14) * 50) would incorrectly be 8
    assert result["n_window_frames"] == 50
    assert result["n_frames_under_threshold"] == 7
    assert result["observed_window_share"] == 0.14
    distances[7] = 0.3  # equal to the distance threshold does not qualify
    result = evaluate_success(
        share_scenario(0.14), [PairSeries(1, "right_wrist", "right_wrist", distances)], mask
    )
    assert result["success"] is False
    assert result["n_frames_under_threshold"] == 6


@pytest.mark.parametrize(
    ("pairs", "agents", "count", "success"),
    [
        ("any", "any", 4, True),
        ("any", "all", 2, False),
        ("all", "any", 3, True),
        ("all", "all", 0, False),
    ],
)
def test_pair_and_agent_quantifiers_are_applied_per_frame(pairs, agents, count, success):
    a = np.array([[0.1, 0.1, 0.5, 0.5], [0.5, 0.1, 0.1, 0.5]])
    b = np.array([[0.5, 0.1, 0.1, 0.1], [0.5, 0.5, 0.1, 0.1]])
    result = distance_share_success([a, b], np.ones(4, bool), 0.3, 0.75, pairs, agents)
    assert result["success"] is success
    assert result["n_frames_under_threshold"] == count


def test_an_empty_window_never_succeeds():
    result = distance_share_success([np.full((1, 5), 0.1)], np.zeros(5, bool), 0.3, 0.8)
    assert result["success"] is False
    assert result["n_window_frames"] == 0
    assert result["observed_window_share"] is None
    assert result["closest_gap_m"] is None


@pytest.mark.parametrize("share", [0, -0.1, 1.01, True, "0.8", None, float("nan"), float("inf")])
def test_scenario_rejects_invalid_shares(share):
    with pytest.raises(ValueError, match="share_of_window"):
        share_scenario(share)


def test_share_rule_reaches_the_report_and_selected_task_success(tmp_path):
    from evalkit.report import _success_cell, run_report, write_json
    from evalkit.robot_config import find_robot_config
    from evalkit.selection import headline
    from evalkit.synthetic import make_clip

    clip = make_clip(T=30, contact_frames=(5, 25))
    records = run_report([clip], share_scenario(), find_robot_config("synthetic_g1"))
    result = records[0].result
    success = result["in_window"]["success"]["distance_share"]
    assert success["success"] is True
    assert success["n_window_frames"] == 20
    assert success["required_window_frames"] == 14
    assert success["n_frames_under_threshold"] == 20
    assert result["meta"]["thresholds"]["success.share_of_window"]["value"] == 0.7
    assert "distance-share" in _success_cell(result)
    assert headline("task_success", result)[0][1] == 1
    write_json(tmp_path / "report.json", records)
    assert (tmp_path / "report.json").is_file()
