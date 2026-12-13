"""Physics interaction criteria use observed positions and the fixed reference normalization."""

import dataclasses

import numpy as np
from test_share_window_rule import share_scenario

from evalkit import ib_physics
from evalkit.robot_config import find_robot_config
from evalkit.scenarios.scenario import load_scenario
from evalkit.synthetic import make_clip


def test_fallen_pose_success_uses_the_reference_ratio_without_estimating_pose_height(monkeypatch):
    clip = make_clip(T=12, contact_frames=(0, 12))
    rotation = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])
    fallen = dataclasses.replace(
        clip, pos_r1=clip.pos_r1 @ rotation.T, pos_r2=clip.pos_r2 @ rotation.T
    )

    def forbidden_height(*args, **kwargs):
        raise AssertionError("Physics success must not estimate height from the fallen pose")

    monkeypatch.setattr("evalkit.runner.estimate_height", forbidden_height)
    block = ib_physics.interaction_block(
        clip,
        fallen,
        {"first_fall_time_s": 0.0},
        {"scenario": {"windows": [[0, 12]]}},
        load_scenario("handshake"),
        find_robot_config("synthetic_g1"),
        ratio=1.0,
    )
    result = block["success"]["physics"]
    assert result["status"] == "available"
    assert result["results"]["distance_std"]["success"] is True
    assert result["results"]["distance_std"]["n_window_frames"] == 12
    assert result["height_ratio_robot_over_human"] == 1.0
    assert block["success"]["mark"]


def test_partial_physics_window_has_no_full_verdict_or_smaller_share_denominator():
    observed = make_clip(T=8, contact_frames=(0, 8))
    block = ib_physics.interaction_block(
        observed,
        observed,
        {"first_fall_time_s": None},
        {"scenario": {"windows": [[0, 12]]}},
        share_scenario(0.7),
        find_robot_config("synthetic_g1"),
        ratio=1.0,
        n_total=12,
    )
    result = block["success"]["physics"]
    assert result["status"] == "partial"
    assert result["window_frames"] == 12
    assert result["window_frames_observed"] == 8
    assert result["window_frames_not_observed"] == 4
    share = result["results"]["distance_share"]
    assert share["success"] is None
    assert share["n_window_frames"] == 12
    assert share["required_window_frames"] == 9
    assert share["n_frames_under_threshold"] == 8
    assert result["observed_results"]["distance_share"]["n_window_frames"] == 8
    assert len(block["series_cm"]["physics"]) == 8  # no unobserved samples invented


def test_empty_human_window_does_not_claim_physics_success():
    clip = make_clip(T=12, contact_frames=(0, 12))
    block = ib_physics.interaction_block(
        clip,
        clip,
        {"first_fall_time_s": None},
        {"scenario": {"windows": []}},
        load_scenario("handshake"),
        find_robot_config("synthetic_g1"),
        ratio=1.0,
    )
    assert block["success"]["physics"]["status"] == "not_available"
    assert block["success"]["physics"]["results"] == {}
    assert "empty" in block["success"]["physics"]["reason"]


def test_copying_an_unchanged_scenario_does_not_relabel_its_physics_measurements():
    clip = make_clip(T=12, contact_frames=(0, 12))
    scenario = load_scenario("handshake")
    copied = dataclasses.replace(scenario, origin={"success.dist_m": {"kind": "user"}})
    results = [
        ib_physics.interaction_block(
            clip,
            clip,
            {"first_fall_time_s": None},
            {"scenario": {"windows": [[0, 12]]}},
            s,
            find_robot_config("synthetic_g1"),
            ratio=1.0,
        )["success"]["physics"]
        for s in (scenario, copied)
    ]
    assert results[0] == results[1]
    assert results[0]["results"]["distance_std"]["threshold_label"] == "distance < 0.3 m"
