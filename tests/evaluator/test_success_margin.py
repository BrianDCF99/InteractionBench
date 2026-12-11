"""The hand-gap measurement point recorded and printed, and the success yes/no reported with its
margin ("at default threshold X; closest gap, window
frames under the threshold, margin"). Information added beside the flags: no threshold and no
success logic changes (the boundary cases below pin that).
Hug cases: a partner torso 0.6 m away (must fail), just under and just over 0.45 m.
"""

import dataclasses

import numpy as np
import pytest
from evaluator_paths import PKG
from test_adapters import CFG as MINI_CFG
from test_ib_physics import kin_result, setup  # noqa: F401  (fixture)

from evalkit import ib_physics as IP
from evalkit.keypoints import hand_point
from evalkit.report import _closeness_text, _point, _success_cell, comparison_tables, run_report
from evalkit.robot_config import load_robot_config
from evalkit.runner import run_clip
from evalkit.scenarios.scenario import load_scenario
from evalkit.scenarios.windows import handshake_success, hug_success
from evalkit.synthetic import HUMAN_R_WRIST, ROBOT_LINKS, make_clip

CFG = load_robot_config(PKG / "configs" / "robots" / "synthetic.yaml")
MASK = np.zeros(60, bool)
MASK[10:50] = True


def wrist_d(d_in_window, T=60, far=1.2):
    """(agents=2, wrists=2, T) distances to the partner torso: `far` everywhere, `d_in_window` for
    one wrist of agent 1 inside the window."""
    a = np.full((2, 2, T), far)
    a[0, 0, 10:50] = d_in_window
    return a


# ------------------------------------------------------------------------------------------------
# hug: function level
@pytest.mark.parametrize(
    "d, success, n_under, margin_cm",
    [
        (0.60, False, 0, -15.0),  # the partner's torso 0.6 m away: fails, 15 cm outside
        (0.449, True, 40, +0.1),  # just under 0.45 m: succeeds, 0.1 cm inside
        (0.45, False, 0, 0.0),  # exactly 0.45 m is not under it (strict <, as before)
        (0.451, False, 0, -0.1),
    ],
)  # just over: fails, 0.1 cm outside
def test_hug_success_boundary_and_margin(d, success, n_under, margin_cm):
    r = hug_success(wrist_d(d), MASK, 0.45, 3)
    assert r["success"] is success and r["longest_run_frames"] == (40 if success else 0)
    assert (
        r["closest_gap_m"] == pytest.approx(d)
        and r["n_frames_under_threshold"] == n_under
        and r["n_window_frames"] == 40
    )
    assert 100 * r["margin_m"] == pytest.approx(margin_cm, abs=1e-9)
    assert r["threshold_label"] == "at default threshold 0.45 m" and r["dist_m"] == 0.45


def test_hug_two_frames_under_is_not_enough_but_the_margin_still_shows_it():
    a = np.full((2, 2, 60), 1.2)
    a[0, 0, 20:22] = 0.449
    r = hug_success(a, MASK, 0.45, 3)
    assert (
        r["success"] is False
        and r["n_frames_under_threshold"] == 2
        and r["longest_run_frames"] == 2
        and 100 * r["margin_m"] == pytest.approx(0.1)
    )


def test_hug_closest_gap_counts_only_the_window():
    a = wrist_d(0.60)
    a[0, 0, 0:5] = 0.2  # close, but before the window
    r = hug_success(a, MASK, 0.45, 3)
    assert (
        r["closest_gap_m"] == pytest.approx(0.60)
        and r["n_frames_under_threshold"] == 0
        and r["success"] is False
    )


def test_hug_flags_are_what_they_were_with_both_wrists_or_agents_required():
    a = wrist_d(0.40)  # only one wrist of one agent is near
    assert hug_success(a, MASK, 0.45, 3)["success"] is True
    assert hug_success(a, MASK, 0.45, 3, wrists="both")["success"] is False
    assert hug_success(a, MASK, 0.45, 3, agents="both")["success"] is False
    assert (
        hug_success(a, MASK, 0.45, 3, wrists="both")["n_frames_under_threshold"] == 0
    )  # counts frames that meet the per-frame criterion


# ------------------------------------------------------------------------------------------------
# handshake: function level
@pytest.mark.parametrize(
    "d, frames, success, n_under, margin_cm",
    [
        (0.299, 12, True, 12, +0.1),
        (0.30, 12, False, 0, 0.0),
        (0.301, 12, False, 0, -0.1),
        (0.25, 9, False, 9, +5.0),
    ],
)  # 9 frames: under but < 10 frames
def test_handshake_success_boundary_and_margin(d, frames, success, n_under, margin_cm):
    series = np.full(60, 1.0)
    series[20 : 20 + frames] = d
    r = handshake_success(series, np.ones(60, bool))
    assert (
        r["success"] is success
        and r["n_frames_under_threshold"] == n_under
        and r["closest_gap_m"] == pytest.approx(d)
    )
    assert (
        100 * r["margin_m"] == pytest.approx(margin_cm, abs=1e-9)
        and r["threshold_label"] == "at default threshold 0.3 m"
        and r["n_window_frames"] == 60
    )


def test_success_keeps_every_key_it_had():
    r = handshake_success(np.full(20, 0.1), np.ones(20, bool))
    assert {
        "success",
        "longest_run_frames",
        "n_qualifying_runs",
        "qualifying_runs",
        "std_of",
        "dist_m",
        "min_frames",
        "max_std_m",
        "std_criterion_can_fail",
    } <= set(r)
    assert {"success", "longest_run_frames", "dist_m", "min_frames", "wrists", "agents"} <= set(
        hug_success(wrist_d(0.4), MASK)
    )
    assert (
        handshake_success(np.full(20, np.nan), np.ones(20, bool))["closest_gap_m"] is None
        and handshake_success(np.full(20, np.nan), np.ones(20, bool))["margin_m"] is None
    )


# ------------------------------------------------------------------------------------------------
# hug: through the whole pipeline
def hug_clip(d, hug_far=1.2):
    """Robot 1's right wrist is d metres from the face of robot 2's torso box (window frames
    10..49); the human's wrist is 0.05 m from it."""
    c = make_clip(T=60, contact_frames=(0, 0), far=hug_far)
    w = ROBOT_LINKS.index("right_wrist")
    pr1, ph1 = c.pos_r1.copy(), c.pos_h1.copy()
    pr1[10:50, w] = (0.5 - d, 0.0, 1.125)
    ph1[10:50, HUMAN_R_WRIST] = (0.45, 0.0, 1.125)
    return dataclasses.replace(c, pos_r1=pr1, pos_h1=ph1)


def hug_result(d):
    return run_clip(
        hug_clip(d), load_scenario("hug"), CFG, height_ratio=1.0, height_ratio_source="fixed: test"
    )


@pytest.mark.parametrize(
    "d, success, n_under, margin_cm",
    [(0.60, False, 0, -15.0), (0.449, True, 40, +0.1), (0.451, False, 0, -0.1)],
)
def test_a_hug_fixture_through_run_clip(d, success, n_under, margin_cm):
    res = hug_result(d)
    assert res["scenario"]["windows"] == [[10, 50]]
    s = res["in_window"]["success"]["box_surface"]
    assert (
        s["success"] is success
        and s["closest_gap_m"] == pytest.approx(d, abs=1e-9)
        and s["n_frames_under_threshold"] == n_under
        and s["n_window_frames"] == 40
    )
    assert (
        100 * s["margin_m"] == pytest.approx(margin_cm, abs=1e-6)
        and s["threshold_label"] == "at default threshold 0.45 m"
    )
    assert res["in_window"]["success"]["torso_center"]["success"] in (True, False)


def test_the_partner_torso_0_6_m_away_fails_the_hug_and_the_report_says_by_how_much():
    res = hug_result(0.60)
    assert res["in_window"]["success"]["box_surface"]["success"] is False
    cell = _success_cell(res)
    assert (
        "surface no" in cell
        and "at default threshold 0.45 m; closest 60.00 cm, 0 of 40 window frames under, margin -15.00 cm"  # noqa: E501 (retained literal/expectation)
        in cell
    )


# ------------------------------------------------------------------------------------------------
# the measurement point
def test_hand_point_names_the_point_for_each_configuration():
    assert (
        hand_point(CFG)["short"] == "wrist origin"
        and hand_point(CFG)["point"] == "wrist link origin"
        and hand_point(CFG)["offset_m"] == {}
    )
    palm = dataclasses.replace(
        CFG, keypoints={**CFG.keypoints, "left_wrist": "left_palm", "right_wrist": "right_palm"}
    )
    assert (
        hand_point(palm)["short"] == "palm point"
        and hand_point(palm)["links"]["right_wrist"] == "right_palm"
    )
    offs = dataclasses.replace(CFG, hand_offset_m={"right_wrist": (0.08, 0.0, 0.0)})
    assert hand_point(offs)["short"] == "palm point" and hand_point(offs)["offset_m"] == {
        "right_wrist": [0.08, 0.0, 0.0]
    }
    body = dataclasses.replace(
        CFG,
        keypoints={
            **CFG.keypoints,
            "left_wrist": "left_rubber_hand",
            "right_wrist": "right_rubber_hand",
        },
    )
    assert hand_point(body)["short"] == "hand body origin"
    assert "SMPL wrist joint" in hand_point(CFG)["human"]


def test_the_point_is_recorded_in_the_result_and_the_default_numbers_are_unchanged():
    res = hug_result(0.60)
    assert res["meta"]["hand_gap_point"]["short"] == "wrist origin" and res["meta"][
        "hand_gap_point"
    ]["links"] == {"left_wrist": "left_wrist", "right_wrist": "right_wrist"}
    assert (
        res["in_window"]["hand_gap"]["measurement_point"] == "wrist origin"
        and res["in_window"]["hand_gap_torso_center"]["measurement_point"] == "wrist origin"
    )
    g = res["in_window"]["hand_gap"]["in_window"]
    assert (
        g["n_frames"] == 40
        and g["robot_mean_m"] == pytest.approx(0.60, abs=1e-9)
        and g["robot_max_m"] == pytest.approx(0.60, abs=1e-9)
    )  # the numbers as before


def test_the_point_is_in_the_table_headers_and_the_success_cell():
    runs = run_report([hug_clip(0.60)], load_scenario("hug"), CFG, height_ratio=1.0)
    text = comparison_tables(runs)
    assert "[wrist origin]" in text and "at default threshold 0.45 m; closest 60.00 cm" in text
    assert _point(runs) == "wrist origin"

    def fake(s):
        return type("R", (), {"result": {"meta": {"hand_gap_point": {"short": s}}}})()

    assert (
        _point([fake("palm point"), fake("palm point")]) == "palm point"
        and _point([fake("palm point"), fake("wrist origin")]) == "mixed"
    )


def test_an_older_report_without_the_new_fields_still_prints_and_says_the_point_is_not_recorded():
    res = hug_result(0.60)
    for v in res["in_window"]["success"].values():
        if isinstance(v, dict):
            for k in (
                "closest_gap_m",
                "n_window_frames",
                "n_frames_under_threshold",
                "margin_m",
                "margin_note",
                "threshold_label",
            ):
                v.pop(k, None)
    assert (
        _success_cell(res) == "surface no, centre no" and _closeness_text({"success": False}) == ""
    )
    old = dataclasses.replace(
        run_report([hug_clip(0.60)], load_scenario("hug"), CFG, height_ratio=1.0)[0],
        result={**res, "meta": {k: v for k, v in res["meta"].items() if k != "hand_gap_point"}},
    )
    assert _point([old]) == "point not recorded"


def test_the_physics_block_records_and_prints_the_point(setup):  # noqa: F811
    b = IP.physics_block(
        setup.ref, setup.out, setup.xml, MINI_CFG, load_scenario("handshake"), kin_result()
    )
    g = b["interaction"]["hand_gap_cm"]
    assert g["measurement_point"] == "wrist origin" and g["measurement_point_detail"]["links"] == {
        "left_wrist": "left_wrist_yaw_link",
        "right_wrist": "right_wrist_yaw_link",
    }
    assert (
        g["kinematic_reference_window_mean"] is not None
    )  # the values are still there, beside the point
