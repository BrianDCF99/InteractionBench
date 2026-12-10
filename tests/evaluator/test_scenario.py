import dataclasses

import numpy as np
import pytest
import yaml
from evaluator_paths import PKG as ROOT_PKG

from evalkit.keypoints import human_keypoints, robot_keypoints
from evalkit.metrics.counts import confusion_counts, prf
from evalkit.metrics.kinematic import inter_robot_penetration
from evalkit.robot_config import load_robot_config
from evalkit.scenarios.scenario import (
    analyze_human,
    contact_link_pairs,
    evaluate_reach,
    evaluate_success,
    load_scenario,
    pair_distance_series,
    scenario_from_dict,
)
from evalkit.synthetic import ROBOT_LINKS, make_clip

CFG = load_robot_config(ROOT_PKG / "configs" / "robots" / "synthetic.yaml")


def kps(clip):
    h = (human_keypoints(clip.pos_h1), human_keypoints(clip.pos_h2))
    r = (
        robot_keypoints(clip.pos_r1, clip.link_names, CFG.keypoints),
        robot_keypoints(clip.pos_r2, clip.link_names, CFG.keypoints),
    )
    return h, r


def test_all_builtin_scenarios_load_with_consistent_scope():
    for name in ("handshake", "hug", "reach", "dance"):
        s = load_scenario(name)
        assert s.name == name and s.metrics_in_scope("whole_clip")
    hs, hug = load_scenario("handshake"), load_scenario("hug")
    assert {"foot_skating", "foot_floor_penetration", "jerk"} <= set(
        hs.metrics_in_scope("whole_clip")
    )
    assert {"hand_gap", "success"} <= set(hs.metrics_in_scope("in_window"))
    assert "wrist_in_torso" in hug.metrics_in_scope("in_window")
    assert "wrist_in_torso" not in hug.metrics_in_scope("whole_clip")
    assert "f1_whole_clip" in hs.metrics_in_scope(
        "whole_clip"
    ) and "f1_in_window" in hs.metrics_in_scope("in_window")
    assert load_scenario("reach").metrics_in_scope("in_window") == ()
    assert not load_scenario("dance").tuned and not load_scenario("reach").contact_pairs


def test_scenario_validation_errors():
    base = yaml.safe_load((ROOT_PKG / "scenarios/handshake.yaml").read_text())
    for edit, match in [
        (lambda d: d["success"].update(type="wave"), "success.type"),
        (lambda d: d["metric_scope"]["in_window"].append("magic"), "unknown metrics"),
        (lambda d: d["contact_pairs"].append({"a": "nose", "b": "torso"}), "bad pair"),
        (lambda d: d["phases"].update(hold_trim_frac=0.5), "hold_trim_frac"),
        (lambda d: d["trigger"].update(k_frames=0), "k_frames"),
    ]:
        d = yaml.safe_load(yaml.safe_dump(base))
        edit(d)
        with pytest.raises(ValueError, match=match):
            scenario_from_dict(d)


def test_handshake_windows_and_phases_from_human_data():
    clip = make_clip(T=120, contact_frames=(40, 80), near=0.1, far=1.2)
    (h1, h2), _ = kps(clip)
    a = analyze_human(load_scenario("handshake"), h1, h2)
    assert a.windows == [(40, 80)]
    assert a.phases == [
        {"approach": (0, 40), "contact": (40, 48), "hold": (48, 72), "release": (72, 80)}
    ]
    np.testing.assert_allclose(
        a.d_contact, np.where((np.arange(120) >= 40) & (np.arange(120) < 80), 0.1, 1.2)
    )
    assert a.mask.sum() == 40


def test_params_are_recorded_in_the_output():
    clip = make_clip()
    (h1, h2), _ = kps(clip)
    out = analyze_human(load_scenario("handshake"), h1, h2).to_dict()
    for key in (
        "tau_m",
        "k_frames",
        "k_end_frames",
        "margin_m",
        "hysteresis",
        "hold_trim_frac",
        "scenario",
    ):
        assert key in out
    assert (
        out["tau_m"],
        out["k_frames"],
        out["margin_m"],
        out["hysteresis"],
        out["hold_trim_frac"],
    ) == (0.35, 5, 0.05, True, 0.2)
    assert out["windows"] == [[40, 80]] and out["n_window_frames"] == 40


def test_no_contact_clip_fires_no_trigger():
    clip = make_clip(contact_frames=(0, 0))
    (h1, h2), _ = kps(clip)
    for name in ("handshake", "hug", "dance"):
        assert analyze_human(load_scenario(name), h1, h2).windows == []


def test_two_touches_give_two_windows_end_to_end():
    clip = make_clip(T=200, contact_frames=(20, 60))
    pos1, pos2 = clip.pos_h1.copy(), clip.pos_h2.copy()
    pos1[100:150, 21, 0], pos2[100:150, 21, 0] = -0.05, 0.05  # second touch at 100..150
    clip = dataclasses.replace(clip, pos_h1=pos1, pos_h2=pos2)
    (h1, h2), _ = kps(clip)
    assert analyze_human(load_scenario("handshake"), h1, h2).windows == [(20, 60), (100, 150)]


def test_dance_is_flagged_untuned():
    clip = make_clip()
    (h1, h2), _ = kps(clip)
    a = analyze_human(load_scenario("dance"), h1, h2)
    assert a.params["tuned"] is False and "untuned" in a.warnings[0]


def test_handshake_robot_success_true_and_false():
    scn = load_scenario("handshake")
    clip = make_clip(T=120, contact_frames=(40, 80))
    (h1, h2), (r1, r2) = kps(clip)
    a = analyze_human(scn, h1, h2)
    s = evaluate_success(
        scn, pair_distance_series(scn.contact_pairs, r1, r2, scn.torso_depth_m), a.mask
    )
    assert s["success"] and s["longest_run_frames"] == 40
    never = make_clip(
        T=120, contact_frames=(40, 80), robot_gap=(1.2, 1.2, (0, 0))
    )  # robot never reaches
    _, (r1, r2) = kps(never)
    s = evaluate_success(
        scn, pair_distance_series(scn.contact_pairs, r1, r2, scn.torso_depth_m), a.mask
    )
    assert not s["success"] and s["longest_run_frames"] == 0
    brief = make_clip(T=120, contact_frames=(40, 80), robot_gap=(0.1, 1.2, (50, 59)))  # 9 frames
    _, (r1, r2) = kps(brief)
    s = evaluate_success(
        scn, pair_distance_series(scn.contact_pairs, r1, r2, scn.torso_depth_m), a.mask
    )
    assert not s["success"] and s["longest_run_frames"] == 9


def hug_keypoints(T=100, hug_frames=(30, 70)):
    """Agent 1's right wrist enters agent 2's torso box (x in [0.5, 0.7]) during hug_frames."""
    clip = make_clip(T=T, contact_frames=(0, 0))
    h1, h2 = human_keypoints(clip.pos_h1), human_keypoints(clip.pos_h2)
    w = h1["right_wrist"].copy()
    w[:, 0], w[:, 1], w[:, 2] = -0.6, 0.0, 1.125
    w[hug_frames[0] : hug_frames[1], 0] = 0.4  # 0.1 m from the box surface (x = 0.5)
    h1["right_wrist"] = w
    return h1, h2


def test_hug_windows_from_wrist_to_torso_box():
    h1, h2 = hug_keypoints()
    scn = load_scenario("hug")
    a = analyze_human(scn, h1, h2)
    assert a.windows == [(30, 70)]
    assert len(a.series) == 4  # two wrists x both directions
    np.testing.assert_allclose(a.d_contact[40], 0.1, atol=1e-9)
    assert a.d_contact[10] > 1.0


def test_hug_success_any_vs_both_end_to_end():
    h1, h2 = hug_keypoints()
    scn = load_scenario("hug")
    a = analyze_human(scn, h1, h2)
    series = pair_distance_series(scn.contact_pairs, h1, h2, scn.torso_depth_m)
    assert evaluate_success(scn, series, a.mask)["success"]
    both = dataclasses.replace(scn, success={**scn.success, "wrists": "both"})
    assert not evaluate_success(both, series, a.mask)["success"]  # left wrist never within 0.45 m


def test_torso_depth_scale_changes_distance():
    h1, h2 = hug_keypoints()
    scn = load_scenario("hug")
    d1 = pair_distance_series(scn.contact_pairs, h1, h2, scn.torso_depth_m, depth_scale=1.0)[2].d[
        40
    ]
    d2 = pair_distance_series(scn.contact_pairs, h1, h2, scn.torso_depth_m, depth_scale=0.5)[2].d[
        40
    ]
    assert d1 == pytest.approx(0.1) and d2 == pytest.approx(
        0.15
    )  # depth 0.2 -> 0.1: surface 5 cm farther


def test_reach_pass_fail_and_f1_is_nan():
    scn = load_scenario("reach")
    far = make_clip(contact_frames=(0, 0))
    _, (r1, r2) = kps(far)
    ok = evaluate_reach(scn, r1, r2)
    assert ok["pass"] and ok["n_robot_contact_frames"] == 0 and ok["n_contact_frames"] == 0
    near = make_clip(T=120, contact_frames=(40, 80), near=0.1)
    _, (r1, r2) = kps(near)
    bad = evaluate_reach(scn, r1, r2)
    assert not bad["pass"] and bad["n_robot_contact_frames"] == 40 and bad["tau_m"] == 0.2
    h1 = human_keypoints(far.pos_h1)
    assert analyze_human(scn, h1, human_keypoints(far.pos_h2)).windows == []
    robot_touch = np.arange(120) % 3 == 0
    f = prf(confusion_counts(np.zeros(120, bool), robot_touch))
    assert np.isnan(f["f1"]) and f["n_contact_frames"] == 0 and f["n_frames"] == 120


def test_contact_link_pairs_and_tolerance_wiring():
    scn = load_scenario("handshake")
    pairs = contact_link_pairs(scn.contact_pairs, CFG.keypoints, CFG.torso_links, ROBOT_LINKS)
    w = ROBOT_LINKS.index("right_wrist")
    assert pairs == [(w, w)]
    hug = load_scenario("hug")
    hp = contact_link_pairs(hug.contact_pairs, CFG.keypoints, CFG.torso_links, ROBOT_LINKS)
    torso = [ROBOT_LINKS.index("pelvis"), ROBOT_LINKS.index("torso")]
    lw, rw = ROBOT_LINKS.index("left_wrist"), ROBOT_LINKS.index("right_wrist")
    assert set(hp) == {(wr, t) for wr in (lw, rw) for t in torso} | {
        (t, wr) for wr in (lw, rw) for t in torso
    }
    # wrists end up 2 cm inside each other (radii 0.05 + 0.05 vs gap 0.08): within a 3 cm tolerance
    clip = make_clip(near=0.08)
    radii = CFG.radii_for(ROBOT_LINKS)
    r = inter_robot_penetration(
        clip.pos_r1, clip.pos_r2, radii, radii, pairs, contact_tolerance_cm=3.0
    )
    assert r["n_inter_robot_penetration_frames"] == 0
    assert r["inter_robot_penetration_max_depth_cm_unexcluded"] == pytest.approx(2.0)
    r = inter_robot_penetration(
        clip.pos_r1, clip.pos_r2, radii, radii, pairs, contact_tolerance_cm=1.0
    )
    assert r["n_inter_robot_penetration_frames"] == 40  # deeper than tolerance: counted
    assert r["inter_robot_penetration_max_depth_cm"] == pytest.approx(2.0)
