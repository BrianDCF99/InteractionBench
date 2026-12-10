import math

import numpy as np
import pytest
from evaluator_paths import PKG as ROOT_PKG

from evalkit.metrics.kinematic import (
    contact_preservation,
    foot_floor_penetration,
    foot_floor_penetration_variants,
    foot_skating,
    foot_skating_theta_sweep,
    inter_robot_penetration,
    jerk_stats,
    jerk_vs_human,
    skating_peak,
    skating_ranking_across_theta,
)
from evalkit.robot_config import load_robot_config
from evalkit.synthetic import ROBOT_LINKS

CFG = ROOT_PKG / "configs" / "robots"


def sliding_foot(speed, z=0.02, T=101, fps=100.0):
    p = np.zeros((T, 3))
    p[:, 0] = np.arange(T) * speed / fps
    p[:, 2] = z
    return p


# ---- skating ----
def test_skating_exact_duration_and_max_velocity():
    r = foot_skating(sliding_foot(0.5), fps=100.0, theta=0.2)
    assert r["n_skating_frames"] == 100 and r["n_frames"] == 101
    assert r["skating_duration_frac"] == pytest.approx(100 / 101)
    assert r["skating_max_vel_cm_s"] == pytest.approx(50.0)
    assert r["skating_theta_m_s"] == 0.2 and r["floor_height_m"] == 0.0


def test_airborne_foot_is_not_skating_and_has_no_max_velocity():
    r = foot_skating(sliding_foot(0.5, z=0.30), fps=100.0)
    assert r["skating_duration_frac"] == 0.0 and r["n_near_ground_frames"] == 0
    assert math.isnan(r["skating_max_vel_cm_s"])


def test_skating_uses_horizontal_speed_only():
    p = sliding_foot(0.0)
    p[:, 2] = 0.01 + np.arange(len(p)) * 0.0001  # vertical motion, still near ground
    assert foot_skating(p, fps=100.0)["skating_duration_frac"] == 0.0


def test_skating_any_foot_and_floor_height():
    still, sliding = sliding_foot(0.0), sliding_foot(0.5)
    r = foot_skating(np.stack([still, sliding], axis=1), fps=100.0)
    assert r["skating_duration_frac"] == pytest.approx(100 / 101)
    r = foot_skating(sliding_foot(0.5, z=0.12), fps=100.0, floor_height=0.1)  # h = 0.02
    assert r["n_skating_frames"] == 100 and r["floor_height_m"] == 0.1


def test_theta_sweep_flips_at_the_right_theta():
    s = foot_skating_theta_sweep(sliding_foot(0.15), fps=100.0)  # 0.15 m/s
    assert s["thetas_m_s"] == [0.05, 0.1, 0.2, 0.5]
    assert s["n_skating_frames"] == [100, 100, 0, 0]  # skating at 0.05/0.1, not at 0.2/0.5
    assert s["skating_max_vel_cm_s"] == pytest.approx(15.0)


def test_ranking_holds_and_flips():
    th = [0.05, 0.1, 0.2, 0.5]
    holds = skating_ranking_across_theta(
        {"gmr": [0.9, 0.8, 0.5, 0.1], "omni": [0.5, 0.4, 0.2, 0.0]}, th
    )
    assert holds["ranking_holds"] and holds["flipped_pairs"] == []
    assert holds["ranking_by_theta_m_s"][0.05] == ["omni", "gmr"]
    flips = skating_ranking_across_theta(
        {"gmr": [0.9, 0.8, 0.1, 0.0], "omni": [0.5, 0.4, 0.2, 0.1]}, th
    )
    assert not flips["ranking_holds"] and flips["flipped_pairs"] == [("gmr", "omni")]


# ---- foot-floor penetration ----
def test_foot_floor_penetration_exact():
    z = np.full(50, 0.03)
    z[10:30] = -0.02
    p = np.zeros((50, 3))
    p[:, 2] = z
    r = foot_floor_penetration(p)
    assert r["foot_floor_penetration_duration_frac"] == pytest.approx(0.4)
    assert r["foot_floor_penetration_max_depth_cm"] == pytest.approx(2.0)
    assert r["n_foot_floor_penetration_frames"] == 20


def test_foot_floor_no_penetration_and_offsets():
    p = np.zeros((10, 3))
    p[:, 2] = 0.01
    assert foot_floor_penetration(p)["foot_floor_penetration_max_depth_cm"] == 0.0
    r = foot_floor_penetration(p, sole_offset=0.035)  # sole is 2.5 cm below floor
    assert r["foot_floor_penetration_max_depth_cm"] == pytest.approx(2.5)
    assert r["foot_floor_penetration_duration_frac"] == 1.0 and r["sole_offset_m"] == 0.035
    assert foot_floor_penetration(p, floor_height=0.03)[
        "foot_floor_penetration_max_depth_cm"
    ] == pytest.approx(2.0)


# ---- inter-robot penetration ----
def two_spheres(T=20, overlap_frames=(5, 10), d_overlap=0.15):
    a = np.zeros((T, 1, 3))
    a[:, 0, 2] = 1.0
    b = a.copy()
    b[:, 0, 0] = 1.0
    b[overlap_frames[0] : overlap_frames[1], 0, 0] = d_overlap
    return a, b


def test_inter_robot_known_depth():
    a, b = two_spheres()
    r = inter_robot_penetration(a, b, [0.1], [0.1])  # 0.2 - 0.15 = 0.05 m
    assert r["inter_robot_penetration_max_depth_cm"] == pytest.approx(5.0)
    assert r["n_inter_robot_penetration_frames"] == 5
    assert r["inter_robot_penetration_duration_frac"] == pytest.approx(0.25)
    assert r["inter_robot_penetration_worst_pair"] == (0, 0)


def test_inter_robot_radii_sum_matters_and_touching_is_not_penetration():
    a, b = two_spheres()
    r = inter_robot_penetration(a, b, [0.05], [0.05])  # radii sum 0.10 < 0.15: no overlap
    assert r["n_inter_robot_penetration_frames"] == 0
    assert r["inter_robot_penetration_max_depth_cm"] == 0.0
    assert r["inter_robot_penetration_worst_pair"] is None
    r = inter_robot_penetration(a, b, [0.05], [0.15])  # 0.20 - 0.15 = 0.05
    assert r["inter_robot_penetration_max_depth_cm"] == pytest.approx(5.0)


def test_inter_robot_contact_pair_tolerance_and_unexcluded():
    a, b = two_spheres()  # 5 frames overlapping by 5 cm
    a = np.concatenate([a, a + np.array([5.0, 0, 0])], axis=1)  # second link far away
    b = np.concatenate([b, b - np.array([5.0, 0, 0])], axis=1)
    ra = rb = [0.1, 0.1]
    base = inter_robot_penetration(a, b, ra, rb)  # no contact pairs: everything counts
    assert base["n_inter_robot_penetration_frames"] == 5 and base[
        "inter_robot_penetration_worst_pair"
    ] == (0, 0)
    # contact pair (0,0) with 10 cm tolerance: 5 cm overlap allowed, but unexcluded still sees it
    r = inter_robot_penetration(a, b, ra, rb, contact_pairs=[(0, 0)], contact_tolerance_cm=10.0)
    assert (
        r["n_inter_robot_penetration_frames"] == 0
        and r["inter_robot_penetration_max_depth_cm"] == 0.0
    )
    assert r["inter_robot_penetration_max_depth_cm_unexcluded"] == pytest.approx(5.0)
    assert r["n_inter_robot_penetration_frames_unexcluded"] == 5
    assert r["contact_tolerance_cm"] == 10.0 and r["n_contact_pairs"] == 1
    # deeper than the 3 cm tolerance: counted with its full depth
    r = inter_robot_penetration(a, b, ra, rb, contact_pairs=[(0, 0)], contact_tolerance_cm=3.0)
    assert r["n_inter_robot_penetration_frames"] == 5
    assert r["inter_robot_penetration_max_depth_cm"] == pytest.approx(5.0)
    # a tolerance on a different pair does not excuse this one
    r = inter_robot_penetration(a, b, ra, rb, contact_pairs=[(1, 1)], contact_tolerance_cm=10.0)
    assert r["n_inter_robot_penetration_frames"] == 5


def test_inter_robot_default_tolerance_is_2cm_guess():
    a, b = two_spheres(d_overlap=0.19)  # 1 cm overlap
    r = inter_robot_penetration(a, b, [0.1], [0.1], contact_pairs=[(0, 0)])
    assert r["contact_tolerance_cm"] == 2.0 and r["n_inter_robot_penetration_frames"] == 0
    assert r["n_inter_robot_penetration_frames_unexcluded"] == 5


def test_inter_robot_shape_errors():
    a, b = two_spheres()
    with pytest.raises(ValueError, match="radii"):
        inter_robot_penetration(a, b, [0.1, 0.1], [0.1])


# ---- contact preservation ----
def test_contact_preservation_known_tp_fn():
    dh = np.full(30, 1.0)
    dh[0:10] = 0.1  # 10 should-contact frames
    dr = np.full(30, 1.0)
    dr[0:7] = 0.1
    dr[15:17] = 0.1  # 7 hits, 3 misses, 2 false alarms
    r = contact_preservation(dh, dr)
    assert (r["tp"], r["fn"], r["n_contact_frames"], r["n_frames"]) == (7, 3, 10, 30)
    assert r["contact_preservation_frac"] == pytest.approx(0.7)
    assert r["tau_m"] == 0.35


def test_contact_preservation_threshold_is_strict():
    assert contact_preservation([0.35], [0.1])["n_contact_frames"] == 0  # 0.35 < 0.35 is False


def test_contact_preservation_no_contact_is_nan_not_0_or_1():
    never = np.full(20, 1.0)
    for robot in (never, np.full(20, 0.01)):  # robot never touches / always touches
        r = contact_preservation(never, robot)
        assert math.isnan(r["contact_preservation_frac"])
        assert r["n_contact_frames"] == 0 and r["n_frames"] == 20


# ---- jerk ----
def test_constant_jerk_trajectory():
    fps, T = 50.0, 20
    t = np.arange(T) / fps
    pos = np.zeros((T, 2, 3))
    pos[:, 0, 0] = 6.0 * t**3 / 6  # jerk 6 m/s^3
    pos[:, 1, 1] = 2.0 * t**3 / 6  # jerk 2 m/s^3
    r = jerk_stats(pos, fps)
    assert r["jerk_mean_m_s3"] == pytest.approx(4.0, abs=1e-6)
    assert r["jerk_std_m_s3"] == pytest.approx(2.0, abs=1e-6)
    assert r["n_jerk_samples"] == (T - 3) * 2
    assert jerk_stats(pos, fps, joint_idx=[0])["jerk_mean_m_s3"] == pytest.approx(6.0, abs=1e-6)


def test_jerk_requires_four_frames_and_reports_human_baseline():
    with pytest.raises(ValueError, match="at least 4 frames"):
        jerk_stats(np.zeros((3, 2, 3)), 60.0)
    fps, T = 50.0, 20
    t = np.arange(T) / fps
    robot = np.zeros((T, 1, 3))
    robot[:, 0, 0] = 6.0 * t**3 / 6
    human = np.zeros((T, 2, 3))
    human[:, :, 0] = (2.0 * t**3 / 6)[:, None]
    r = jerk_vs_human(robot, human, fps)
    assert r["human_baseline"]["jerk_mean_m_s3"] == pytest.approx(2.0, abs=1e-6)
    assert r["jerk_mean_ratio_robot_over_human"] == pytest.approx(3.0, abs=1e-5)


# ---- robot config ----
def test_g1_config_loads_and_looks_up_radii():
    c = load_robot_config(CFG / "g1.yaml")
    assert c.foot_links == ("left_ankle_roll_link", "right_ankle_roll_link")
    r = c.radii_for(["left_shoulder_pitch_link", "pelvis", "not_a_link"])
    np.testing.assert_allclose(r, [0.03, 0.10, c.default_radius_m])


def test_synthetic_config_matches_synthetic_links():
    c = load_robot_config(CFG / "synthetic.yaml")
    assert c.foot_indices(ROBOT_LINKS) == [
        ROBOT_LINKS.index("left_ankle"),
        ROBOT_LINKS.index("right_ankle"),
    ]
    with pytest.raises(ValueError, match="foot links"):
        c.foot_indices(["pelvis"])


def test_penetration_variants_true_sole_is_primary_and_fixed_offset_is_secondary():
    p = np.zeros((10, 3))
    p[:, 2] = 0.01  # link origin 1 cm above the floor
    sole = np.full((10, 1), -0.02)  # but the true sole is 2 cm below it (tilted foot)
    r = foot_floor_penetration_variants(p, sole_z=sole)
    assert r["foot_floor_penetration_max_depth_cm_sole"] == pytest.approx(2.0)
    assert r["foot_floor_penetration_duration_frac_sole"] == 1.0
    assert (
        r["foot_floor_penetration_max_depth_cm_pdf_literal"] == 0.0
    )  # origin never below the floor
    assert (
        "foot_floor_penetration_max_depth_cm_fixed_offset" not in r
    )  # no fixed offset unless asked
    assert r["sole_height_source"] == "true per-frame sole z"
    r = foot_floor_penetration_variants(
        p, sole_z=sole, fixed_sole_offset=0.035
    )  # labelled secondary
    assert (
        r["foot_floor_penetration_max_depth_cm_fixed_offset"] == pytest.approx(2.5)
        and r["fixed_sole_offset_m"] == 0.035
    )
    r = foot_floor_penetration_variants(
        p
    )  # clip without sole geometry: no _sole keys, and it says so
    assert (
        "foot_floor_penetration_max_depth_cm_sole" not in r
        and "no sole geometry" in r["sole_height_source"]
    )
    assert (
        foot_floor_penetration_variants(p, sole_z=sole, floor_height=-0.05)[
            "foot_floor_penetration_max_depth_cm_sole"
        ]
        == 0.0
    )


def test_skating_uses_true_sole_height_for_near_ground_when_given():
    p = sliding_foot(0.5, z=0.30)  # link origin 30 cm up: PDF-literal says airborne
    sole = np.full((101, 1), 0.02)  # but the true sole is 2 cm up: near ground
    assert foot_skating(p, fps=100.0)["skating_duration_frac"] == 0.0
    r = foot_skating(p, fps=100.0, foot_z=sole)
    assert (
        r["skating_duration_frac"] == pytest.approx(100 / 101)
        and r["height_source"] == "true_sole_z (per frame)"
    )
    assert foot_skating(p, fps=100.0)["height_source"] == "link_origin_z"
    with pytest.raises(ValueError, match="foot_z"):
        foot_skating(p, fps=100.0, foot_z=np.zeros((5, 1)))


def test_skating_peak_finds_a_one_frame_spike_and_changes_nothing():
    T, fps = 60, 100.0
    p = np.zeros((T, 2, 3))
    p[:, :, 2] = 0.02
    p[31:, 1, 0] = 0.06  # foot 1 jumps 6 cm between frames 30 and 31: 600 cm/s for one step
    p[:, 0, 0] = np.arange(T) * 0.001  # foot 0 creeps at 10 cm/s
    pk = skating_peak(p, fps)
    assert (pk["frame"], pk["foot_index"]) == (30, 1)
    assert (
        pk["speed_cm_s"] == pytest.approx(600.0)
        and pk["one_frame_spike"] is True
        and pk["neighbor_max_ratio"] == 0.0
    )
    assert (
        pk["neighbor_speeds_cm_s"][0] == pytest.approx(600.0)
        and pk["neighbor_speeds_cm_s"][-1] == 0.0
    )
    assert foot_skating(p, fps)["skating_max_vel_cm_s"] == pytest.approx(
        600.0
    )  # same number the metric reports
    q = p.copy()
    q[31:, 1, 0] = 0.0
    q[:, 1, 0] = np.arange(T) * 0.06  # sustained sliding: not a spike
    assert skating_peak(q, fps)["one_frame_spike"] is False
    assert skating_peak(np.full((10, 3), 5.0), fps) is None


def test_skating_stance_denominator():
    p = sliding_foot(0.5)
    p[50:, 2] = 0.30  # foot lifts at frame 50: 50 near-ground frames (0..49), all skating
    r = foot_skating(p, fps=100.0)
    assert r["n_stance_frames"] == 50 and r["stance_definition"] == "near_ground"
    assert r["skating_duration_per_stance_frac"] == pytest.approx(1.0)
    assert r["skating_duration_frac"] == pytest.approx(
        50 / 101
    )  # PDF version unchanged, still primary
    mask = np.zeros(101, dtype=bool)
    mask[:25] = True  # externally supplied stance
    r = foot_skating(p, fps=100.0, stance_mask=mask)
    assert r["n_stance_frames"] == 25 and r["stance_definition"] == "provided_mask"
    assert r["skating_duration_per_stance_frac"] == pytest.approx(1.0)
    still = foot_skating(sliding_foot(0.0), fps=100.0)
    assert still["skating_duration_per_stance_frac"] == 0.0
    assert math.isnan(
        foot_skating(sliding_foot(0.5, z=0.3), fps=100.0)["skating_duration_per_stance_frac"]
    )
    with pytest.raises(ValueError, match="stance_mask"):
        foot_skating(p, fps=100.0, stance_mask=np.ones(5, dtype=bool))
