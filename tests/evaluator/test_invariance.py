"""Invariance of the kinematic metrics: a rigid xy shift, a yaw rotation, a unit change (positions
and every length parameter scaled together),
a change of frame rate (the same motion sampled faster) and a stride (every n-th frame of a faster
sampling). All data is made up.

What must NOT be invariant is checked too: the floor height (a z shift) and the frame-based
trigger length k (documented, not changed here).
"""

import numpy as np
import pytest
from test_interaction import torso_kps

from evalkit.metrics.interaction import awd, wrist_in_torso_share
from evalkit.metrics.kinematic import (
    foot_floor_penetration,
    foot_skating,
    inter_robot_penetration,
    jerk_stats,
)
from evalkit.scenarios.windows import find_contact_windows

YAW = np.deg2rad(37.0)
SHIFT = np.array([1.7, -2.3, 0.0])
S = 100.0  # metres -> centimetres


def rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def rigid(p, yaw=YAW, shift=SHIFT):
    """Rotate about the vertical axis, then shift in x and y: p (..., 3)."""
    return np.asarray(p) @ rz(yaw).T + shift


def same(a, b, keys):
    for k in keys:
        assert a[k] == pytest.approx(b[k], rel=1e-9, abs=1e-12), k


# ---------------------------------------------------------------------------------------------------------------  # noqa: E501 (retained literal/expectation)
# foot skating
def feet(fps, seconds=10.0, z=0.02):
    """Two feet; the same piecewise-linear motion at any frame rate (the speed changes only at
    whole 0.5 s): foot 0 slides at 0.5 m/s for
    0.5 s then rests for 0.5 s, repeating; foot 1 rests, then slides at 0.3 m/s from 5 s. Knots
    fall on the sampling grid for 30, 60 and 120 Hz."""
    t = np.arange(int(round(seconds * fps)) + 1) / fps
    x0 = 0.5 * (
        np.floor(t) * 0.5 + np.minimum(t - np.floor(t), 0.5)
    )  # the exact integral of the speed, so every frame rate samples the same curve
    x1 = 0.3 * np.maximum(t - 5.0, 0.0)
    p = np.zeros((len(t), 2, 3))
    p[:, 0, 0] = x0
    p[:, 1, 0] = x1
    p[:, 1, 1] = 0.4
    p[:, :, 2] = z
    return p


SKATE_KEYS = ("skating_duration_frac", "n_skating_frames", "skating_max_vel_cm_s")


def test_skating_is_invariant_to_xy_shift_and_yaw():
    p = feet(30)
    a = foot_skating(p, 30.0)
    b = foot_skating(rigid(p), 30.0)
    same(a, b, SKATE_KEYS)
    assert a["n_skating_frames"] > 0 and a["skating_max_vel_cm_s"] == pytest.approx(50.0, rel=1e-6)


def test_skating_unit_scale_when_every_length_scales():
    p = feet(30)
    a = foot_skating(p, 30.0, theta=0.2, near_ground=0.05)
    b = foot_skating(p * S, 30.0, theta=0.2 * S, near_ground=0.05 * S)
    assert (
        b["skating_duration_frac"] == pytest.approx(a["skating_duration_frac"])
        and b["n_skating_frames"] == a["n_skating_frames"]
    )
    assert b["skating_max_vel_cm_s"] == pytest.approx(
        a["skating_max_vel_cm_s"] * S
    )  # the output is in cm/s for an input in metres


def test_skating_stride_of_a_faster_sampling_equals_the_slower_sampling():
    a = foot_skating(feet(30), 30.0)
    b = foot_skating(feet(60)[::2], 30.0)
    same(a, b, SKATE_KEYS)


@pytest.mark.parametrize("fps", [60.0, 120.0])
def test_skating_frame_rate_change_keeps_fraction_and_speed(fps):
    a = foot_skating(feet(30), 30.0)
    b = foot_skating(feet(int(fps)), fps)
    assert b["skating_max_vel_cm_s"] == pytest.approx(a["skating_max_vel_cm_s"], rel=1e-9)
    assert b["skating_duration_frac"] == pytest.approx(
        a["skating_duration_frac"], abs=2.0 / 301
    )  # the duration is a fraction of T, T differs by one frame grid


def test_skating_is_not_invariant_to_the_floor_height():
    p = feet(30)
    low, raised = (
        foot_skating(p, 30.0),
        foot_skating(p + [0, 0, 0.06], 30.0),
    )  # lifted above the 0.05 m near-ground band
    assert low["n_skating_frames"] > 0 and raised["n_skating_frames"] == 0
    assert (
        foot_skating(p + [0, 0, 0.06], 30.0, floor_height=0.06)["n_skating_frames"]
        == low["n_skating_frames"]
    )


# ---------------------------------------------------------------------------------------------------------------  # noqa: E501 (retained literal/expectation)
# penetration
def sole():
    z = np.full((60, 2), 0.03)
    z[10:30, 0] = -0.02
    z[20:45, 1] = -0.035
    p = np.zeros((60, 2, 3))
    p[:, :, 2] = z
    p[:, 1, 0] = np.arange(60) * 0.01
    return p


def test_penetration_invariant_to_xy_shift_and_yaw_and_scales_with_units():
    p = sole()
    a = foot_floor_penetration(p)
    b = foot_floor_penetration(rigid(p))
    same(
        a,
        b,
        (
            "foot_floor_penetration_duration_frac",
            "foot_floor_penetration_max_depth_cm",
            "n_foot_floor_penetration_frames",
        ),
    )
    c = foot_floor_penetration(p * S)  # a length of 100 m instead of 1 m
    assert c["foot_floor_penetration_max_depth_cm"] == pytest.approx(
        a["foot_floor_penetration_max_depth_cm"] * S
    )
    assert c["foot_floor_penetration_duration_frac"] == pytest.approx(
        a["foot_floor_penetration_duration_frac"]
    )


def test_penetration_moves_by_exactly_the_floor_shift():
    p = sole()
    a = foot_floor_penetration(p)["foot_floor_penetration_max_depth_cm"]
    delta = 0.012
    assert foot_floor_penetration(p, floor_height=delta)[
        "foot_floor_penetration_max_depth_cm"
    ] == pytest.approx(a + 100 * delta)
    assert foot_floor_penetration(p - [0, 0, delta])[
        "foot_floor_penetration_max_depth_cm"
    ] == pytest.approx(a + 100 * delta)


# ---------------------------------------------------------------------------------------------------------------  # noqa: E501 (retained literal/expectation)
# jerk
def cubic(fps, seconds=2.0):
    """p(t) = c t^3 per axis for 3 joints: its third derivative is 6c everywhere, so the third
    difference x fps^3 is exact at any frame rate."""
    t = np.arange(int(round(seconds * fps)) + 1) / fps
    c = np.array([[1.0, -2.0, 0.5], [0.3, 0.0, 4.0], [-1.0, 1.0, 1.0]])
    return t[:, None, None] ** 3 * c[None]


def test_jerk_is_the_known_value_and_invariant_to_rigid_motion():
    a = jerk_stats(cubic(30), 30.0)
    expected = np.linalg.norm(
        6 * np.array([[1.0, -2.0, 0.5], [0.3, 0.0, 4.0], [-1.0, 1.0, 1.0]]), axis=-1
    )
    assert a["jerk_mean_m_s3"] == pytest.approx(expected.mean(), rel=1e-9)
    # a pure rotation/shift of a trajectory leaves the jerk norm unchanged (the shift cancels in
    # the third difference)
    same(a, jerk_stats(rigid(cubic(30)), 30.0), ("jerk_mean_m_s3", "jerk_std_m_s3"))


def test_jerk_unit_scale_frame_rate_and_stride():
    a = jerk_stats(cubic(30), 30.0)
    assert jerk_stats(cubic(30) * S, 30.0)["jerk_mean_m_s3"] == pytest.approx(
        a["jerk_mean_m_s3"] * S
    )
    for fps in (60, 120):
        assert jerk_stats(cubic(fps), float(fps))["jerk_mean_m_s3"] == pytest.approx(
            a["jerk_mean_m_s3"], rel=1e-9
        )  # the same motion, faster sampling
    assert jerk_stats(cubic(60)[::2], 30.0)["jerk_mean_m_s3"] == pytest.approx(
        a["jerk_mean_m_s3"], rel=1e-9
    )  # every 2nd frame of 60 Hz at 30 Hz
    # a wrong fps for decimated data would be a factor 8 error: the function trusts the fps it is
    # given
    assert jerk_stats(cubic(60)[::2], 60.0)["jerk_mean_m_s3"] == pytest.approx(
        8 * a["jerk_mean_m_s3"], rel=1e-9
    )


# ---------------------------------------------------------------------------------------------------------------  # noqa: E501 (retained literal/expectation)
# AWD
def awd_inputs(T=6, N=7):
    rng = np.random.default_rng(3)
    base = rng.normal(size=(N, 3))
    ra = base[None] + 0.05 * rng.normal(size=(T, N, 3))
    rb = base[None] + [1.2, 0.4, 0.0] + 0.05 * rng.normal(size=(T, N, 3))
    ha = 1.1 * base[None] + 0.05 * rng.normal(size=(T, N, 3))
    hb = 1.1 * base[None] + [1.4, 0.3, 0.0] + 0.05 * rng.normal(size=(T, N, 3))
    return ra, rb, ha, hb


def test_awd_invariant_to_a_common_rigid_motion_and_scales_with_units():
    ra, rb, ha, hb = awd_inputs()
    a = awd(ra, rb, ha, hb, 0.9)
    b = awd(*(rigid(x) for x in (ra, rb, ha, hb)), 0.9)
    same(a, b, ("awd_cross_m", "awd_full_m"))
    c = awd(*(x * S for x in (ra, rb, ha, hb)), 0.9)  # everything in cm, the height ratio unchanged
    assert c["awd_cross_m"] == pytest.approx(a["awd_cross_m"] * S) and c[
        "awd_full_m"
    ] == pytest.approx(a["awd_full_m"] * S)


def test_awd_moving_only_the_humans_rigidly_changes_nothing():
    ra, rb, ha, hb = awd_inputs()
    a = awd(ra, rb, ha, hb, 0.9)
    b = awd(
        ra, rb, rigid(ha, 1.1, [5, 5, 0]), rigid(hb, 1.1, [5, 5, 0]), 0.9
    )  # the human pair keeps its inner distances: a rigid move of the pair
    same(a, b, ("awd_cross_m", "awd_full_m"))


# ---------------------------------------------------------------------------------------------------------------  # noqa: E501 (retained literal/expectation)
# wrist in torso
def test_wrist_in_torso_share_invariant_to_rigid_motion_and_unit_scale():
    x = np.full(100, -0.6)
    x[40:60] = 0.6
    k1, k2 = torso_kps(x)
    mask = np.zeros(100, bool)
    mask[30:70] = True
    a = wrist_in_torso_share(k1, k2, mask, depth_m=0.2)
    b = wrist_in_torso_share(
        {r: rigid(v) for r, v in k1.items()},
        {r: rigid(v) for r, v in k2.items()},
        mask,
        depth_m=0.2,
    )
    same(
        a,
        b,
        (
            "share_any_wrist",
            "share_agent1_wrists_in_agent2_torso",
            "share_agent2_wrists_in_agent1_torso",
        ),
    )
    c = wrist_in_torso_share(
        {r: v * S for r, v in k1.items()}, {r: v * S for r, v in k2.items()}, mask, depth_m=0.2 * S
    )
    same(a, c, ("share_any_wrist",))
    assert a["share_any_wrist"] == pytest.approx(0.5)


# ---------------------------------------------------------------------------------------------------------------  # noqa: E501 (retained literal/expectation)
# inter-robot penetration
def test_inter_robot_penetration_invariant_to_rigid_motion_and_scales_with_units():
    t = np.linspace(0, 1, 20)
    a_pos = np.stack(
        [np.stack([t * 0.3, 0 * t, 0 * t + 1.0], -1), np.stack([0 * t, 0 * t, 0 * t + 0.5], -1)], 1
    )
    b_pos = a_pos + [0.35, 0.05, 0.0] - np.stack([0.15 * t, 0 * t, 0 * t], -1)[:, None]
    r = [0.12, 0.1]
    a = inter_robot_penetration(a_pos, b_pos, r, r)
    assert a["inter_robot_penetration_max_depth_cm"] > 0
    b = inter_robot_penetration(rigid(a_pos), rigid(b_pos), r, r)
    same(a, b, ("inter_robot_penetration_max_depth_cm", "n_inter_robot_penetration_frames"))
    c = inter_robot_penetration(a_pos * S, b_pos * S, [x * S for x in r], [x * S for x in r])
    assert c["inter_robot_penetration_max_depth_cm"] == pytest.approx(
        a["inter_robot_penetration_max_depth_cm"] * S
    )
    assert c["n_inter_robot_penetration_frames"] == a["n_inter_robot_penetration_frames"]


# ---------------------------------------------------------------------------------------------------------------  # noqa: E501 (retained literal/expectation)
# windows: frames, not seconds
def series_cm(fps_factor):
    """Hands far apart (1.0 m) for 68 slow frames, together (0.1 m) for 74, sampled fps_factor
    times faster."""
    return np.concatenate([np.full(68 * fps_factor, 1.0), np.full(74 * fps_factor, 0.1)])


def test_window_frames_double_with_frame_rate_when_k_doubles():
    w30 = find_contact_windows(series_cm(1), 0.35, 5, 0.05)
    w60 = find_contact_windows(series_cm(2), 0.35, 10, 0.05)
    assert w30 == [(68, 142)] and w60 == [(136, 284)]
    w60_stride = find_contact_windows(series_cm(2)[::2], 0.35, 5, 0.05)
    assert w60_stride == w30


def test_window_trigger_k_counts_frames_not_seconds():
    """A 0.12 s touch is a window at 60 fps (7 frames >= k=5) and none at 30 fps (4 frames < k=5):
    the same k means different times at different
    frame rates. Documented behaviour; k is a frame count in the scenario files (GUESS values)."""
    touch60 = np.concatenate([np.full(40, 1.0), np.full(7, 0.1), np.full(40, 1.0)])
    assert find_contact_windows(touch60, 0.35, 5, 0.05) == [(40, 47)]
    assert find_contact_windows(touch60[::2], 0.35, 5, 0.05) == []
