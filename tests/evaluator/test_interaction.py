import math

import numpy as np
import pytest

from evalkit.keypoints import AWD_ROLES, human_keypoints
from evalkit.metrics.counts import confusion_counts, prf
from evalkit.metrics.interaction import awd, contact_f1_by_tau, hand_gap, jpe, wrist_in_torso_share
from evalkit.metrics.kinematic import contact_preservation
from evalkit.scenarios.scenario import PairSeries, load_scenario, window_sensitivity
from evalkit.synthetic import make_clip


# ---- contact P/R/F1/accuracy ----
def test_known_counts_exact_at_each_tau():
    dh = np.array([0.1, 0.3, 0.45, 0.6])
    dr = np.array([0.15, 0.4, 0.4, 0.55])
    r = contact_f1_by_tau(dh, dr)
    assert list(r) == ["tau_0.2", "tau_0.35", "tau_0.5"]
    a = r["tau_0.2"]  # y=[1,0,0,0] yhat=[1,0,0,0]
    assert (
        (a["tp"], a["fp"], a["fn"], a["tn"]) == (1, 0, 0, 3)
        and a["f1"] == 1.0
        and a["accuracy"] == 1.0
    )
    b = r["tau_0.35"]  # y=[1,1,0,0] yhat=[1,0,0,0]
    assert (b["tp"], b["fp"], b["fn"], b["tn"]) == (1, 0, 1, 2)
    assert (b["precision"], b["recall"], b["accuracy"]) == (1.0, 0.5, 0.75)
    assert b["f1"] == pytest.approx(2 / 3)
    c = r["tau_0.5"]  # y=[1,1,1,0] yhat=[1,1,1,0]
    assert (c["tp"], c["tn"]) == (3, 1) and c["f1"] == 1.0
    for v in r.values():
        assert "n_contact_frames" in v and v["n_frames"] == 4
    assert (a["n_contact_frames"], b["n_contact_frames"], c["n_contact_frames"]) == (1, 2, 3)


def test_f1_nan_when_no_should_contact_frames():
    r = contact_f1_by_tau(np.full(30, 1.0), np.full(30, 0.1))
    for v in r.values():
        assert math.isnan(v["f1"]) and math.isnan(v["recall"])
        assert v["n_contact_frames"] == 0 and v["n_frames"] == 30


def test_whole_clip_f1_penalises_always_touching_in_window_f1_does_not():
    T = 120
    dh = np.full(T, 1.2)
    dh[40:80] = 0.1
    always = np.full(T, 0.1)  # robot never lets go
    mask = np.zeros(T, bool)
    mask[40:80] = True
    whole = contact_f1_by_tau(dh, always)["tau_0.35"]
    inw = contact_f1_by_tau(dh, always, window_mask=mask)["tau_0.35"]
    assert (whole["tp"], whole["fp"]) == (40, 80)
    assert whole["precision"] == pytest.approx(1 / 3) and whole["f1"] == pytest.approx(0.5)
    assert (
        inw["f1"] == 1.0 and inw["fp"] == 0 and inw["n_frames"] == 40
    )  # blind to the false positives


def test_pdf_wrist_f1_is_micro_averaged_over_pairs():
    T = 20
    dh = np.full((2, T), 1.0)
    dh[0, :10] = 0.1  # pair 0 touches for 10 frames, pair 1 never
    dr = np.full((2, T), 0.1)  # robot touches on both pairs all the time
    v = contact_f1_by_tau(dh, dr)["tau_0.35"]
    assert (v["tp"], v["fp"], v["fn"], v["tn"]) == (10, 30, 0, 0)
    assert (
        v["n_frames"] == 40
        and v["n_contact_frames"] == 10
        and v["precision"] == pytest.approx(0.25)
    )
    with pytest.raises(ValueError):
        contact_f1_by_tau(np.zeros(5), np.zeros(6))


def test_contact_preservation_reuses_shared_counts_and_equals_recall():
    rng = np.random.default_rng(1)
    dh, dr = rng.uniform(0, 1, 200), rng.uniform(0, 1, 200)
    cp = contact_preservation(dh, dr, 0.35)
    rec = prf(confusion_counts(dh < 0.35, dr < 0.35))
    assert cp["contact_preservation_frac"] == rec["recall"]
    assert (cp["tp"], cp["fn"]) == (rec["tp"], rec["fn"])


# ---- AWD ----
def block(pos, T=4, N=7):
    return np.tile(np.asarray(pos, dtype=float), (T, N, 1))


def test_awd_identical_scaled_pair_is_zero_cross_not_full():
    rng = np.random.default_rng(0)
    ha, hb = rng.normal(size=(5, 7, 3)), rng.normal(size=(5, 7, 3)) + 2.0
    r = awd(0.5 * ha, 0.5 * hb, ha, hb, height_ratio=0.5)
    assert r["awd_cross_m"] == pytest.approx(0.0, abs=1e-12)
    assert r["awd_full_m"] > 0.01  # PDF-literal does not rescale the human
    same = awd(ha, hb, ha, hb, height_ratio=1.0)
    assert same["awd_cross_m"] == pytest.approx(0.0) and same["awd_full_m"] == pytest.approx(0.0)


def test_awd_known_cross_agent_offset_and_full_is_half_of_cross():
    # every keypoint of an agent sits on one point: human agents 1.0 apart, robot agents 1.2 apart
    ha, hb = block([0, 0, 0]), block([1.0, 0, 0])
    ra, rb = block([0, 0, 0]), block([1.2, 0, 0])
    r = awd(ra, rb, ha, hb, height_ratio=1.0)
    assert r["awd_cross_m"] == pytest.approx(0.2)
    # (2N)^2 = 196 entries, of which 2 * 49 cross entries differ by 0.2: 98 * 0.2 / 196 = 0.1
    assert r["awd_full_m"] == pytest.approx(0.1)
    scaled = awd(block([0, 0, 0]), block([0.5, 0, 0]), ha, hb, height_ratio=0.5)
    assert scaled["awd_cross_m"] == pytest.approx(0.0, abs=1e-12)
    assert scaled["awd_full_m"] == pytest.approx(0.25)  # |0.5 - 1.0| * 98 / 196


def test_awd_labels_matrices_and_shape_errors():
    ha, hb = block([0, 0, 0]), block([1.0, 0, 0])
    r = awd(ha, block([1.2, 0, 0]), ha, hb, 1.0, return_matrix=True)
    assert r["awd_cross_matrix_m"].shape == (7, 7) and r["awd_full_matrix_m"].shape == (14, 14)
    np.testing.assert_allclose(r["awd_cross_matrix_m"], 0.2)
    assert "cross-agent" in r["awd_cross_definition"] and "PDF-literal" in r["awd_full_definition"]
    assert "awd_cross_matrix_m" not in awd(ha, hb, ha, hb, 1.0)
    with pytest.raises(ValueError):
        awd(ha, hb[:, :6], ha, hb, 1.0)


def test_awd_on_synthetic_clip_with_role_keypoints():
    c = make_clip()

    def k(pos):
        return np.stack([human_keypoints(pos)[r] for r in AWD_ROLES], axis=1)

    r = awd(k(c.pos_h1), k(c.pos_h2), k(c.pos_h1), k(c.pos_h2), 1.0)
    assert r["awd_cross_m"] == 0.0 and r["n_keypoints_per_agent"] == 7


# ---- JPE ----
def test_jpe_requires_rescaled_human_and_known_values():
    pos = np.zeros((5, 3, 3))
    with pytest.raises(ValueError, match="rescaled"):
        jpe(pos, None)
    assert jpe(pos, pos.copy())["jpe_m"] == 0.0
    shifted = pos + np.array([0.06, 0.08, 0.0])
    r = jpe(pos, shifted)
    assert r["jpe_m"] == pytest.approx(0.1) and r["n_joints"] == 3 and r["n_frames"] == 5
    assert jpe(pos, shifted, robot_idx=[0, 1], human_idx=[0, 1])["n_joints"] == 2
    with pytest.raises(ValueError):
        jpe(pos, pos[:, :2])


# ---- hand gap ----
def test_hand_gap_exact_inside_window_and_hold_ignores_outside():
    T = 120
    dr = np.full(T, 5.0)
    dr[40:50] = 0.1
    dr[50:80] = 0.2  # outside the window the robot is far away
    dh = np.full(T, 1.2)
    dh[40:80] = 0.1
    mask = np.zeros(T, bool)
    mask[40:80] = True
    hold = np.zeros(T, bool)
    hold[48:72] = True
    g = hand_gap(dr, dh, mask, hold)
    assert g["in_window"]["n_frames"] == 40
    assert g["in_window"]["robot_mean_m"] == pytest.approx((10 * 0.1 + 30 * 0.2) / 40)
    assert g["in_window"]["robot_max_m"] == pytest.approx(0.2)
    assert g["in_window"]["abs_error_vs_human_mean_m"] == pytest.approx(30 * 0.1 / 40)
    assert g["hold"]["n_frames"] == 24
    assert g["hold"]["robot_mean_m"] == pytest.approx((2 * 0.1 + 22 * 0.2) / 24)


def test_hand_gap_empty_window_is_nan():
    g = hand_gap(np.ones(10), np.ones(10), np.zeros(10, bool))
    assert g["in_window"]["n_frames"] == 0 and math.isnan(g["in_window"]["robot_mean_m"])


# ---- wrist in torso ----
def torso_kps(wrist_x_by_frame, T=100):
    """Agent 1's right wrist at (x, 0, 1.125); agent 2's torso box spans x in [0.5, 0.7] (depth
    0.2)."""
    c = make_clip(T=T, contact_frames=(0, 0))
    k1, k2 = human_keypoints(c.pos_h1), human_keypoints(c.pos_h2)
    w = np.zeros((T, 3))
    w[:, 0], w[:, 2] = wrist_x_by_frame, 1.125
    k1["right_wrist"] = w
    return k1, k2


def test_wrist_in_torso_share_exact():
    x = np.full(100, -0.6)
    x[40:60] = 0.6  # inside the partner's box for 20 frames
    k1, k2 = torso_kps(x)
    mask = np.zeros(100, bool)
    mask[30:70] = True  # 40-frame window
    r = wrist_in_torso_share(k1, k2, mask, depth_m=0.2)
    assert r["n_window_frames"] == 40
    assert r["share_any_wrist"] == pytest.approx(0.5)
    assert r["share_agent1_wrists_in_agent2_torso"] == pytest.approx(0.5)
    assert r["share_agent2_wrists_in_agent1_torso"] == 0.0
    assert r["torso_margin_m"] == 0.0 and r["torso_depth_m_used"] == 0.2
    outside = np.zeros(100, bool)
    outside[:30] = True  # a window where nothing is inside
    assert wrist_in_torso_share(k1, k2, outside, 0.2)["share_any_wrist"] == 0.0


def test_wrist_in_torso_margin_and_depth_scale():
    x = np.full(100, 0.45)  # 5 cm in front of the box surface (x = 0.5)
    k1, k2 = torso_kps(x)
    mask = np.ones(100, bool)
    assert wrist_in_torso_share(k1, k2, mask, 0.2)["share_any_wrist"] == 0.0
    assert wrist_in_torso_share(k1, k2, mask, 0.2, margin_m=0.06)["share_any_wrist"] == 1.0
    assert (
        wrist_in_torso_share(k1, k2, mask, 0.2, depth_scale=2.0)["share_any_wrist"] == 1.0
    )  # depth 0.4 -> face at x=0.4
    assert math.isnan(wrist_in_torso_share(k1, k2, np.zeros(100, bool), 0.2)["share_any_wrist"])


# ---- window sensitivity ----
def hs_series(d):
    return [PairSeries(1, "right_wrist", "right_wrist", np.asarray(d))]


def test_sensitivity_stable_when_contact_is_clear():
    d = np.concatenate([np.full(40, 1.2), np.full(40, 0.1), np.full(40, 1.2)])
    r = window_sensitivity(load_scenario("handshake"), d, hs_series(d))
    assert r["windows_stable"] and r["success_stable"] and r["n_distinct_window_sets"] == 1
    assert "IDENTICAL" in r["summary"] and "stable" in r["summary"]
    assert r["reference_cell"] == {"tau_m": 0.35, "k_frames": 5}


def test_sensitivity_reports_when_windows_flip_with_k():
    d = np.concatenate([np.full(40, 1.2), np.full(8, 0.1), np.full(72, 1.2)])  # 8-frame touch
    r = window_sensitivity(load_scenario("handshake"), d, hs_series(d))
    assert not r["windows_stable"] and r["n_distinct_window_sets"] == 2  # k = 10 finds no window
    assert "FLIP" in r["summary"]
    cell = {(c["tau_m"], c["k_frames"]): c for c in r["grid"]}
    assert cell[(0.35, 10)]["n_windows"] == 0 and cell[(0.35, 3)]["windows"] == [[40, 48]]
    assert (
        cell[(0.35, 3)]["windows_match_reference"]
        and not cell[(0.35, 10)]["windows_match_reference"]
    )


def test_sensitivity_reports_when_success_flips_with_tau():
    dh = np.concatenate(
        [np.full(40, 1.2), np.full(40, 0.25), np.full(40, 1.2)]
    )  # human 0.25 m apart
    dr = np.concatenate([np.full(40, 1.2), np.full(40, 0.10), np.full(40, 1.2)])
    r = window_sensitivity(load_scenario("handshake"), dh, hs_series(dr))
    assert not r["success_stable"] and "success result FLIPS" in r["summary"]
    cell = {(c["tau_m"], c["k_frames"]): c for c in r["grid"]}
    assert cell[(0.2, 5)]["success"] is False and cell[(0.35, 5)]["success"] is True
