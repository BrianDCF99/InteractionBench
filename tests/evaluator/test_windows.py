import numpy as np
import pytest

from evalkit.metrics.counts import confusion_counts, prf
from evalkit.scenarios.windows import (
    PHASE_NAMES,
    find_contact_windows,
    handshake_success,
    hug_success,
    phase_labels,
    phase_ranges,
    runs,
    window_mask,
)

TAU, K, MARGIN = 0.35, 5, 0.05


def series(*segments):
    return np.concatenate([np.full(n, v) for n, v in segments])


def test_trigger_and_release_at_known_frames():
    d = series((40, 1.0), (40, 0.1), (40, 1.0))
    assert find_contact_windows(d, TAU, K, MARGIN) == [(40, 80)]


def test_trigger_needs_k_consecutive_frames():
    d = series((40, 1.0), (K - 1, 0.1), (40, 1.0))
    assert find_contact_windows(d, TAU, K, MARGIN) == []
    d = series((40, 1.0), (K, 0.1), (40, 1.0))
    assert find_contact_windows(d, TAU, K, MARGIN) == [(40, 40 + K)]


def test_release_needs_k_frames_beyond_margin():
    # a dip above tau but inside tau+margin, or too short, does not release
    d = series((20, 0.1), (3, 0.5), (20, 0.1), (20, 1.0))
    assert find_contact_windows(d, TAU, K, MARGIN) == [(0, 43)]
    d = series((20, 0.1), (10, 0.38), (20, 0.1), (20, 1.0))  # 0.38 < tau + margin = 0.40
    assert find_contact_windows(d, TAU, K, MARGIN) == [(0, 50)]


def test_window_open_at_end_of_clip_closes_at_T():
    assert find_contact_windows(series((10, 1.0), (30, 0.1)), TAU, K, MARGIN) == [(10, 40)]


def test_flicker_hysteresis_prevents_multiple_windows():
    flicker = np.tile(
        np.concatenate([np.full(3, 0.33), np.full(3, 0.37)]), 6
    )  # 0.37 is within margin
    d = np.concatenate([np.full(20, 1.0), flicker, np.full(20, 1.0)])
    assert find_contact_windows(d, TAU, 3, MARGIN, hysteresis=True) == [(20, 56)]
    assert len(find_contact_windows(d, TAU, 3, MARGIN, hysteresis=False)) == 6


def test_two_separate_touches_give_two_windows():
    d = series((20, 1.0), (30, 0.1), (30, 1.0), (30, 0.1), (20, 1.0))
    assert find_contact_windows(d, TAU, K, MARGIN) == [(20, 50), (80, 110)]


def test_no_contact_no_trigger():
    assert find_contact_windows(np.full(200, 1.0), TAU, K, MARGIN) == []
    assert find_contact_windows(np.full(200, np.nan), TAU, K, MARGIN) == []
    assert find_contact_windows([], TAU, K, MARGIN) == []


def test_separate_k_end_and_bad_k():
    d = series((20, 0.1), (3, 1.0), (20, 0.1), (20, 1.0))
    assert find_contact_windows(d, TAU, K, MARGIN, k_end=3) == [(0, 20), (23, 43)]
    with pytest.raises(ValueError):
        find_contact_windows(d, TAU, 0)


def test_phase_ranges_and_labels():
    ph = phase_ranges(200, [(100, 150)], 0.2)[0]  # n = 50, trim = 10
    assert ph == {
        "approach": (0, 100),
        "contact": (100, 110),
        "hold": (110, 140),
        "release": (140, 150),
    }
    lab = phase_labels(200, [(100, 150)], 0.2)
    names = [PHASE_NAMES[i] for i in lab[[0, 99, 100, 109, 110, 139, 140, 149, 150, 199]]]
    assert names == [
        "approach",
        "approach",
        "contact",
        "contact",
        "hold",
        "hold",
        "release",
        "release",
        "none",
        "none",
    ]


def test_phase_fraction_is_configurable_and_floors():
    assert phase_ranges(100, [(10, 21)], 0.2)[0]["hold"] == (12, 19)  # n = 11, floor(2.2) = 2
    assert phase_ranges(100, [(10, 30)], 0.0)[0]["hold"] == (10, 30)
    with pytest.raises(ValueError):
        phase_ranges(100, [(10, 30)], 0.5)


def test_second_window_approach_starts_at_previous_end():
    r = phase_ranges(300, [(20, 50), (80, 110)], 0.2)
    assert r[1]["approach"] == (50, 80)


def test_runs_and_window_mask():
    assert runs([0, 1, 1, 0, 1, 0, 1, 1]) == [(1, 3), (4, 5), (6, 8)]
    assert runs([]) == [] and runs([1, 1]) == [(0, 2)]
    assert window_mask(6, [(1, 3), (4, 5)]).tolist() == [False, True, True, False, True, False]


# ---- success criteria ----
FULL = np.ones(100, dtype=bool)


def hs(n_run, level=0.1, **kw):
    d = np.full(100, 1.0)
    d[20 : 20 + n_run] = level
    return handshake_success(d, FULL, **kw)


def test_handshake_success_at_known_run_lengths():
    assert not hs(9)["success"] and hs(9)["longest_run_frames"] == 9
    assert hs(10)["success"] and hs(10)["longest_run_frames"] == 10
    d = np.full(100, 1.0)
    d[20:29] = 0.1
    d[29] = 0.5
    d[30:39] = 0.1  # one bad frame splits 9 + 9
    r = handshake_success(d, FULL)
    assert not r["success"] and r["longest_run_frames"] == 9
    d[29] = 0.1  # no break: one run of 19
    assert handshake_success(d, FULL)["longest_run_frames"] == 19


def test_handshake_threshold_is_strict_and_window_restricts():
    assert not hs(20, level=0.3)["success"]  # 0.3 < 0.3 is False
    d = np.full(100, 1.0)
    d[20:40] = 0.1
    mask = np.zeros(100, dtype=bool)
    mask[30:40] = True  # only 10 frames inside the window
    assert handshake_success(d, mask)["success"]
    mask[30] = False
    assert not handshake_success(d, mask)["success"]


def test_handshake_std_criterion_known_values():
    d = np.full(100, 1.0)
    d[20:40] = np.tile([0.1, 0.2], 10)  # std 0.05
    assert handshake_success(d, FULL, max_std_m=0.06)["success"]
    r = handshake_success(d, FULL, max_std_m=0.04)
    assert not r["success"] and r["longest_run_frames"] == 20
    assert handshake_success(d, FULL, max_std_m=0.06)["qualifying_runs"][0][
        "std_m"
    ] == pytest.approx(0.05)


def test_handshake_default_std_criterion_cannot_fail():
    rng = np.random.default_rng(0)
    d = np.concatenate([np.full(5, 1.0), np.tile([0.0, 0.2999], 20), np.full(5, 1.0)])
    r = handshake_success(d, np.ones(len(d), dtype=bool))
    assert r["success"] and r["std_criterion_can_fail"] is False  # dist_m / 2 == max_std_m
    for _ in range(50):
        x = rng.uniform(0, 0.2999, 40)
        assert handshake_success(x, np.ones(40, dtype=bool))["success"]
    assert handshake_success(d, np.ones(len(d), dtype=bool), max_std_m=0.1)[
        "std_criterion_can_fail"
    ]


def test_handshake_position_std():
    d = np.full(100, 0.1)
    still = np.zeros((100, 3))
    moving = np.zeros((100, 3))
    moving[:, 0] = np.linspace(-1, 1, 100)
    assert handshake_success(d, FULL, std_of="position", positions=still)["success"]
    assert not handshake_success(d, FULL, std_of="position", positions=moving)["success"]
    with pytest.raises(ValueError, match="positions"):
        handshake_success(d, FULL, std_of="position")


def hug_d(near_cells, T=60, lo=10, hi=20):
    """(2 agents, 2 wrists, T) distances; cells in near_cells=(agent, wrist) are near for lo:hi."""
    d = np.full((2, 2, T), 1.0)
    for a, w in near_cells:
        d[a, w, lo:hi] = 0.2
    return d, np.ones(T, dtype=bool)


def test_hug_any_vs_both_wrists():
    d, m = hug_d([(0, 0)])
    assert hug_success(d, m, wrists="any")["success"]
    assert not hug_success(d, m, wrists="both")["success"]
    d, m = hug_d([(0, 0), (0, 1)])
    assert hug_success(d, m, wrists="both")["success"]


def test_hug_any_vs_both_agents():
    d, m = hug_d([(0, 0), (0, 1)])
    assert hug_success(d, m, wrists="both", agents="any")["success"]
    assert not hug_success(d, m, wrists="both", agents="both")["success"]
    d, m = hug_d([(0, 0), (0, 1), (1, 0), (1, 1)])
    assert hug_success(d, m, wrists="both", agents="both")["success"]


def test_hug_min_frames_threshold_and_window():
    d, m = hug_d([(0, 0)], lo=10, hi=12)  # 2 frames
    assert not hug_success(d, m)["success"]
    d, m = hug_d([(0, 0)], lo=10, hi=13)  # 3 frames
    assert hug_success(d, m)["success"]
    m[:] = False
    assert not hug_success(d, m)["success"]
    with pytest.raises(ValueError):
        hug_success(d, m, wrists="some")


# ---- F1 / counts conventions ----
def test_prf_no_contact_is_nan_with_counts():
    c = confusion_counts(np.zeros(30, bool), np.array([True] * 4 + [False] * 26))
    r = prf(c)
    assert np.isnan(r["f1"]) and np.isnan(r["recall"])
    assert r["n_contact_frames"] == 0 and r["n_frames"] == 30 and r["fp"] == 4
    assert r["precision"] == 0.0


def test_prf_known_values_and_never_touches():
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0], bool)
    yh = np.array([1, 1, 0, 0, 1, 0, 0, 0], bool)
    r = prf(confusion_counts(y, yh))  # TP 2, FN 2, FP 1, TN 3
    assert r["precision"] == pytest.approx(2 / 3) and r["recall"] == 0.5
    assert r["f1"] == pytest.approx(2 * (2 / 3) * 0.5 / (2 / 3 + 0.5))
    assert r["accuracy"] == pytest.approx(5 / 8) and r["n_contact_frames"] == 4
    never = prf(confusion_counts(y, np.zeros(8, bool)))
    assert never["f1"] == 0.0 and never["recall"] == 0.0
