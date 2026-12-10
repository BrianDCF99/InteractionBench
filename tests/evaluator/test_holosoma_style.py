"""Secondary holosoma-style metrics (eval_retargeting.py, commit b633c2f): synthetic arrays with
known answers."""

import math

import numpy as np
import pytest

from evalkit.metrics.kinematic import (
    foot_floor_penetration,
    foot_floor_penetration_tol,
    foot_sliding_holosoma_style,
)
from evalkit.selection import headline


def _feet(T, F=2):
    return np.zeros((T, F, 3))


# ---- penetration, tolerance 1 cm ----
def test_penetration_tol_counts_only_dips_deeper_than_the_tolerance():
    T = 10
    z = np.full((T, 2), 0.10)
    z[0:3, 0] = -0.02  # 3 frames below -0.01 m: counted
    z[3:5, 1] = -0.005  # 2 frames inside the tolerance: not counted
    z[5, 0] = -0.01  # exactly at the tolerance: strict inequality, not counted
    r = foot_floor_penetration_tol(_feet(T), foot_z=z)
    assert r["n_frames_penetrating"] == 3 and r["duration_frac"] == pytest.approx(0.3)
    assert r["tolerance_m"] == 0.01 and r["height_source"].startswith("true_sole_z")
    # the existing tolerance-0 key is untouched and counts the 2 shallow frames and the -0.01 frame
    # as well
    t0 = foot_floor_penetration(_feet(T), foot_z=z)
    assert t0["foot_floor_penetration_duration_frac"] == pytest.approx(0.6)


def test_penetration_tol_any_foot_and_floor_height():
    z = np.full((4, 2), 0.05)
    z[1, 1] = -0.03  # the second foot sinks in frame 1
    r = foot_floor_penetration_tol(_feet(4), foot_z=z)
    assert r["n_frames_penetrating"] == 1
    # raising the floor by 0.1 m puts every foot 0.05 m below it
    assert foot_floor_penetration_tol(_feet(4), floor_height=0.1, foot_z=z)["duration_frac"] == 1.0
    # without foot_z the link-origin z is used
    p = _feet(4)
    p[2, 0, 2] = -0.5
    r2 = foot_floor_penetration_tol(p)
    assert r2["n_frames_penetrating"] == 1 and r2["height_source"] == "link_origin_z"


# ---- foot sliding ----
def _sliding_case():
    T = 7
    h, r = _feet(T), _feet(T)
    h[:, 0, 0] = [0, 0, 0, 0, 0, 0, 0.05]  # human left: steps 0,0,0,0,0,0.05 (planted for t=1..5)
    h[:, 1, 0] = np.arange(T) * 0.05  # human right: never planted
    r[:, 0, 0] = [0, 0, 0.02, 0.04, 0.04, 0.04, 0.09]  # robot left: steps 0,.02,.02,0,0,.05
    r[:, 1, 0] = (
        np.arange(T) * 0.5
    )  # robot right moves a lot, but the human right foot is never planted
    return r, h


def test_sliding_fraction_denominator_and_max_speed():
    r, h = _sliding_case()
    out = foot_sliding_holosoma_style(r, h, fps=30.0)
    # planted frames t=1..5 (5); sliding frames t=2,3 (the 0.05 step at t=6 is not planted, the
    # right foot never is)
    assert out["n_planted_frames"] == 5 and out["n_sliding_frames"] == 2
    assert out["foot_sliding_frac"] == pytest.approx(0.4)
    assert out["max_sliding_speed_cm_s"] == pytest.approx(
        0.02 * 30.0 * 100.0
    )  # 60 cm/s, only sliding frames count
    assert out["n_steps"] == 6 and out["step_threshold_m"] == 0.01


def test_sliding_threshold_is_inclusive_for_the_human_and_strict_for_the_robot():
    thr = 2.0**-7  # exactly representable, so the norms are exact
    h, r = _feet(3, 1), _feet(3, 1)
    h[:, 0, 0] = [0, thr, 2 * thr]  # human step == threshold: planted (<=)
    r[:, 0, 0] = [0, thr, 2 * thr]  # robot step == threshold: not sliding (needs >)
    out = foot_sliding_holosoma_style(r, h, 30.0, step_threshold_m=thr)
    assert (
        out["n_planted_frames"] == 2
        and out["n_sliding_frames"] == 0
        and out["foot_sliding_frac"] == 0.0
    )
    assert math.isnan(out["max_sliding_speed_cm_s"])
    r[2, 0, 0] += 0.001  # one robot step just above the threshold
    assert foot_sliding_holosoma_style(r, h, 30.0, step_threshold_m=thr)["n_sliding_frames"] == 1


def test_sliding_nan_when_no_foot_is_planted_and_errors():
    h, r = _feet(5, 1), _feet(5, 1)
    h[:, 0, 0] = np.arange(5) * 0.05  # the human foot always moves
    r[:, 0, 0] = np.arange(5) * 0.05
    out = foot_sliding_holosoma_style(r, h, 30.0)
    assert (
        out["n_planted_frames"] == 0
        and math.isnan(out["foot_sliding_frac"])
        and math.isnan(out["max_sliding_speed_cm_s"])
    )
    with pytest.raises(ValueError):
        foot_sliding_holosoma_style(_feet(1), _feet(1), 30.0)
    with pytest.raises(ValueError):
        foot_sliding_holosoma_style(_feet(4, 2), _feet(4, 1), 30.0)


# ---- headline wiring: worse robot, existing keys untouched ----
def test_headlines_take_the_worse_robot():
    res = {
        "whole_clip": {
            "foot_floor_penetration_tol": {
                "robot1": {"duration_frac": 0.1},
                "robot2": {"duration_frac": 0.3},
            },
            "foot_sliding_holosoma_style": {
                "robot1": {"foot_sliding_frac": 0.2, "max_sliding_speed_cm_s": 50.0},
                "robot2": {"foot_sliding_frac": float("nan"), "max_sliding_speed_cm_s": 80.0},
            },
        }
    }
    assert headline("penetration_duration_tol_1cm", res) == [
        ("penetration_duration_tol_1cm", 0.3, "fraction", "lower", 0)
    ]
    sl = headline("foot_sliding_holosoma_style", res)
    assert sl == [
        ("foot_sliding_holosoma_style", 0.2, "fraction", "lower", 0),
        ("foot_sliding_holosoma_style_max_speed", 80.0, "cm/s", "lower", 0),
    ]
