import csv
import dataclasses
import json
import math
import os
from pathlib import Path

import numpy as np
import pytest
from evaluator_paths import PKG as ROOT
from evaluator_paths import REPO

from evalkit.cli import main
from evalkit.io import load_npz, save_npz
from evalkit.keypoints import robot_keypoints
from evalkit.metrics.counts import confusion_counts, prf
from evalkit.metrics.kinematic import foot_floor_penetration, foot_skating
from evalkit.metrics.physics import (
    fall_check,
    global_tracking_error,
    large_angle_ratio,
    mutual_fall_check,
)
from evalkit.observations import observation_lines
from evalkit.plots import (
    bar_metrics,
    confusion_codes,
    make_all_plots,
    method_colors,
    plot_timeline,
)
from evalkit.report import (
    CSV_COLUMNS,
    comparison_tables,
    csv_rows,
    observations_text,
    reproduction_text,
    run_report,
    summary_table,
    unit_of,
    write_csv,
)
from evalkit.robot_config import load_robot_config
from evalkit.runner import estimate_clip_height_ratio, run_clip, variant_label
from evalkit.scenarios.scenario import load_scenario
from evalkit.schema import PinnedRootError, SourceError
from evalkit.synthetic import ROBOT_R_WRIST, make_clip

CFG = load_robot_config(ROOT / "configs" / "robots" / "synthetic.yaml")
HS = load_scenario("handshake")
PNG = b"\x89PNG\r\n\x1a\n"


def three_variants(cid="s"):
    return [
        make_clip(method="good", clip_id=cid),
        make_clip(method="never_reaches", clip_id=cid, robot_gap=(1.2, 1.2, (0, 0))),
        make_clip(method="always_touch", clip_id=cid, robot_gap=(0.1, 0.1, (0, 120))),
    ]


# ---------------- F1 is computed from data, never typed ----------------
def test_f1_in_tables_and_csv_equals_an_independent_recomputation():
    clips = three_variants()
    runs = run_report(clips, HS, CFG)
    for clip, run in zip(clips, runs, strict=False):
        d_h = np.linalg.norm(clip.pos_h1[:, 21] - clip.pos_h2[:, 21], axis=1)
        d_r = np.linalg.norm(clip.pos_r1[:, ROBOT_R_WRIST] - clip.pos_r2[:, ROBOT_R_WRIST], axis=1)
        want = prf(confusion_counts(d_h < 0.35, d_r < 0.35))
        got = run.result["whole_clip"]["f1"]["tau_0.35"]
        assert (
            got["f1"] == pytest.approx(want["f1"])
            and got["n_contact_frames"] == want["n_contact_frames"] == 40
        )
    by = {r.variant: r for r in runs}
    assert by["good"].result["whole_clip"]["f1"]["tau_0.35"]["f1"] == 1.0
    assert by["never_reaches"].result["whole_clip"]["f1"]["tau_0.35"]["f1"] == 0.0
    assert by["always_touch"].result["whole_clip"]["f1"]["tau_0.35"]["f1"] == pytest.approx(
        0.5
    )  # penalised whole-clip
    assert by["always_touch"].result["in_window"]["f1"]["tau_0.35"]["f1"] == 1.0  # blind in-window
    f = [
        r
        for r in csv_rows(runs)
        if r["variant"] == "always_touch"
        and r["scope"] == "whole_clip"
        and r["metric"] == "f1.tau_0.35.f1"
    ]
    assert float(f[0]["value"]) == pytest.approx(0.5)
    text = comparison_tables(runs)
    assert (
        "0.500 (n=40/120)" in text and "degenerate (n=40/40)" in text
    )  # n_contact_frames next to every F1; all-frames-contact is degenerate


def test_changing_the_robot_changes_the_f1_so_nothing_is_hard_coded():
    a = run_report([make_clip(method="m", clip_id="s")], HS, CFG)[0].result["whole_clip"]["f1"][
        "tau_0.35"
    ]["f1"]
    b = run_report([make_clip(method="m", clip_id="s", robot_gap=(1.2, 1.2, (0, 0)))], HS, CFG)[
        0
    ].result["whole_clip"]["f1"]["tau_0.35"]["f1"]
    assert (a, b) == (1.0, 0.0)


def test_tables_name_profile_scope_and_the_fixed_ratio():
    runs = run_report(three_variants(), HS, CFG)
    text = comparison_tables(runs)
    for needle in (
        "profile: anatomical",
        "scope: in_window",
        "scope: whole_clip",
        "height ratio 1.000",
        "fixed: value of the reference variant 'good'",
        "A. IN-WINDOW",
        "B. WHOLE CLIP",
        "C. FOOT-FLOOR AND SKATING",
        "D. INTER-ROBOT",
    ):
        assert needle in text
    assert "E. PROFILE SENSITIVITY" not in text  # the synthetic config has a single profile


# ---------------- one fixed height ratio per comparison ----------------
def test_one_fixed_height_ratio_for_all_variants_and_it_is_recorded():
    small = make_clip(
        method="short_human", clip_id="s", human_scale=1.25
    )  # human 25% taller: ratio 0.8 for this clip alone
    other = make_clip(method="m2", clip_id="s", human_scale=1.0)
    runs = run_report([small, other], HS, CFG, ratio_from="short_human")
    assert estimate_clip_height_ratio(small, CFG) == pytest.approx(0.8)
    assert estimate_clip_height_ratio(other, CFG) == pytest.approx(1.0)
    for r in runs:
        m = r.result["meta"]
        assert m["height_ratio_robot_over_human"] == pytest.approx(0.8)
        assert "reference variant 'short_human'" in m["height_ratio_source"]
    assert runs[1].result["meta"]["height_ratio_estimated_from_this_clip"] == pytest.approx(
        1.0
    )  # kept for reference
    assert (
        runs[0].result["whole_clip"]["awd"]["height_ratio"]
        == runs[1].result["whole_clip"]["awd"]["height_ratio"]
        == pytest.approx(0.8)
    )
    r = run_report([other], HS, CFG, height_ratio=0.5)[0].result["meta"]
    assert (
        r["height_ratio_robot_over_human"] == 0.5
        and "fixed by the caller" in r["height_ratio_source"]
    )
    assert run_clip(other, HS, CFG)["meta"]["height_ratio_source"] == "estimated from this clip"


def test_profiles_are_run_and_labelled():
    cfg = dataclasses.replace(CFG, keypoint_profiles={"alt": {"left_shoulder": "left_elbow"}})
    runs = run_report([make_clip(method="m", clip_id="s")], HS, cfg)
    assert [r.profile for r in runs] == ["anatomical", "alt"]
    assert (
        runs[1].result["meta"]["keypoint_profile"] == "alt"
        and runs[1].result["meta"]["keypoint_links"]["left_shoulder"] == "left_elbow"
    )
    text = comparison_tables(runs)
    assert "E. PROFILE SENSITIVITY" in text and "anatomical (primary)" in text
    rows = csv_rows(runs)
    assert {r["keypoint_profile"] for r in rows} == {"anatomical", "alt"}
    assert {r["profile_role"] for r in rows if r["keypoint_profile"] == "alt"} == {"secondary"}


# ---------------- foot metrics ----------------
def sliding(speed, z, T=101, fps=100.0):
    p = np.zeros((T, 1, 3))
    p[:, 0, 0] = np.arange(T) * speed / fps
    p[:, 0, 2] = z
    return p


def test_penetration_statistics_headline_secondary_and_flags():
    T = 10
    sole = np.zeros((T, 2))
    sole[:, 0] = [0, 0, 0, 0, -0.005, -0.005, -0.02, -0.02, -0.02, 0]  # robot's left foot
    fp = np.zeros((T, 2, 3))
    fp[:, :, 2] = 0.05
    r = foot_floor_penetration(fp, foot_z=sole)
    assert r["foot_floor_penetration_max_depth_cm"] == pytest.approx(2.0)
    assert r["foot_floor_penetration_median_depth_cm"] == pytest.approx(
        0.25
    )  # over ALL frames: sorted depths 0 x5, 0.5 x2, 2 x3
    assert r["foot_floor_penetration_mean_depth_cm"] == pytest.approx((0.5 * 2 + 2.0 * 3) / 10)
    assert r["foot_floor_penetration_median_depth_cm_penetrating"] == pytest.approx(2.0)
    assert r["foot_floor_penetration_mean_depth_cm_penetrating"] == pytest.approx(
        (0.5 * 2 + 2.0 * 3) / 5
    )
    assert r["foot_floor_penetration_frac_deeper_than_1cm"] == pytest.approx(
        0.3
    )  # 3 of 10 frames deeper than 1 cm
    assert r["foot_floor_penetration_duration_frac"] == pytest.approx(0.5)
    clip = dataclasses.replace(
        make_clip(), sole_z_r1=np.tile(np.array([[0.0, 0.0]]), (120, 1)) - 0.001
    )  # 0.1 cm everywhere
    res = run_clip(clip, HS, CFG)["whole_clip"]["foot_floor_penetration"]["robot1"]
    assert set(res) == {
        "headline_true_sole",
        "secondary_duration_tol0_true_sole",
        "secondary_pdf_literal_link_origin",
    }
    assert res["headline_true_sole"]["max_depth_cm"] == pytest.approx(0.1)
    d = res["secondary_duration_tol0_true_sole"]
    assert d["duration_frac"] == 1.0 and d["noise_level"] is True and "noise-level" in d["note"]
    p = res["secondary_pdf_literal_link_origin"]
    assert (
        p["max_depth_cm"] == 0.0
        and p["reads_less_than_true_sole_by_cm"] == pytest.approx(0.1)
        and "BLIND" in p["note"]
    )


def test_skating_secondary_diagnostics_are_labelled_and_the_pdf_definition_is_primary():
    clip = make_clip()
    blk = run_clip(clip, HS, CFG)["whole_clip"]["foot_skating"]["robot1"]
    assert set(blk) == {"primary_pdf_definition", "secondary_diagnostics", "theta_sweep"}
    assert (
        "PDF" in blk["primary_pdf_definition"]["definition"]
        and "true per-frame sole z" in blk["primary_pdf_definition"]["definition"]
    )
    assert set(blk["secondary_diagnostics"]) >= {
        "speed_distribution_near_ground",
        "strict_near_ground_t_and_t1",
        "constant_floor_offset",
        "peak",
        "pdf_literal_link_origin",
    }


def test_constant_floor_offset_variant_recovers_skating_when_feet_sit_off_the_floor():
    p = sliding(0.5, z=0.30)
    sole = np.full(
        (101, 1), 0.08
    )  # the sole sits 8 cm above the floor in every frame: never 'near ground' (< 5 cm)
    prim = foot_skating(p, 100.0, foot_z=sole)
    assert prim["skating_duration_frac"] == 0.0
    off = float(np.median(sole.min(axis=1)))
    shifted = foot_skating(p, 100.0, floor_height=off, foot_z=sole)
    assert off == pytest.approx(0.08) and shifted["skating_duration_frac"] == pytest.approx(
        100 / 101
    )
    clip = dataclasses.replace(make_clip(), sole_z_r1=np.full((120, 2), 0.08))
    sec = run_clip(clip, HS, CFG)["whole_clip"]["foot_skating"]["robot1"]["secondary_diagnostics"][
        "constant_floor_offset"
    ]
    assert sec["floor_offset_m"] == pytest.approx(0.08) and "ONE constant" in sec["note"]


def test_strict_variant_and_speed_distribution():
    T, fps = 21, 100.0
    p = sliding(0.5, z=0.0, T=T)
    sole = np.zeros((T, 1))
    sole[10:, 0] = 0.2  # lifts off at frame 10
    loose = foot_skating(p, fps, foot_z=sole)
    strict = foot_skating(p, fps, foot_z=sole, strict_both_frames=True)
    assert (
        loose["n_skating_frames"] == 10 and strict["n_skating_frames"] == 9
    )  # step 9->10 starts near, ends airborne
    assert strict["strict_both_frames"] is True and loose["strict_both_frames"] is False
    q = sliding(0.0, z=0.01, T=11)
    q[5:, 0, 0] = np.arange(6) * 0.01  # speeds: 0 for 4 steps then 100 cm/s
    r = foot_skating(q, 100.0)
    assert r["near_ground_speed_median_cm_s"] == pytest.approx(50.0) and r[
        "near_ground_speed_p95_cm_s"
    ] == pytest.approx(100.0)  # 5 zero steps, 5 at 100 cm/s
    assert math.isnan(foot_skating(sliding(0.5, 0.5), 100.0)["near_ground_speed_p95_cm_s"])


# ---------------- observations ----------------
def fake_result(**over):
    res = {
        "meta": {
            "variant": "gmr",
            "n_frames": 100,
            "skating_theta_m_s": 0.2,
            "height_ratio_robot_over_human": 0.83,
            "height_ratio_source": "fixed",
            "alignment": {
                "raw_metres": {"best_lag_frames": 0, "minimum_is_clear": True},
                "scale_normalised": {"best_lag_frames": 0, "minimum_is_clear": True},
            },
        },
        "whole_clip": {},
        "in_window": {},
        "warnings": [],
        "observations": {},
    }
    res.update(over)
    return res


def test_observation_lines_sustained_vs_spike_and_zero_peak_is_silent():
    def block(**pk):
        return {
            "foot_skating": {
                "robot2": {
                    "secondary_diagnostics": {
                        "peak": {"foot_index": 0, "foot": "left_ankle_roll_link", **pk}
                    }
                }
            }
        }

    sustained = block(
        speed_cm_s=370.0,
        frame=40,
        one_frame_spike=False,
        sustained=True,
        contiguous_frames_ge_half_peak=9,
        run_first_frame=36,
        run_last_frame=44,
    )
    out = observation_lines(fake_result(whole_clip=sustained))
    assert any(
        "370 cm/s" in ln
        and "SUSTAINED" in ln
        and "9 consecutive frames" in ln
        and "not a one-frame spike" in ln
        for ln in out
    )
    spike = block(
        speed_cm_s=604.0,
        frame=7,
        one_frame_spike=True,
        sustained=False,
        contiguous_frames_ge_half_peak=1,
        run_first_frame=7,
        run_last_frame=7,
    )
    assert any("ONE-FRAME SPIKE" in ln for ln in observation_lines(fake_result(whole_clip=spike)))
    quiet = block(
        speed_cm_s=0.0,
        frame=0,
        one_frame_spike=False,
        sustained=True,
        contiguous_frames_ge_half_peak=10,
        run_first_frame=0,
        run_last_frame=9,
    )
    assert not any(
        "max foot speed" in ln for ln in observation_lines(fake_result(whole_clip=quiet))
    )


def test_observation_lines_joint_limits_pinned_and_soles():
    obs = {
        "joint_limits_from": "/m/g1_mocap_29dof.xml",
        "near_constant_joints": {
            "robot1": [
                {
                    "joint": "left_hip_yaw_joint",
                    "median_rad": -1.57,
                    "frac_within": 0.99,
                    "at_limit": "lower",
                }
            ],
            "robot2": [],
        },
        "observed_range_rad": {"robot1": {"left_hip_yaw_joint": [-1.57, 2.55]}, "robot2": {}},
        "limits_rad": {"robot1": {"left_hip_yaw_joint": [-1.57, 1.57]}, "robot2": {}},
        "joint_limit_violations": {
            "robot1": {
                "joints": [
                    {"joint": "left_hip_yaw_joint", "max_violation_rad": 0.98, "n_frames": 40}
                ]
            },
            "robot2": {"joints": []},
        },
    }
    pen = {
        "robot1": {
            "headline_true_sole": {"max_depth_cm": 14.5, "median_depth_cm": 9.6},
            "secondary_duration_tol0_true_sole": {
                "n_frames_penetrating": 100,
                "noise_level": False,
                "duration_frac": 1.0,
            },
            "secondary_pdf_literal_link_origin": {
                "max_depth_cm": 11.0,
                "reads_less_than_true_sole_by_cm": 3.5,
            },
        }
    }
    out = observation_lines(
        fake_result(observations=obs, whole_clip={"foot_floor_penetration": pen}),
        other_limits={"holosoma MJCF": {"left_hip_yaw_joint": [-2.7576, 2.7576]}},
    )
    text = "\n".join(out)
    assert (
        "pinned" not in text
        and "near-constant at -1.570 rad" in text
        and "at its lower limit" in text
        and "/m/g1_mocap_29dof.xml" in text
    )
    assert (
        "exceeds its limit [-1.57, +1.57] by up to 0.98 rad" in text
        and "INFERRED: within the holosoma MJCF limits" in text
    )
    assert "ALL 100 frames" in text and "median depth 9.6 cm" in text
    assert "PDF-literal" in text and "blind" in text


# ---------------- joint limits / physics guards / root_pinned ----------------
def pair(pinned=False, source_sim="physics_output", source_ref="reference"):
    ref = make_clip(source=source_ref, method="ref")
    sim = dataclasses.replace(make_clip(source=source_sim, method="pd"), root_pinned=pinned)
    return ref, sim


def test_physics_metrics_refuse_pinned_root_and_wrong_source():
    ref, sim = pair(pinned=True)
    for fn in (
        lambda: global_tracking_error(ref, sim),
        lambda: fall_check(ref, sim, 1, "pelvis", ["left_ankle"]),
        lambda: mutual_fall_check(ref, sim, "pelvis", ["left_ankle"]),
    ):
        with pytest.raises(PinnedRootError, match="pd_pinned_root"):
            fn()
    ref, sim = pair(pinned=False, source_sim="reference")
    with pytest.raises(SourceError, match="physics output"):
        fall_check(ref, sim, 1, "pelvis", ["left_ankle"])
    with pytest.raises(SourceError):
        large_angle_ratio(make_clip(source="reference"))
    ref, sim = pair(pinned=False)
    g = global_tracking_error(ref, sim)
    assert (
        g["global_position_error_m"] == 0.0
        and g["global_yaw_error_rad"] == 0.0
        and g["root_pinned"] is False
    )
    f = fall_check(ref, sim, 1, "pelvis", ["left_ankle", "right_ankle"])
    assert f["fell"] is False and "flag, not a rate" in f["note"]
    assert mutual_fall_check(ref, sim, "pelvis", ["left_ankle"])["mutual_fell"] is False


def test_fall_check_detects_a_known_fall_and_large_angle_names_its_limits():
    ref, sim = pair(pinned=False)
    pos = sim.pos_r1.copy()
    pos[50:, sim.link_index("left_ankle"), 2] += 0.4  # an end effector 0.4 m off in z
    fell = fall_check(ref, dataclasses.replace(sim, pos_r1=pos), 1, "pelvis", ["left_ankle"])
    assert fell["fell"] is True and fell["first_fall_frame"] == 50
    q = sim.qpos_r1.copy()
    q[:, 7 + 3] = 0.6
    q[:, 7 + 4] = 0.4  # 1 of 29 joints beyond 0.5 rad
    la = large_angle_ratio(dataclasses.replace(sim, qpos_r1=q), 1)
    assert la["large_angle_ratio"] == pytest.approx(1 / 29) and la["threshold_rad"] == 0.5
    assert "none" in la["mjcf_limits_used"] and "0.5 rad" in la["mjcf_limits_used"]
    assert "g1.xml" in large_angle_ratio(sim, 1, limits_from="g1.xml")["mjcf_limits_used"]


def test_fall_check_indexes_each_clip_by_its_own_link_order():
    """Regression (integration review): the same simulated motion with its link columns in another
    order is the same motion. The check used the reference's indices for both clips, so a
    reordered simulation compared different links and reported a fall at frame 0."""
    ref, sim = pair(pinned=False)
    order = list(range(len(sim.link_names)))[::-1]
    reordered = dataclasses.replace(
        sim,
        link_names=[sim.link_names[k] for k in order],
        pos_r1=sim.pos_r1[:, order],
        pos_r2=sim.pos_r2[:, order],
    )
    links = ["left_ankle", "right_ankle"]
    assert fall_check(ref, sim, 1, "pelvis", links) == fall_check(
        ref, reordered, 1, "pelvis", links
    )
    assert fall_check(ref, reordered, 1, "pelvis", links)["fell"] is False
    pos = reordered.pos_r1.copy()
    pos[30:, reordered.link_index("left_ankle"), 2] += 0.4
    fell = fall_check(ref, dataclasses.replace(reordered, pos_r1=pos), 1, "pelvis", links)
    assert fell["fell"] is True and fell["first_fall_frame"] == 30


def test_root_pinned_roundtrips_and_labels_every_output(tmp_path):
    pd = dataclasses.replace(
        make_clip(source="physics_output", method="pd_on", clip_id="s"), root_pinned=True
    )
    assert load_npz(save_npz(pd, tmp_path / "pd.npz")).root_pinned is True
    assert load_npz(save_npz(make_clip(), tmp_path / "k.npz")).root_pinned is False
    assert (
        variant_label(pd) == "pd_on [pd_pinned_root]"
        and variant_label(make_clip(method="gmr")) == "gmr"
    )
    unpinned = dataclasses.replace(pd, root_pinned=False)
    assert variant_label(unpinned) == "pd_on"
    runs = run_report([pd], HS, CFG)
    r = runs[0]
    assert r.variant == "pd_on [pd_pinned_root]" and r.result["meta"]["root_pinned"] is True
    assert any("pd_pinned_root" in w and "0 by construction" in w for w in r.result["warnings"])
    assert "pd_on [pd_pinned_root]" in comparison_tables(runs)
    assert {row["variant"] for row in csv_rows(runs)} == {"pd_on [pd_pinned_root]"}
    assert any(
        "WARNING [pd_on [pd_pinned_root]]" in ln for ln in observations_text(runs).splitlines()
    )
    p = plot_timeline(runs, tmp_path / "t.png")
    assert p.read_bytes()[:8] == PNG


def test_joint_limit_report_names_the_share_of_joint_frames():
    from evalkit.adapters.diagnostics import joint_limit_report

    d = np.zeros((10, 2))
    d[:5, 0] = 2.0
    r = joint_limit_report(d, ["a", "b"], [-1, -1], [1, 1])
    assert r["share_joint_frames_violating"] == pytest.approx(5 / 20)


# ---------------- alignment is recorded, never applied ----------------
def test_alignment_recorded_in_meta_and_data_untouched():
    clip = make_clip()
    before = clip.pos_r1.copy()
    al = run_clip(clip, HS, CFG)["meta"]["alignment"]
    assert al["data_shifted"] is False and set(al) >= {"raw_metres", "scale_normalised", "signal"}
    assert (
        al["raw_metres"]["best_lag_frames"] == 0 and al["scale_normalised"]["max_lag_frames"] == 10
    )
    np.testing.assert_array_equal(clip.pos_r1, before)


# ---------------- CSV ----------------
def test_csv_columns_units_and_labels(tmp_path):
    runs = run_report(three_variants(), HS, CFG)
    path = write_csv(tmp_path / "r.csv", runs)
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert list(rows[0]) == CSV_COLUMNS
    for k in (
        "clip_id",
        "variant",
        "keypoint_profile",
        "scope",
        "metric",
        "height_ratio",
        "source",
    ):
        assert all(r[k] != "" for r in rows)
    assert {r["scope"] for r in rows} <= {
        "whole_clip",
        "in_window",
        "window_sensitivity",
        "observations",
        "hand_gap_definitions",
    }
    units = {r["metric"]: r["unit"] for r in rows}
    assert units["foot_floor_penetration.robot1.headline_true_sole.max_depth_cm"] == "cm"
    assert units["f1.tau_0.35.f1"] == "fraction" and units["awd.awd_cross_m"] == "m"
    assert unit_of("foot_skating.robot1.primary_pdf_definition.skating_max_vel_cm_s") == "cm/s"
    assert (
        unit_of("jerk.robot1.robot.jerk_mean_m_s3") == "m/s^3"
        and unit_of("x.n_contact_frames") == "frames"
    )
    nan_rows = [
        r for r in rows if r["variant"] == "good" and r["metric"].endswith("peak.speed_cm_s")
    ]
    assert all(
        r["value"] == "" or float(r["value"]) >= 0 for r in nan_rows
    )  # NaN is written as an empty cell, never "nan"
    assert not any(r["value"].lower() == "nan" for r in rows)


# ---------------- plots ----------------
def test_confusion_codes_and_colours():
    d_h = np.array([0.1, 0.1, 0.9, 0.9])
    d_r = np.array([0.1, 0.9, 0.1, 0.9])
    assert confusion_codes(d_h, d_r, 0.35).tolist() == [1, 3, 2, 0]  # TP, FN, FP, TN
    c = method_colors(["a", "b", "a", "c"])
    assert (
        list(c) == ["a", "b", "c"] and c["a"] == "#2a78d6" and c["b"] == "#eb6834"
    )  # fixed order, by first appearance
    assert method_colors(["c", "a"])["c"] == "#2a78d6"  # colour follows the entity's first slot
    assert method_colors(["x"], "dark")["x"] == "#3987e5"
    with pytest.raises(ValueError, match="categorical palette"):
        method_colors([str(i) for i in range(9)])


def test_every_figure_is_written_for_light_and_dark(tmp_path):
    runs = run_report(three_variants("c1") + three_variants("c2"), HS, CFG)
    for theme in ("light", "dark"):
        out = tmp_path / theme
        paths = make_all_plots(runs, out, theme=theme)
        names = sorted(p.name for p in paths)
        assert names == [
            "awd_heatmap_c1.png",
            "awd_heatmap_c2.png",
            "contact_timeline_c1.png",
            "contact_timeline_c2.png",
            "distance_vs_time_c1.png",
            "distance_vs_time_c2.png",
            "grouped_bars.png",
        ]
        for p in paths:
            b = p.read_bytes()
            assert b[:8] == PNG and len(b) > 5000


def test_grouped_bars_have_one_panel_per_clip_and_n_next_to_f1():
    metrics = bar_metrics()
    assert metrics[0]["key"] == "f1_whole" and "n" in metrics[0] and "n" in metrics[1]
    runs = run_report(three_variants("c1") + three_variants("c2"), HS, CFG)
    by = {
        "c1": [r for r in runs if r.clip_id == "c1"],
        "c2": [r for r in runs if r.clip_id == "c2"],
    }
    assert (
        metrics[0]["n"](by["c1"][0].result) == "n=40/120"
        and metrics[0]["get"](by["c1"][1].result) == 0.0
    )
    import matplotlib.pyplot as plt

    plt.close("all")


def test_figures_skip_cleanly_without_windows_or_pairs(tmp_path):
    reach = run_report([make_clip(method="r", clip_id="r")], load_scenario("reach"), CFG)
    paths = make_all_plots(reach, tmp_path)
    assert (tmp_path / "grouped_bars.png").is_file() and paths


# ---------------- CLI report ----------------
def test_cli_report_writes_tables_json_csv_and_plots(tmp_path, capsys):
    files = []
    for c in three_variants("cl"):
        files.append(str(save_npz(c, tmp_path / f"{c.method}.npz")))
    cfgp = tmp_path / "robot.yaml"
    cfgp.write_text((ROOT / "configs" / "robots" / "synthetic.yaml").read_text())
    assert (
        main(
            [
                "report",
                "--clips",
                *files,
                "--scenario",
                "handshake",
                "--out",
                str(tmp_path / "rep"),
                "--robot-config",
                str(cfgp),
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    for needle in (
        "A. IN-WINDOW",
        "profile: anatomical",
        "OBSERVATIONS",
        "report.csv",
        "grouped_bars.png",
        "0.500 (n=40/120)",
    ):
        assert needle in out
    rep = tmp_path / "rep"
    assert {p.name for p in rep.iterdir()} >= {
        "report.txt",
        "report.json",
        "report.csv",
        "grouped_bars.png",
        "contact_timeline_cl.png",
    }
    data = json.loads(
        (rep / "report.json").read_text(),
        parse_constant=lambda t: (_ for _ in ()).throw(ValueError(t)),
    )
    assert (
        len(data) == 3
        and data[0]["keypoint_profile"] == "anatomical"
        and "_arrays" not in data[0]["result"]
    )
    assert data[0]["result"]["meta"]["height_ratio_source"].startswith("fixed")


# The two retargeters' own G1 MJCFs (third-party model files, not shipped): GMR's g1_mocap_29dof.xml
# and holosoma's g1_29dof.xml.
HOLO = (
    Path(os.environ.get("EVALKIT_HOLOSOMA_G1_MJCF", os.environ.get("HOLOSOMA_G1_XML", "")))
    if os.environ.get("EVALKIT_HOLOSOMA_G1_MJCF", os.environ.get("HOLOSOMA_G1_XML"))
    else None
)
GMR_XML = (
    Path(os.environ.get("EVALKIT_GMR_G1_MJCF", os.environ.get("GMR_G1_XML", "")))
    if os.environ.get("EVALKIT_GMR_G1_MJCF", os.environ.get("GMR_G1_XML"))
    else None
)


@pytest.mark.external_assets
def test_omni_targets_profile_resolves_on_holosoma_rubber_hand_link():
    if not (HOLO and GMR_XML and HOLO.is_file() and GMR_XML.is_file()):
        pytest.skip(
            "set EVALKIT_GMR_G1_MJCF and EVALKIT_HOLOSOMA_G1_MJCF to the retargeters' G1 MJCFs"
        )
    pytest.importorskip("mujoco")
    from evalkit.adapters import fk

    g1 = load_robot_config(ROOT / "configs" / "robots" / "g1.yaml")
    q = np.zeros((1, 36))
    q[0, 3] = 1.0
    out = {}
    for tag, xml in (("gmr", GMR_XML), ("holosoma", HOLO)):
        m = fk.load_model(xml)
        pos, names = fk.fk_links(m, q, g1.emit_links, g1.body_aliases, g1.derived_links)
        assert len(names) == len(g1.emit_links) + 1 and "head_point" in names
        for prof in g1.profile_names():
            kp = robot_keypoints(
                pos, names, g1.with_profile(prof).keypoints
            )  # every role of every profile resolves
            assert set(kp) == set(g1.keypoints)
        out[tag] = pos[0, names.index("left_rubber_hand")]
    # the hand body is *_rubber_hand_link in holosoma's model and *_rubber_hand in GMR's: same place
    # at zero pose (0 mm VERIFIED)
    np.testing.assert_allclose(out["gmr"], out["holosoma"], atol=1e-3)


# ---------------- step 6 addendum: one summary table, reproduction check, bars from JSON, gitignore
# ----------------
def five_variants():
    names = ["gmr", "gmr_partner", "omni", "omni_partner", "omni_sticking-off"]
    gaps = [
        (0.1, 1.2, (40, 80)),
        (0.1, 1.2, (45, 80)),
        (0.1, 1.2, (40, 80)),
        (1.2, 1.2, (0, 0)),
        (0.1, 0.1, (0, 120)),
    ]
    return [
        make_clip(method=n, clip_id="1137", robot_gap=g) for n, g in zip(names, gaps, strict=False)
    ]


def test_one_summary_table_labelled_by_variant_and_source_with_partner_flagged():
    clips = five_variants()
    srcs = [f"/runs/1137/g1/{c.method}/p1.pkl" for c in clips]
    runs = run_report(clips, HS, CFG, ratio_from="gmr", source_files=srcs)
    t = summary_table(runs)
    import re

    assert (
        t.count("SUMMARY") == 1
        and len(re.findall(r"variant\s+\|\s+source\s+\|\s+wrist-to-box gap", t)) == 1
    )  # ONE table for the clip
    lines = [ln for ln in t.splitlines() if ln.startswith(("gmr", "omni"))]
    assert len(lines) == 5
    for header in (
        "F1@0.2 whole",
        "F1@0.35 whole",
        "F1@0.5 whole",
        "F1@0.2 win",
        "F1@0.35 win",
        "F1@0.5 win",
        "wrist-to-box gap m (win)",
        "hand-to-hand gap m (win)",
        "pen. max cm",
        "wrist-in-torso (win)",
        "PDF wrist F1@0.2 whole",
        "keypoint profile: anatomical",
    ):
        assert header in t
    gp = next(ln for ln in lines if ln.startswith("gmr_partner"))
    assert (
        "gmr_partner \u2020" in gp and "g1/gmr_partner/p1.pkl" in gp
    )  # variant and its source file
    assert "† partner variant, unverified" in t and "not verified" in t
    assert not next(ln for ln in lines if ln.startswith("omni ")).count("†")
    assert gp.count("(n=") >= 7 and "/120)" in gp  # n_contact_frames/n_frames in every F1 cell


def test_summary_f1_values_come_from_the_data_for_every_variant():
    runs = run_report(five_variants(), HS, CFG, ratio_from="gmr")
    f = {r.variant: r.result["whole_clip"]["f1"]["tau_0.35"] for r in runs}
    assert (
        f["gmr"]["f1"] == 1.0
        and f["omni_partner"]["f1"] == 0.0
        and f["omni_sticking-off"]["f1"] == pytest.approx(0.5)
    )
    assert f["gmr_partner"]["f1"] < 1.0  # the robot reaches 5 frames late: recall below 1
    assert f["gmr_partner"]["n_contact_frames"] == 40


def test_per_pair_pdf_wrist_f1_and_micro_average():
    c = make_clip(
        method="gmr", clip_id="p"
    )  # only the RIGHT wrists move; the left wrists never come within 0.2 m
    w = run_report([c], HS, CFG)[0].result["whole_clip"]["f1_wrist_pdf"]
    assert (
        w["by_pair"]["right_right"]["tau_0.2"]["f1"] == 1.0
        and w["by_pair"]["right_right"]["tau_0.2"]["n_contact_frames"] == 40
    )
    ll = w["by_pair"]["left_left"]["tau_0.2"]
    assert math.isnan(ll["f1"]) and ll["n_contact_frames"] == 0 and ll["n_frames"] == 120
    assert (
        w["tau_0.2"]["n_contact_frames"] == 40 and w["tau_0.2"]["n_frames"] == 240
    )  # micro-average over both pairs


def test_reproduction_check_says_yes_or_no_and_why():
    runs = run_report(
        [make_clip(method="gmr", clip_id="c", robot_gap=(0.1, 1.2, (40, 70)))], HS, CFG
    )
    got = runs[0].result["whole_clip"]["f1_wrist_pdf"]["tau_0.2"]["f1"]
    yes = reproduction_text(runs, ("gmr", 0.2, got))
    assert "REPRODUCES (to 3 decimals)" in yes and "REPORTED in the PDF" in yes
    no = reproduction_text(runs, ("gmr", 0.2, 0.586))
    assert (
        "does NOT reproduce" in no
        and "by pair: left_left" in no
        and "candidate reasons (GUESS" in no
    )
    assert "native 59.94 fps" in no and "scenario pair (handshake)" in no
    assert reproduction_text(runs, None) == ""
    assert "no variant named 'nope'" in reproduction_text(runs, ("nope", 0.2, 0.5))


def test_bars_are_drawn_from_the_run_json_only(tmp_path, monkeypatch):
    import evalkit.plots as plots
    from evalkit.plots import bar_tick_label, records_from_json
    from evalkit.report import write_json

    runs = run_report(
        five_variants(),
        HS,
        CFG,
        source_files=[f"/r/1137/g1/{c.method}/p1.pkl" for c in five_variants()],
    )
    jp = write_json(tmp_path / "report.json", runs)
    data = json.loads(jp.read_text())
    for d in data:  # edit the JSON: the bars must follow the file, not the in-memory runs
        if d["variant"] == "gmr" and d["keypoint_profile"] == "anatomical":
            d["result"]["whole_clip"]["f1"]["tau_0.35"]["f1"] = 0.123
    jp.write_text(json.dumps(data))
    seen = {}
    orig = plots.plot_grouped_bars
    monkeypatch.setattr(
        plots,
        "plot_grouped_bars",
        lambda by_clip, path, theme="light": (
            seen.update(by_clip=by_clip) or orig(by_clip, path, theme)
        ),
    )
    plots.make_all_plots(runs, tmp_path / "fig", json_path=jp)
    rs = seen["by_clip"]["1137"]
    assert all("_arrays" not in r.result for r in rs) and len(rs) == 5
    gmr = next(r for r in rs if r.variant == "gmr")
    assert bar_metrics()[0]["get"](gmr.result) == 0.123  # value came from the edited file
    assert [bar_tick_label(r) for r in rs][
        1
    ] == "gmr_partner †\ng1/gmr_partner/p1.pkl"  # variant and source under the bar
    assert (tmp_path / "fig" / "grouped_bars.png").read_bytes()[:8] == PNG
    assert all(isinstance(r, plots._Rec) for r in records_from_json(jp))


def test_gitignore_covers_result_dumps_and_licensed_data():
    import shutil
    import subprocess

    if shutil.which("git") is None:
        pytest.skip("git not installed")
    names = [
        "cross.txt",
        "vgmr.txt",
        "vomni.txt",
        "anything_dump.txt",
        "x_verify_1137.txt",
        "report_1137.txt",
        "results/a.json",
        "data/common/1137_gmr.npz",
        "foo.npz",
        "foo.pkl",
    ]
    for n in names:
        r = subprocess.run(["git", "check-ignore", "-q", n], cwd=REPO)
        assert r.returncode == 0, f"{n} is not git-ignored"
    assert subprocess.run(["git", "check-ignore", "-q", "README.md"], cwd=REPO).returncode == 1


def test_cli_report_prints_the_summary_and_the_default_reproduction_check(tmp_path, capsys):
    files = [str(save_npz(c, tmp_path / f"{c.method}.npz")) for c in five_variants()]
    cfgp = tmp_path / "r.yaml"
    cfgp.write_text((ROOT / "configs" / "robots" / "synthetic.yaml").read_text())
    assert (
        main(
            [
                "report",
                "--clips",
                *files,
                "--scenario",
                "handshake",
                "--out",
                str(tmp_path / "o"),
                "--robot-config",
                str(cfgp),
                "--ratio-from",
                "gmr",
                "--no-plots",
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert (
        out.index("SUMMARY")
        < out.index("REPRODUCTION CHECK")
        < out.index("A. IN-WINDOW")
        < out.index("OBSERVATIONS")
    )
    assert "gmr.npz" in out and "gmr_partner †" in out and "does NOT reproduce" in out
    assert (
        main(
            [
                "report",
                "--clips",
                *files,
                "--scenario",
                "handshake",
                "--out",
                str(tmp_path / "o2"),
                "--robot-config",
                str(cfgp),
                "--no-plots",
                "--expect-f1",
                "",
            ]
        )
        == 0
    )
    assert "REPRODUCTION CHECK" not in capsys.readouterr().out
    with open(tmp_path / "o" / "report.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert {r["variant_note"] for r in rows if r["variant"] == "gmr_partner"} == {
        "partner variant, unverified"
    }
    assert {r["variant_note"] for r in rows if r["variant"] == "gmr"} == {""} and all(
        r["source_file"] for r in rows
    )


def test_reproduction_check_is_not_evaluable_without_human_contact():
    runs = run_report([make_clip(method="gmr", clip_id="c", contact_frames=(0, 0))], HS, CFG)
    t = reproduction_text(runs, ("gmr", 0.2, 0.586))
    assert (
        "NOT EVALUABLE" in t
        and "n_contact_frames = 0" in t
        and "nan" not in t.lower().replace("not evaluable", "")
    )
