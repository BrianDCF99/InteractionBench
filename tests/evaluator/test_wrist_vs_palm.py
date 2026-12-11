"""Wrist-link origin versus palm point for the hand gap and the success flags.

The G1 MJCF carries a `left_palm` / `right_palm` site on each wrist_yaw_link at (0.08, 0, 0) in
the link frame (the forearm axis, 8 cm beyond the
wrist origin, inside the hand mesh). The palm variant below adds it as a derived point (parent
origin + R_parent @ offset, the adapter's own
mechanism) and maps the wrist keypoint roles to it; nothing in evalkit is changed and no threshold
is touched.

Made-up fixtures check the geometry and the direction of the effect. The real runs (clips 377 and
1137, GMR and OmniRetarget) are read only from a local
folder (IB_RUNS, a required setting) and the tests skip without it; they assert that the unchanged
(wrist) run reproduces the saved report and that the
palm moves a gap by at most the two offsets (triangle inequality). They do not assert what the
palm result is: that is reported, not tested.
"""

import dataclasses
import json
import os
from pathlib import Path

import numpy as np
import pytest
from evaluator_paths import PKG
from test_adapters import MINI_XML, N_DOF

from evalkit import ib_physics as IP
from evalkit.adapters import fk
from evalkit.adapters.ib import convert_reference
from evalkit.robot_config import load_robot_config
from evalkit.runner import run_clip
from evalkit.scenarios.scenario import load_scenario
from evalkit.scenarios.windows import handshake_success

ROOT = PKG
IB_RUNS = Path(os.environ.get("IB_RUNS", "IB_RUNS-is-not-set")).expanduser()
PALM_M = (0.08, 0.0, 0.0)  # the MJCF's own palm site, in the wrist_yaw_link frame
HAND_END_M = (
    0.15,
    0.02,
    0.0,
)  # far end of the hand collision capsule (right hand; the left hand mirrors y): an upper bracket, not the palm  # noqa: E501 (retained literal/expectation)


def with_hand_point(cfg, offset_right, offset_left=None):
    """cfg with `left_palm` / `right_palm` derived points and the wrist keypoint roles mapped to
    them."""
    offset_left = offset_left or (offset_right[0], -offset_right[1], offset_right[2])
    derived = {
        **cfg.derived_links,
        "left_palm": {"parent": "left_wrist_yaw_link", "offset_m": tuple(offset_left)},
        "right_palm": {"parent": "right_wrist_yaw_link", "offset_m": tuple(offset_right)},
    }
    return dataclasses.replace(
        cfg,
        derived_links=derived,
        keypoints={**cfg.keypoints, "left_wrist": "left_palm", "right_wrist": "right_palm"},
    )


# ------------------------------------------------------------------------------------------------------------  # noqa: E501 (retained literal/expectation)
# geometry, made-up model
def test_derived_palm_is_the_wrist_origin_plus_the_rotated_offset(tmp_path):
    p = tmp_path / "mini.xml"
    p.write_text(MINI_XML)
    model = fk.load_model(p)
    q = np.zeros((2, 7 + N_DOF))
    q[:, 2] = 0.9
    q[:, 3] = 1.0
    q[1, 7 + fk.joint_info(model)["names"].index("waist_yaw_joint")] = (
        np.pi / 2
    )  # the torso, and with it every wrist link, turns 90 degrees about z
    pos, names = fk.fk_links(
        model,
        q,
        ["right_wrist_yaw_link"],
        derived={"right_palm": {"parent": "right_wrist_yaw_link", "offset_m": PALM_M}},
    )
    wrist, palm = pos[:, names.index("right_wrist_yaw_link")], pos[:, names.index("right_palm")]
    np.testing.assert_allclose(
        palm[0] - wrist[0], [0.08, 0, 0], atol=1e-12
    )  # link x axis = world x
    np.testing.assert_allclose(
        palm[1] - wrist[1], [0, 0.08, 0], atol=1e-12
    )  # after a +90 degree yaw it is world y
    assert np.linalg.norm(palm - wrist, axis=1) == pytest.approx([0.08, 0.08])


def test_palm_is_the_wrist_when_the_offset_is_zero():
    from evalkit.robot_config import RobotConfig

    cfg = RobotConfig(
        robot="x", foot_links=("a",), keypoints={"left_wrist": "lw", "right_wrist": "rw"}
    )
    assert with_hand_point(cfg, (0.0, 0.0, 0.0)).derived_links["right_palm"]["offset_m"] == (
        0.0,
        0.0,
        0.0,
    )


# ------------------------------------------------------------------------------------------------------------  # noqa: E501 (retained literal/expectation)
# the direction of the effect
def test_palms_facing_each_other_close_the_gap_by_twice_the_offset_and_can_flip_success():
    """Wrists 0.44 m apart with both palms pointing at each other: palm gap 0.44 - 2 x 0.08 = 0.28
    m. The 0.30 m handshake threshold is not met by the
    wrists and is met by the palms: the success flag flips. Threshold and run length are the
    scenario's, unchanged (0.3 m, 10 frames)."""
    wrist, palm = np.full(20, 0.44), np.full(20, 0.44 - 2 * 0.08)
    mask = np.ones(20, bool)
    assert (
        not handshake_success(wrist, mask)["success"] and handshake_success(palm, mask)["success"]
    )
    assert palm[0] == pytest.approx(0.28)


def test_palms_pointing_the_same_way_leave_the_gap_unchanged():
    assert np.linalg.norm(
        (np.array([0.44, 0, 0]) + [0.08, 0, 0]) - (np.zeros(3) + [0.08, 0, 0])
    ) == pytest.approx(0.44)


def test_any_palm_orientation_moves_the_gap_by_at_most_two_offsets():
    rng = np.random.default_rng(1)
    for _ in range(200):
        a, b = rng.normal(size=3), rng.normal(size=3)
        u, v = (x / np.linalg.norm(x) * 0.08 for x in rng.normal(size=(2, 3)))
        assert abs(np.linalg.norm((a + u) - (b + v)) - np.linalg.norm(a - b)) <= 0.16 + 1e-12


# ------------------------------------------------------------------------------------------------------------  # noqa: E501 (retained literal/expectation)
# the real runs (local data only)
def _runs():
    try:
        doc = json.loads((IB_RUNS / "manifest.json").read_text())
        out = {}
        for r in doc["runs"]:
            rep = json.loads((IB_RUNS / "reports" / str(r["clip"]) / "report.json").read_text())
            rec = next(
                x
                for x in rep
                if x["variant"] == f"ib_{r['retargeter']}" and x["keypoint_profile"] == "anatomical"
            )
            ref = (IB_RUNS / r["outcomes"][0] / "reference.json").resolve()
            if (
                not ref.is_file()
                or not (IB_RUNS / r["model"]).is_file()
                or not (IB_RUNS / r["import"]).is_dir()
            ):
                return []
            out[f"{r['clip']}-{r['retargeter']}"] = (
                r,
                ref,
                (IB_RUNS / r["model"]).resolve(),
                (IB_RUNS / r["import"]).resolve(),
                rec["result"],
            )
        return [pytest.param(v, id=k) for k, v in out.items()]
    except (OSError, ValueError, KeyError, StopIteration):
        return []


REAL = _runs()


def success_flags(res):
    s = res["in_window"]["success"]
    return {k: v["success"] for k, v in s.items() if isinstance(v, dict) and "success" in v}


def real_variant(run, offset=None):
    """(window-mean hand gap in cm, success flags) of the kinematic reference with the wrist
    origin (offset None) or a hand point in the wrist link frame."""
    r, ref, model, imp, saved = run
    cfg = load_robot_config(ROOT / "configs" / "robots" / "g1_mjlab.yaml")
    if offset is not None:
        cfg = with_hand_point(cfg, offset)
    clip = convert_reference(
        ref, model, imp, cfg, clip_id=r["clip"], method=f"ib_{r['retargeter']}"
    )
    scn = load_scenario(saved["scenario"]["scenario"])
    ratio = saved["meta"]["height_ratio_robot_over_human"]
    res = run_clip(
        clip, scn, cfg, height_ratio=ratio, height_ratio_source="fixed: from the saved report"
    )
    gap = IP.headline_gap_cm(clip, scn, cfg, ratio)
    mask = np.zeros(clip.n_frames, bool)
    for s, e in saved["scenario"]["windows"]:
        mask[s:e] = True
    return float(gap[mask].mean()), success_flags(res)


@pytest.mark.parametrize("run", REAL or [pytest.param(None, id="no-local-runs")])
@pytest.mark.external_assets
def test_real_run_wrist_rerun_reproduces_the_report_and_the_palm_moves_the_gap_by_at_most_two_offsets(  # noqa: E501 (retained literal/expectation)
    run,
):
    if run is None:
        pytest.skip(f"no local runs under {IB_RUNS}")
    pytest.importorskip("mujoco")
    saved = run[4]
    gap_w, flags_w = real_variant(run)
    assert (
        flags_w == success_flags(saved) and flags_w
    )  # the unchanged pipeline gives the saved success flags
    saved_gap = next(iter(saved["physics_ib"].values()))["interaction"]["hand_gap_cm"][
        "kinematic_reference_window_mean"
    ]
    assert gap_w == pytest.approx(saved_gap, rel=1e-9)  # and the saved window-mean gap
    gap_p, _ = real_variant(run, PALM_M)
    assert abs(gap_p - gap_w) <= 100 * 2 * np.linalg.norm(PALM_M) + 1e-6
