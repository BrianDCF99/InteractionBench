import numpy as np
import pytest

from evalkit.keypoints import (
    DEFAULT_HUMAN_KEYPOINTS,
    check_human_keypoints,
    human_keypoints,
    robot_keypoints,
    rotate_by_quat,
)
from evalkit.synthetic import ROBOT_LINKS, make_clip


def test_human_joint_order_check_passes_on_a_standing_pose():
    c = make_clip()
    assert check_human_keypoints(c.pos_h1) == {"ok": True, "failures": []}
    assert check_human_keypoints(c.pos_h2)["ok"]


def test_human_joint_order_check_fails_on_swapped_indices():
    pos = make_clip().pos_h1
    m = dict(DEFAULT_HUMAN_KEYPOINTS)
    m["left_elbow"], m["left_wrist"] = m["left_wrist"], m["left_elbow"]  # elbow <-> wrist
    r = check_human_keypoints(pos, m)
    assert not r["ok"] and any("left" in f and "wrist" in f for f in r["failures"])
    m = dict(DEFAULT_HUMAN_KEYPOINTS)
    m["pelvis"], m["head"] = m["head"], m["pelvis"]  # pelvis <-> head
    assert any("z order" in f for f in check_human_keypoints(pos, m)["failures"])
    m = dict(DEFAULT_HUMAN_KEYPOINTS)
    m["left_shoulder"], m["left_wrist"] = m["left_wrist"], m["left_shoulder"]
    assert not check_human_keypoints(pos, m)["ok"]


def test_wrist_is_farther_from_shoulder_than_elbow_in_the_standing_pose():
    kp = human_keypoints(make_clip().pos_h1)
    for side in ("left", "right"):
        sh, el, wr = (np.median(kp[f"{side}_{j}"], axis=0) for j in ("shoulder", "elbow", "wrist"))
        assert np.linalg.norm(wr - sh) > np.linalg.norm(el - sh)


def test_human_keypoints_index_out_of_range_raises():
    with pytest.raises(ValueError, match="needs index"):
        human_keypoints(np.zeros((3, 10, 3)))


def test_rotate_by_quat_yaw_90():
    q = np.tile([np.cos(np.pi / 4), 0, 0, np.sin(np.pi / 4)], (3, 1))  # wxyz, +90 deg about z
    np.testing.assert_allclose(
        rotate_by_quat(q, [0.1, 0, 0]), np.tile([0, 0.1, 0], (3, 1)), atol=1e-12
    )
    ident = np.tile([1.0, 0, 0, 0], (3, 1))
    np.testing.assert_allclose(
        rotate_by_quat(ident, [0.1, 0.2, 0.3]), np.tile([0.1, 0.2, 0.3], (3, 1))
    )


MAP = {"right_wrist": "right_wrist", "pelvis": "pelvis"}


def test_hand_offset_default_zero_is_the_link_origin():
    c = make_clip()
    a = robot_keypoints(c.pos_r1, ROBOT_LINKS, MAP)
    b = robot_keypoints(c.pos_r1, ROBOT_LINKS, MAP, hand_offsets={"right_wrist": [0, 0, 0]})
    np.testing.assert_array_equal(a["right_wrist"], b["right_wrist"])


def test_hand_offset_applies_in_the_link_frame_and_needs_orientation():
    c = make_clip()
    T = c.n_frames
    base = robot_keypoints(c.pos_r1, ROBOT_LINKS, MAP)["right_wrist"]
    q = np.tile([np.cos(np.pi / 4), 0, 0, np.sin(np.pi / 4)], (T, 1))
    moved = robot_keypoints(
        c.pos_r1, ROBOT_LINKS, MAP, {"right_wrist": [0.1, 0, 0]}, {"right_wrist": q}
    )["right_wrist"]
    np.testing.assert_allclose(moved - base, np.tile([0, 0.1, 0], (T, 1)), atol=1e-12)
    with pytest.raises(ValueError, match="orientation"):
        robot_keypoints(c.pos_r1, ROBOT_LINKS, MAP, {"right_wrist": [0.1, 0, 0]})
