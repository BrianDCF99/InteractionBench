import numpy as np
import pytest

from evalkit.geometry import estimate_height, height_ratio, point_to_box, torso_box

# Agent facing +x at x=0: pelvis z=0.9, shoulders at z=1.35, y=+-0.2 -> length 0.45, width 0.4.
PELVIS, L_SH, R_SH = (
    np.array([[0, 0, 0.9]]),
    np.array([[0, 0.2, 1.35]]),
    np.array([[0, -0.2, 1.35]]),
)


def test_torso_box_dimensions_and_distances():
    box = torso_box(PELVIS, L_SH, R_SH, depth_m=0.2)
    np.testing.assert_allclose(box[0], [[0, 0, 1.125]])
    np.testing.assert_allclose(box[2], [[0.2, 0.1, 0.225]])  # half extents: width, depth, length
    d, inside = point_to_box(np.array([[0.0, 0.0, 1.125]]), box)
    assert d[0] == 0.0 and inside[0]
    d, inside = point_to_box(np.array([[0.3, 0.0, 1.125]]), box)  # 0.3 in front: 0.3 - 0.1 = 0.2
    assert d[0] == pytest.approx(0.2) and not inside[0]
    d, _ = point_to_box(np.array([[0.0, 0.0, 1.125 + 0.225 + 0.3]]), box)  # above the neck
    assert d[0] == pytest.approx(0.3)
    d, _ = point_to_box(np.array([[0.3, 0.3, 1.125]]), box)  # corner region: sqrt(0.2^2 + 0.1^2)
    assert d[0] == pytest.approx(np.hypot(0.2, 0.1))


def test_margin_inflates_and_depth_scales():
    p = np.array([[0.3, 0.0, 1.125]])
    d, _ = point_to_box(p, torso_box(PELVIS, L_SH, R_SH, 0.2, margin_m=0.05))
    assert d[0] == pytest.approx(0.15)
    d, _ = point_to_box(p, torso_box(PELVIS, L_SH, R_SH, 0.2 * 0.5))  # robot at half height
    assert d[0] == pytest.approx(0.25)


def test_box_follows_a_rotated_torso():
    c, s = np.cos(np.pi / 2), np.sin(np.pi / 2)
    rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])  # yaw 90 deg: facing +y now
    box = torso_box(PELVIS, L_SH @ rz.T, R_SH @ rz.T, 0.2)
    d, _ = point_to_box(np.array([[0.0, 0.3, 1.125]]), box)
    assert d[0] == pytest.approx(0.2)


def test_degenerate_torso_raises():
    with pytest.raises(ValueError, match="degenerate"):
        torso_box(PELVIS, PELVIS, PELVIS, 0.2)


def test_height_and_ratio():
    head = np.tile([0, 0, 1.6], (5, 1))
    feet = np.tile([[0, 0, 0.1], [0, 0, 0.05]], (5, 1, 1))
    assert estimate_height(head, feet) == pytest.approx(1.55)
    assert height_ratio(1.3, 1.7) == pytest.approx(1.3 / 1.7)
    with pytest.raises(ValueError):
        height_ratio(0.0, 1.7)
