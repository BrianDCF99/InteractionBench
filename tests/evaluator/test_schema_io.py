import dataclasses

import numpy as np
import pytest

from evalkit.io import load_npz, save_npz
from evalkit.schema import SchemaError
from evalkit.synthetic import HUMAN_R_WRIST, ROBOT_R_WRIST, make_clip


def test_synthetic_clip_is_valid_and_wrist_distance_equals_gap():
    c = make_clip(T=100, contact_frames=(30, 60), near=0.1, far=1.2)
    assert c.n_frames == 100 and c.n_links == len(c.link_names)
    d_robot = np.linalg.norm(c.pos_r1[:, ROBOT_R_WRIST] - c.pos_r2[:, ROBOT_R_WRIST], axis=1)
    d_human = np.linalg.norm(c.pos_h1[:, HUMAN_R_WRIST] - c.pos_h2[:, HUMAN_R_WRIST], axis=1)
    expected = np.where((np.arange(100) >= 30) & (np.arange(100) < 60), 0.1, 1.2)
    np.testing.assert_allclose(d_robot, expected, atol=1e-12)
    np.testing.assert_allclose(d_human, expected, atol=1e-12)


def test_roundtrip(tmp_path):
    c = make_clip(source="physics_output", method="gmr", clip_id="377")
    c = dataclasses.replace(c, contact_forces=np.zeros((c.n_frames, 2, 3)))
    p = save_npz(c, tmp_path / "377_gmr.npz")
    c2 = load_npz(p)
    assert (c2.clip_id, c2.method, c2.robot, c2.source, c2.fps) == (
        "377",
        "gmr",
        c.robot,
        "physics_output",
        c.fps,
    )
    assert c2.link_names == c.link_names
    np.testing.assert_array_equal(c2.pos_r1, c.pos_r1)
    np.testing.assert_array_equal(c2.contact_forces, c.contact_forces)
    assert c2.pos_h1_rescaled is None


def test_load_rejects_missing_keys(tmp_path):
    p = tmp_path / "bad.npz"
    np.savez(p, fps=60.0)
    with pytest.raises(ValueError, match="missing keys"):
        load_npz(p)


@pytest.mark.parametrize(
    "change,match",
    [
        (dict(source="sim"), "source"),
        (dict(fps=0.0), "fps"),
        (dict(clip_id=""), "clip_id"),
    ],
)
def test_bad_meta(change, match):
    with pytest.raises(SchemaError, match=match):
        dataclasses.replace(make_clip(), **change)


def test_bad_shapes_and_values():
    c = make_clip()
    with pytest.raises(SchemaError, match="pos_r2"):
        dataclasses.replace(c, pos_r2=c.pos_r2[:-1])
    bad = c.pos_r1.copy()
    bad[3, 2, 1] = np.nan
    with pytest.raises(SchemaError, match="NaN"):
        dataclasses.replace(c, pos_r1=bad)
    q = c.qpos_r1.copy()
    q[:, 3] = 2.0
    with pytest.raises(SchemaError, match="unit quaternions"):
        dataclasses.replace(c, qpos_r1=q)
    with pytest.raises(SchemaError, match="contact_forces"):
        dataclasses.replace(c, contact_forces=np.zeros((c.n_frames, 3)))


def test_joint_angles_drops_floating_base():
    c = make_clip()
    assert c.joint_angles(1).shape == (c.n_frames, 29)
