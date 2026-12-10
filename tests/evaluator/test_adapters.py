import json
import pickle
from pathlib import Path

import numpy as np
import pytest
from evaluator_paths import PKG as ROOT

from evalkit.adapters.common import (
    AdapterError,
    build_qpos,
    load_motion_pkl,
    stride_for,
    stride_indices,
    xyzw_to_wxyz,
)
from evalkit.adapters.crosscheck import format_crosscheck
from evalkit.adapters.diagnostics import joint_limit_report, lag_alignment, near_constant_joints
from evalkit.adapters.human import load_human_npz
from evalkit.io import load_npz, save_npz
from evalkit.robot_config import RobotConfig, load_robot_config
from evalkit.synthetic import make_clip


# ---------- pure helpers (no mujoco) ----------
def test_quaternion_order_xyzw_to_wxyz():
    q = np.array([[0.1, 0.2, 0.3, 0.9]])
    np.testing.assert_array_equal(xyzw_to_wxyz(q), [[0.9, 0.1, 0.2, 0.3]])
    with pytest.raises(AdapterError):
        xyzw_to_wxyz(np.zeros((3, 3)))


def test_build_qpos_layout_and_checks():
    T = 4
    rot = np.tile([0.0, 0.0, np.sin(0.3), np.cos(0.3)], (T, 1))  # yaw, w last
    q = build_qpos(np.ones((T, 3)), rot, np.full((T, 29), 0.5))
    assert q.shape == (T, 36)
    np.testing.assert_allclose(q[0, 3:7], [np.cos(0.3), 0, 0, np.sin(0.3)])  # wxyz
    assert (q[:, :3] == 1).all() and (q[:, 7:] == 0.5).all()
    with pytest.raises(AdapterError, match="unit"):
        build_qpos(np.ones((T, 3)), np.full((T, 4), 2.0), np.zeros((T, 29)))
    with pytest.raises(AdapterError, match="inconsistent"):
        build_qpos(np.ones((T + 1, 3)), rot, np.zeros((T, 29)))


def test_stride_for_is_explicit_and_bounded():
    s = stride_for(59.94, 30.0)
    assert (
        s["stride"] == 2
        and s["output_fps"] == pytest.approx(29.97)
        and s["fps_rel_difference"] == pytest.approx(0.001)
    )
    assert stride_for(30.0, 30.0)["stride"] == 1
    with pytest.raises(AdapterError, match="integer stride"):
        stride_for(50.0, 30.0)
    with pytest.raises(AdapterError, match="tolerance"):
        stride_for(59.94, 30.0, rel_tol=1e-4)


def test_stride_indices_frame_mapping():
    idx = stride_indices(263, 2)  # GMR: 263 native frames
    assert len(idx) == 132 and idx[0] == 0 and idx[-1] == 262  # output frame i = native frame 2i
    assert len(stride_indices(264, 2)) == 132 and stride_indices(264, 2)[-1] == 262
    assert (stride_indices(132, 1) == np.arange(132)).all()


def write_pkl(path, **kw):
    d = {
        "fps": 59.94,
        "root_pos": np.zeros((5, 3)),
        "root_rot": np.tile([0, 0, 0, 1.0], (5, 1)),
        "dof_pos": np.linspace(0, 1, 5 * 29).reshape(5, 29),
        "local_body_pos": None,
        "link_body_list": None,
    }
    d.update(kw)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(d))
    return path


def test_load_motion_pkl_ok_and_refusals(tmp_path):
    m = load_motion_pkl(write_pkl(tmp_path / "p1.pkl"))
    assert m["fps"] == 59.94 and m["dof_pos"].shape == (5, 29) and m["n_dof_moving"] == 29
    with pytest.raises(AdapterError, match="hs_out"):
        load_motion_pkl(write_pkl(tmp_path / "hs_out" / "p1.pkl"))
    with pytest.raises(AdapterError, match="frozen"):
        load_motion_pkl(write_pkl(tmp_path / "f.pkl", dof_pos=np.ones((5, 29))))
    bad = tmp_path / "bad.pkl"
    bad.write_bytes(pickle.dumps({"fps": 30.0}))
    with pytest.raises(AdapterError, match="missing keys"):
        load_motion_pkl(bad)


def test_load_motion_pkl_refuses_arbitrary_classes(tmp_path):
    p = tmp_path / "evil.pkl"
    p.write_bytes(pickle.dumps({"fps": 1.0, "x": Path("/etc")}))  # a non-numpy class
    with pytest.raises(pickle.UnpicklingError, match="refusing"):
        load_motion_pkl(p)


def test_load_human_npz(tmp_path):
    a = np.zeros((6, 22, 3), dtype=np.float32)
    np.savez(tmp_path / "h.npz", global_joint_positions=a, height=np.float64(1.581))
    h = load_human_npz(tmp_path / "h.npz")
    assert (
        h["pos"].dtype == np.float64
        and h["pos"].shape == (6, 22, 3)
        and h["height"] == 1.581
        and h["dtype"] == "float32"
    )
    with pytest.raises(AdapterError, match="key"):
        load_human_npz(tmp_path / "h.npz", key="nope")
    np.savez(tmp_path / "n.npz", global_joint_positions=np.full((2, 22, 3), np.nan))
    with pytest.raises(AdapterError, match="NaN"):
        load_human_npz(tmp_path / "n.npz")
    (tmp_path / "hs_out").mkdir()
    np.savez(tmp_path / "hs_out" / "h.npz", global_joint_positions=a)
    with pytest.raises(AdapterError, match="hs_out"):
        load_human_npz(tmp_path / "hs_out" / "h.npz")


def test_joint_limit_report_observes_without_fixing():
    d = np.zeros((10, 3))
    d[:, 0] = 2.0
    d[3, 1] = -1.4
    names = ["a", "b", "c"]
    r = joint_limit_report(d, names, [-1, -1, -1], [0.81, 1, 1])
    assert r["n_joints_violating"] == 2 and r["max_violation_rad"] == pytest.approx(1.19)
    assert r["joints"][0] == {
        "joint": "a",
        "max_violation_rad": pytest.approx(1.19),
        "n_frames": 10,
        "frac_frames": 1.0,
        "side": "upper",
    }
    assert (
        r["joints"][1]["joint"] == "b"
        and r["joints"][1]["side"] == "lower"
        and r["joints"][1]["n_frames"] == 1
    )
    assert (d[:, 0] == 2.0).all()  # input untouched
    assert (
        joint_limit_report(d, names, [-1, -1, -1], [0.81, 1, 1], limited=[False, True, True])[
            "n_joints_violating"
        ]
        == 1
    )


def test_near_constant_joints_flags_a_pinned_joint():
    rng = np.random.default_rng(0)
    d = rng.normal(0, 0.5, (100, 3))
    d[:, 1] = -1.57 + rng.normal(0, 0.005, 100)
    out = near_constant_joints(d, ["a", "pinned", "c"])
    assert [o["joint"] for o in out] == ["pinned"] and out[0]["median_rad"] == pytest.approx(
        -1.57, abs=0.01
    )


def test_compare_qpos_is_sign_insensitive_for_quaternions():
    from evalkit.adapters.diagnostics import compare_qpos

    a = np.zeros((4, 10))
    a[:, 3] = 1.0
    a[:, 7:] = 0.5
    b = a.copy()
    b[:, 3:7] *= -1
    b[2, 8] += 0.1
    b[1, 0] += 0.02
    c = compare_qpos(a, b)
    assert (
        c["max_abs_base_quat"] == 0.0
        and c["max_abs_dof_rad"] == pytest.approx(0.1)
        and c["max_abs_base_pos_m"] == pytest.approx(0.02)
    )
    wrong = a.copy()
    wrong[:, 3:7] = [0, 0, 0, 1.0]  # xyzw read as wxyz
    assert compare_qpos(a, wrong)["max_abs_base_quat"] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        compare_qpos(a, a[:, :9])


def test_lag_alignment_finds_a_known_shift():
    t = np.linspace(0, 6, 120)
    human = 0.6 + 0.4 * np.sin(t)
    robot = np.roll(human, -2)  # robot frame t equals human frame t + 2
    a = lag_alignment(robot, human)
    assert a["best_lag_frames"] == 2 and a["mae_at_best_m"] < a["mae_at_zero_m"]
    assert lag_alignment(human, human)["best_lag_frames"] == 0
    with pytest.raises(ValueError):
        lag_alignment(np.zeros(3), np.zeros(4))


def test_lag_alignment_range_edge_and_clarity():
    t = np.linspace(0, 12, 200)
    human = 0.6 + 0.4 * np.sin(t)
    robot = np.roll(human, -6)  # robot frame t equals human frame t + 6
    narrow = lag_alignment(robot, human, max_lag=3)
    assert (
        narrow["best_lag_frames"] == 3
        and narrow["minimum_at_range_edge"]
        and not narrow["minimum_is_clear"]
    )
    maes = list(narrow["mae_by_lag_frames"].values())
    assert all(
        a >= b for a, b in zip(maes[3:], maes[4:], strict=False)
    )  # still falling at +3: the minimum lies beyond
    wide = lag_alignment(robot, human)  # default +-10
    assert (
        wide["best_lag_frames"] == 6
        and not wide["minimum_at_range_edge"]
        and wide["minimum_is_clear"]
    )
    assert wide["max_lag_frames"] == 10 and wide["improvement_vs_zero_rel"] > 0.5
    flat = lag_alignment(np.full(100, 0.5), np.full(100, 0.5))
    assert not flat["minimum_is_clear"] and flat["n_lags_within_5pct_of_best"] == 21
    scaled = lag_alignment(robot * 0.8, human, normalize=True)
    assert scaled["best_lag_frames"] == 6


def test_near_constant_joint_reports_when_it_sits_at_a_limit():
    rng = np.random.default_rng(1)
    d = rng.normal(0, 0.5, (100, 2))
    d[:, 1] = -1.57
    out = near_constant_joints(d, ["a", "hip_yaw"], lower=[-3, -1.57], upper=[3, 1.57])
    assert out[0]["joint"] == "hip_yaw" and out[0]["at_limit"] == "lower"
    assert (
        near_constant_joints(d, ["a", "hip_yaw"], lower=[-3, -2.7576], upper=[3, 2.7576])[0][
            "at_limit"
        ]
        is None
    )


def test_g1_keypoint_profiles_and_verified_targets():
    cfg = load_robot_config(ROOT / "configs" / "robots" / "g1.yaml")
    assert cfg.keypoint_profile == "anatomical" and cfg.profile_names() == [
        "anatomical",
        "gmr_targets",
        "omni_targets",
    ]
    assert cfg.keypoints["left_wrist"] == "left_wrist_yaw_link"
    assert cfg.keypoints["head"] == "head_point" and cfg.derived_links["head_point"] == {
        "parent": "torso_link",
        "offset_m": (0.0, 0.0, 0.4),
    }
    assert (
        cfg.foot_sole_offset_m is None
        and "left_rubber_hand" in cfg.emit_links
        and "head_link" not in cfg.emit_links
    )
    assert cfg.body_aliases["left_rubber_hand"] == ("left_rubber_hand_link",)
    assert (
        cfg.keypoints["right_shoulder"] == "right_shoulder_roll_link"
    )  # closest to the scaled human width (measured)
    gmr = cfg.with_profile("gmr_targets")
    assert (
        gmr.keypoints["right_shoulder"] == "right_shoulder_yaw_link"
        and gmr.keypoints["left_wrist"] == "left_wrist_yaw_link"
    )
    omni = cfg.with_profile("omni_targets")
    assert (
        omni.keypoints["left_wrist"] == "left_rubber_hand"
        and omni.keypoints["left_shoulder"] == "left_shoulder_roll_link"
    )
    assert omni.keypoints["pelvis"] == "pelvis" and omni.keypoint_profile == "omni_targets"
    assert cfg.with_profile("anatomical") is cfg
    with pytest.raises(ValueError, match="not defined"):
        cfg.with_profile("nope")


def test_provenance_roundtrips_through_npz_and_is_validated(tmp_path):
    import dataclasses

    from evalkit.schema import SchemaError

    c = dataclasses.replace(make_clip(), provenance=json.dumps({"stride": 2}))
    assert json.loads(load_npz(save_npz(c, tmp_path / "a.npz")).provenance) == {"stride": 2}
    assert load_npz(save_npz(make_clip(), tmp_path / "b.npz")).provenance == ""
    with pytest.raises(SchemaError, match="JSON"):
        dataclasses.replace(make_clip(), provenance="not json")


def test_crosscheck_names_definitions_and_claims_nothing():
    cfg = load_robot_config(ROOT / "configs" / "robots" / "synthetic.yaml")
    text = format_crosscheck({"robot1": {"skating": 0.25, "note": "x"}}, make_clip(), cfg)
    assert "EXISTING metrics.json" in text and "robot1.skating" in text and "0.25" in text
    assert (
        "imitates 'skating > 5 cm/s'" in text and "imitates 'penetration share over 1 cm'" in text
    )
    assert "No equivalence is claimed" in text and "no snapping" in text


# ---------- FK and end-to-end on a miniature G1-like MJCF (needs mujoco) ----------
mujoco = pytest.importorskip("mujoco")

from evalkit.adapters import convert_for_method, fk  # noqa: E402
from evalkit.adapters.verify import format_verify, verify_clip  # noqa: E402
from evalkit.cli import main  # noqa: E402
from evalkit.runner import run_clip  # noqa: E402
from evalkit.scenarios.scenario import load_scenario  # noqa: E402

INERT = '<inertial pos="0 0 0" mass="1" diaginertia="0.01 0.01 0.01"/>'
FOOT = "".join(
    f'<geom type="sphere" size="0.005" pos="{x} {y} -0.03"/>'
    for x, y in ((-0.05, 0.025), (-0.05, -0.025), (0.12, 0.03), (0.12, -0.03))
)


def leg(side, y):
    return f"""<body name="{side}_hip_pitch_link" pos="0 {y} 0">{INERT}
      <joint name="{side}_hip_pitch_joint" axis="0 1 0" range="-2.5 2.8"/>
      <body name="{side}_knee_link" pos="0 0 -0.4">{INERT}<joint name="{side}_knee_joint" axis="0 1 0" range="0 2.8"/>
        <body name="{side}_ankle_roll_link" pos="0 0 -0.4">{INERT}<joint name="{side}_ankle_roll_joint" axis="1 0 0" range="-0.26 0.26"/>{FOOT}</body>
      </body></body>"""  # noqa: E501 (embedded fixture source kept verbatim)


def arm(side, y):
    return f"""<body name="{side}_shoulder_yaw_link" pos="0 {y} 0.25">{INERT}<joint name="{side}_shoulder_joint" axis="0 1 0" range="-3 3"/>
      <body name="{side}_elbow_link" pos="0 0 -0.25">{INERT}<joint name="{side}_elbow_joint" axis="0 1 0" range="-1 2"/>
        <body name="{side}_wrist_yaw_link" pos="0 0 -0.2">{INERT}<joint name="{side}_wrist_joint" axis="0 0 1" range="-1.5 1.5"/></body>
      </body></body>"""  # noqa: E501 (embedded fixture source kept verbatim)


MINI_XML = f"""<mujoco model="mini"><worldbody>
  <body name="pelvis" pos="0 0 0.9">{INERT}<freejoint/>
    {leg("left", 0.1)}{leg("right", -0.1)}
    <body name="torso_link" pos="0 0 0.2">{INERT}<joint name="waist_yaw_joint" axis="0 0 1" range="-2.6 2.6"/>
      <body name="head_link" pos="0 0 0.5"/>
      <body name="head_mocap" pos="0 0 0.6"/>
      {arm("left", 0.2)}{arm("right", -0.2)}
    </body>
  </body></worldbody></mujoco>"""  # noqa: E501 (embedded fixture source kept verbatim)
N_DOF = 13
CFG = RobotConfig(
    robot="mini",
    foot_links=("left_ankle_roll_link", "right_ankle_roll_link"),
    derived_links={"head_point": {"parent": "torso_link", "offset_m": (0.0, 0.0, 0.4)}},
    body_aliases={"left_rubber_hand": ("left_rubber_hand_link",)},
    keypoints={
        "pelvis": "pelvis",
        "head": "head_point",
        "left_shoulder": "left_shoulder_yaw_link",
        "right_shoulder": "right_shoulder_yaw_link",
        "left_elbow": "left_elbow_link",
        "right_elbow": "right_elbow_link",
        "left_wrist": "left_wrist_yaw_link",
        "right_wrist": "right_wrist_yaw_link",
        "left_ankle": "left_ankle_roll_link",
        "right_ankle": "right_ankle_roll_link",
    },
)


@pytest.fixture
def mjcf(tmp_path):
    p = tmp_path / "mini.xml"
    p.write_text(MINI_XML)
    return p


def test_fk_matches_hand_computed_positions(mjcf):
    m = fk.load_model(mjcf)
    assert m.nq == 7 + N_DOF and fk.joint_info(m)["names"][0] == "left_hip_pitch_joint"
    names = fk.body_names(m)
    assert "head_mocap" not in names and "world" not in names and "left_ankle_roll_link" in names
    q = np.zeros((2, m.nq))
    q[:, :3] = (1, 2, 3)
    q[:, 3] = 1.0
    q[1, 7] = np.pi / 2  # left hip pitch +90 deg about y
    p = fk.fk_positions(m, q, ["pelvis", "left_ankle_roll_link"])
    np.testing.assert_allclose(p[0, 0], [1, 2, 3], atol=1e-12)
    np.testing.assert_allclose(p[0, 1], [1, 2.1, 2.2], atol=1e-12)  # straight leg down
    np.testing.assert_allclose(
        p[1, 1], [0.2, 2.1, 3.0], atol=1e-12
    )  # leg swung forward-back by 0.8 m
    with pytest.raises(AdapterError, match=r"\(T,20\)"):
        fk.fk_positions(m, np.zeros((2, 36)), ["pelvis"])
    with pytest.raises(AdapterError, match="not in the MJCF"):
        fk.fk_positions(m, q, ["nope"])


def test_sole_z_uses_real_geometry_not_an_upright_assumption(mjcf):
    m = fk.load_model(mjcf)
    q = np.zeros((2, m.nq))
    q[:, :3] = (0, 0, 1.0)
    q[:, 3] = 1.0
    th = 0.2
    q[1, 7 + 2] = th  # left ankle roll about x
    origin = fk.fk_positions(m, q, ["left_ankle_roll_link"])[:, 0, 2]
    sole = fk.foot_sole_z(m, q, ["left_ankle_roll_link", "right_ankle_roll_link"])
    assert origin[0] - sole[0, 0] == pytest.approx(0.035)  # upright: 0.03 + 0.005
    assert origin[1] - sole[1, 0] == pytest.approx(
        0.005 + 0.03 * (np.sin(th) + np.cos(th))
    )  # rolled: larger
    assert origin[1] - sole[1, 0] > 0.035 + 1e-3
    with pytest.raises(AdapterError, match="no sphere geoms"):
        fk.foot_sole_z(m, q, ["head_link"])


def make_run(
    tmp_path, method="gmr", fps=59.94, T=21, meta_frames=None, yaw=0.0, root_z=0.9, jump_at=None
):
    root = tmp_path / "runs"
    d = root / "777" / "g1" / method
    rng = np.random.default_rng(3)
    dof = np.zeros((T, N_DOF))
    dof[:, 6:] = rng.normal(
        0, 0.2, (T, N_DOF - 6)
    )  # legs (first 6) stay straight, so feet stay upright
    for pid in ("p1", "p2"):
        rp = np.tile([0.0, 0.0, root_z], (T, 1))
        if jump_at is not None and pid == "p1":
            rp[jump_at + 1 :, 0] = (
                # the root (and so the feet) jumps 10 cm between native frames jump_at and jump_at+1
                0.1
            )
        write_pkl(
            d / f"{pid}.pkl",
            fps=fps,
            root_pos=rp,
            root_rot=np.tile([0, 0, np.sin(yaw / 2), np.cos(yaw / 2)], (T, 1)),
            dof_pos=dof,
        )
    (d / "meta.json").write_text(
        json.dumps(
            {
                "method": method,
                "fps": fps,
                "frames": {"p1": meta_frames or T, "p2": meta_frames or T},
                "pipeline": {
                    "options": {"sticking": "on"},
                    "p1_model_loaded": "models/g1/g1_29dof.xml",
                    "steps": [
                        {
                            "label": "holosoma partner retarget p2",
                            "cmd": "/usr/bin/python /x/holosoma_partner_retarget.py --a b",
                            "returncode": 0,
                        }
                    ],
                },
            }
        )
    )
    return root


def make_human(tmp_path, n):
    c = make_clip(T=n)
    for pid, arr in (("p1", c.pos_h1), ("p2", c.pos_h2)):
        np.savez(
            tmp_path / f"777_{pid}.npz",
            global_joint_positions=arr.astype(np.float32),
            height=np.float64(1.581),
        )
    return tmp_path / "777_p1.npz", tmp_path / "777_p2.npz"


def convert(tmp_path, mjcf, method="gmr", **kw):
    root = make_run(
        tmp_path,
        method,
        **{
            k: v
            for k, v in kw.items()
            if k in ("fps", "T", "meta_frames", "yaw", "root_z", "jump_at")
        },
    )
    n = kw.get("human_frames", 11)
    h1, h2 = make_human(tmp_path, n)
    return convert_for_method(
        method,
        runs_root=root,
        clip_id=777,
        mjcf=mjcf,
        human_p1=h1,
        human_p2=h2,
        human_fps=kw.get("human_fps", 30.0),
        cfg=CFG,
        trim_human_tail=kw.get("trim_human_tail", 0),
    )


def test_derived_head_point_is_parent_origin_plus_rotated_offset(mjcf):
    m = fk.load_model(mjcf)
    q = np.zeros((1, m.nq))
    q[0, 3] = 1.0
    q[0, :3] = (1, 2, 3)
    q[0, 7 + 6] = np.pi / 2  # waist yaw (7th dof) +90 deg about z
    pos, names = fk.fk_links(
        m,
        q,
        ["torso_link"],
        derived={"head_point": {"parent": "torso_link", "offset_m": (0.1, 0.0, 0.4)}},
    )
    assert names == ("torso_link", "head_point")
    np.testing.assert_allclose(
        pos[0, 1] - pos[0, 0], [0.0, 0.1, 0.4], atol=1e-12
    )  # R_z(90) @ (0.1, 0, 0.4)
    # head_mocap is an ordinary rigid child of torso_link (mocapid -1): its FK equals the derived
    # point
    assert m.body_mocapid[m.body("head_mocap").id] == -1
    both, _ = fk.fk_links(
        m,
        q,
        ["torso_link", "head_mocap"],
        derived={"head_point": {"parent": "torso_link", "offset_m": (0.0, 0.0, 0.6)}},
    )
    np.testing.assert_allclose(both[0, 1], both[0, 2], atol=1e-12)


def test_body_aliases_and_foot_spheres_on_child_bodies(tmp_path):
    xml = MINI_XML.replace(FOOT, "").replace(
        '<body name="left_ankle_roll_link" pos="0 0 -0.4">',
        '<body name="left_ankle_roll_link" pos="0 0 -0.4"><body '
        'name="left_rubber_hand_link" pos="0 0 0.1"/>'
        '<body name="sph1" pos="0.12 0.03 -0.03"><geom type="sphere" size="0.005"/></body>'
        '<body name="sph2" pos="0.14 0 -0.03"><geom type="sphere" size="0.005"/></body>',
    )
    xml = xml.replace("{}", "")
    p = tmp_path / "child.xml"
    p.write_text(xml)
    m = fk.load_model(p)
    assert (
        fk.resolve_body(m, "left_rubber_hand", {"left_rubber_hand": ("left_rubber_hand_link",)})
        == "left_rubber_hand_link"
    )
    with pytest.raises(AdapterError, match="not in the MJCF"):
        fk.resolve_body(m, "left_rubber_hand", {})
    q = np.zeros((1, m.nq))
    q[0, 3] = 1.0
    q[0, 2] = 1.0
    sole = fk.foot_sole_z(m, q, ["left_ankle_roll_link"])  # spheres live on CHILD bodies
    origin = fk.fk_positions(m, q, ["left_ankle_roll_link"])[0, 0, 2]
    assert origin - sole[0, 0] == pytest.approx(0.035)


def test_gmr_convert_stride2_records_everything(tmp_path, mjcf):
    c = convert(tmp_path, mjcf)  # 21 native frames at 59.94 -> 11 frames at 29.97
    assert (c.n_frames, c.source, c.method, c.robot, c.clip_id) == (
        11,
        "reference",
        "gmr",
        "g1",
        "777",
    )
    assert (
        c.fps == pytest.approx(29.97)
        and "head_mocap" not in c.link_names
        and c.link_names[-1] == "head_point"
    )
    assert (
        c.sole_z_r1.shape == (11, 2)
        and json.loads(c.provenance)["derived_links"]["head_point"]["parent"] == "torso_link"
    )
    assert c.qpos_r1.shape == (11, 20) and c.pos_r1.shape == (11, len(c.link_names), 3)
    p = json.loads(c.provenance)
    assert (
        p["stride"] == 2
        and p["robot_frames_native"] == 21
        and p["robot_frames_used"] == {"first": 0, "last": 20, "n": 11}
    )
    assert p["fps_rel_difference"] == pytest.approx(0.001) and p["human_fps_declared"] == 30.0
    assert "output frame i = native frame i*2" in p["resample"] and "ASSUMED" in p["frame0_mapping"]
    assert p["floor_height_m"] == 0.0 and p["floor_snap"] == "none" and p["smoothing"] == "none"
    assert (
        p["human_source"]["key"] == "global_joint_positions"
        and p["human_source"]["height_p1"] == 1.581
    )
    assert (
        p["meta"]["options"] == {"sticking": "on"}
        and p["meta"]["p1_model_loaded"] == "models/g1/g1_29dof.xml"
    )
    assert p["meta"]["steps"] == [
        {
            "label": "holosoma partner retarget p2",
            "script": "holosoma_partner_retarget.py",
            "returncode": 0,
        }
    ]
    assert p["observations"]["robot1"]["n_dof_moving"] == N_DOF - 6 and p["warnings"] == []


def test_convert_applies_quaternion_order_and_no_smoothing(tmp_path, mjcf):
    c = convert(tmp_path, mjcf, yaw=np.pi / 2)
    np.testing.assert_allclose(
        c.qpos_r1[0, 3:7], [np.cos(np.pi / 4), 0, 0, np.sin(np.pi / 4)]
    )  # wxyz
    i = c.link_index("left_hip_pitch_link")
    # base yawed +90 deg about z: the left hip offset (0, 0.1, 0) becomes (-0.1, 0, 0)
    np.testing.assert_allclose(
        c.pos_r1[0, i] - c.pos_r1[0, c.link_index("pelvis")], [-0.1, 0, 0], atol=1e-9
    )
    np.testing.assert_array_equal(
        c.qpos_r1[:, 7:], make_run_dof(tmp_path)[::2]
    )  # strided, untouched


def make_run_dof(tmp_path):
    return pickle.loads((tmp_path / "runs" / "777" / "g1" / "gmr" / "p1.pkl").read_bytes())[
        "dof_pos"
    ]


def test_omni_stride1_and_family_dispatch(tmp_path, mjcf):
    c = convert(tmp_path, mjcf, method="omni_sticking-off", fps=30.0, T=11)
    assert c.fps == 30.0 and c.n_frames == 11 and c.method == "omni_sticking-off"
    assert json.loads(c.provenance)["resample"] == "none"
    with pytest.raises(ValueError, match="no adapter"):
        convert_for_method(
            "bogus", runs_root=tmp_path, clip_id=1, mjcf=mjcf, human_p1=1, human_p2=2
        )


def test_convert_refuses_silent_mismatches(tmp_path, mjcf):
    with pytest.raises(AdapterError, match="not trimming"):
        convert(tmp_path, mjcf, human_frames=10)
    with pytest.raises(AdapterError, match="meta.json says"):
        convert(tmp_path, mjcf, meta_frames=99)
    with pytest.raises(AdapterError, match="integer stride"):
        convert(tmp_path, mjcf, fps=50.0)
    with pytest.raises(AdapterError, match="hs_out"):
        from evalkit.adapters.runs import run_dir

        run_dir(tmp_path / "hs_out", 1, "gmr")


def test_verify_reports_raw_foot_heights_and_sole_offset(tmp_path, mjcf):
    c = convert(tmp_path, mjcf)
    v = verify_clip(c, CFG, mjcf)
    f = v["foot_heights_raw"]["robot1"]
    assert f["origin_z_m"]["median"] == pytest.approx(
        0.1, abs=1e-9
    )  # legs straight: ankle origin at 0.1
    assert f["origin_minus_sole_m"] == {
        "min": pytest.approx(0.035),
        "median": pytest.approx(0.035),
        "max": pytest.approx(0.035),
    }
    assert (
        f["stored_sole_z_matches_recomputed"] is True and v["height"]["ratio_robot_over_human"] > 0
    )
    assert f["n_frames_origin_below_floor"] == 0
    assert v["human_keypoint_check"][0]["ok"] and v["robot_keypoint_check"][0]["ok"]
    for k in ("raw_metres", "scale_normalised"):
        assert v["alignment_right_wrist_distance"][k]["mae_by_lag_frames"].keys() == set(
            range(-10, 11)
        )
    text = format_verify(v)
    for needle in (
        "FOOT HEIGHTS",
        "true sole z",
        "KEYPOINT SEGMENT",
        "HEIGHT RATIO",
        "DERIVED POINTS",
        "SKATING PEAK",
        "ALIGNMENT",
        "RESAMPLE",
        "FRAME 0",
        "OBSERVATION robot1",
        "JOINT LIMITS FROM",
    ):
        assert needle in text


def test_converted_clip_runs_through_the_metrics(tmp_path, mjcf):
    c = convert(tmp_path, mjcf)
    r = run_clip(c, load_scenario("handshake"), CFG)
    assert r["meta"]["source"] == "reference" and r["meta"]["floor_height_m"] == 0.0
    assert r["meta"]["provenance"]["stride"] == 2 and r["meta"]["keypoint_profile"] == "anatomical"
    assert r["meta"]["keypoint_links"]["left_wrist"] == "left_wrist_yaw_link"
    f = r["whole_clip"]["foot_floor_penetration"]["robot1"]
    assert (
        f["secondary_pdf_literal_link_origin"]["max_depth_cm"] == 0.0
        and f["headline_true_sole"]["max_depth_cm"] == 0.0
    )
    assert (
        "secondary_fixed_offset" not in f
        and r["meta"]["foot_height_primary"] == "true per-frame sole z"
    )
    assert (
        "pdf_literal_link_origin"
        in r["whole_clip"]["foot_skating"]["robot1"]["secondary_diagnostics"]
    )


def mini_yaml():
    return (
        "robot: g1\nfoot_links: [left_ankle_roll_link, "
        "right_ankle_roll_link]\nfoot_sole_offset_m: null\n"
        "keypoints: " + json.dumps(CFG.keypoints) + "\n"
        "derived_links: {head_point: {parent: torso_link, offset_m: [0.0, 0.0, 0.4]}}\n"
    )


def test_cli_convert_verify_and_crosscheck(tmp_path, mjcf, capsys):
    root = make_run(tmp_path)
    h1, h2 = make_human(tmp_path, 11)
    hs = root / "777" / "g1" / "omni" / "work" / "hs_data"
    hs.mkdir(parents=True)
    (tmp_path / "777_p1.npz").rename(hs / "777_p1.npz")
    (tmp_path / "777_p2.npz").rename(hs / "777_p2.npz")
    out = tmp_path / "common"
    cfgp = tmp_path / "mini.yaml"
    cfgp.write_text(mini_yaml())
    assert (
        main(
            [
                "convert",
                "--clip",
                "777",
                "--method",
                "gmr",
                "--runs-root",
                str(root),
                "--mjcf",
                str(mjcf),
                "--out",
                str(out),
                "--robot-config",
                str(cfgp),
            ]
        )
        == 0
    )
    assert "11 frames at 29.9700 fps" in capsys.readouterr().out and (out / "777_gmr.npz").is_file()
    assert (
        main(
            [
                "verify-adapter",
                "--clip-npz",
                str(out / "777_gmr.npz"),
                "--mjcf",
                str(mjcf),
                "--robot-config",
                str(cfgp),
                "--json",
                str(tmp_path / "v.json"),
            ]
        )
        == 0
    )
    assert "FOOT HEIGHTS" in capsys.readouterr().out
    raw = tmp_path / "raw.npz"
    np.savez(raw, qpos=load_npz(out / "777_gmr.npz").qpos_r1)
    assert (
        main(
            [
                "verify-adapter",
                "--clip-npz",
                str(out / "777_gmr.npz"),
                "--mjcf",
                str(mjcf),
                "--robot-config",
                str(cfgp),
                "--raw-qpos",
                str(raw),
            ]
        )
        == 0
    )
    assert "max_abs_base_quat 0" in capsys.readouterr().out
    json.loads((tmp_path / "v.json").read_text())
    (tmp_path / "m.json").write_text(json.dumps({"skating": {"p1": 0.1}}))
    assert (
        main(
            [
                "crosscheck",
                "--clip-npz",
                str(out / "777_gmr.npz"),
                "--metrics-json",
                str(tmp_path / "m.json"),
                "--robot-config",
                str(cfgp),
            ]
        )
        == 0
    )
    assert "No equivalence is claimed" in capsys.readouterr().out


def test_verify_reports_the_skating_peak_with_native_context(tmp_path, mjcf):
    # root (and feet) jump 10 cm between native frames 8 and 9; stride 2 puts that inside resampled
    # step 4
    c = convert(
        tmp_path, mjcf, root_z=0.83, jump_at=8
    )  # ankle origin 3 cm up, sole below the floor
    v = verify_clip(c, CFG, mjcf)
    pk = v["skating_peak"]["robot1.primary_sole_height"]
    assert pk["frame"] == 4 and pk["one_frame_spike"] is True and pk["foot"] in CFG.foot_links
    assert pk["speed_cm_s"] == pytest.approx(0.1 * 29.97 * 100, rel=1e-6)
    n = pk["native"]
    assert n["resampled_frame_spans_native"] == [8, 10] and n["native_fps"] == 59.94
    assert n["native_speeds_cm_s"][8] == pytest.approx(
        0.1 * 59.94 * 100, rel=1e-6
    )  # the whole jump in ONE native step
    assert n["native_speeds_cm_s"][9] == pytest.approx(0, abs=1e-6)
    assert (
        "robot1.pdf_literal_origin_height" in v["skating_peak"]
        and v["skating_peak"]["robot2.primary_sole_height"] is not None
    )
    assert "ONE-FRAME SPIKE: True" in format_verify(v)


def test_compare_models_flags_range_and_origin_differences(tmp_path, mjcf):
    from evalkit.adapters.modelcheck import compare_models, format_compare

    b = tmp_path / "b.xml"
    b.write_text(
        MINI_XML.replace('range="-2.5 2.8"', 'range="-2.7 2.8"', 1).replace(
            '<body name="left_shoulder_yaw_link" pos="0 0.2 0.25">',
            '<body name="left_shoulder_yaw_link" pos="0 0.2 0.26">',
        )
    )
    r = compare_models(mjcf, b)
    assert [d["joint_a"] for d in r["joint_differences"]] == ["left_hip_pitch_joint"]
    over = {x["a"] for x in r["bodies"] if x["random_pose_max_mm"] > 1.0}
    assert over == {
        "left_shoulder_yaw_link",
        "left_elbow_link",
        "left_wrist_yaw_link",
    }  # the 1 cm shift and its descendants
    assert r["match_within_tol"] is False and "DIFFER" in format_compare(r)
    same = compare_models(mjcf, mjcf)
    assert (
        same["match_within_tol"]
        and same["joint_differences"] == []
        and "agree" in format_compare(same)
    )


def test_cli_verify_all_one_command(tmp_path, mjcf, capsys):
    root = make_run(tmp_path)
    make_human(tmp_path, 11)
    hs = root / "777" / "g1" / "omni" / "work" / "hs_data"
    hs.mkdir(parents=True)
    (tmp_path / "777_p1.npz").rename(hs / "777_p1.npz")
    (tmp_path / "777_p2.npz").rename(hs / "777_p2.npz")
    (root / "777" / "g1" / "gmr" / "metrics.json").write_text(json.dumps({"p1_min": -0.145}))
    cfgp = tmp_path / "mini.yaml"
    cfgp.write_text(mini_yaml())
    assert (
        main(
            [
                "verify-all",
                "--clip",
                "777",
                "--methods",
                "gmr",
                "--runs-root",
                str(root),
                "--mjcf-gmr",
                str(mjcf),
                "--mjcf-omni",
                str(mjcf),
                "--robot-config",
                str(cfgp),
                "--out",
                str(tmp_path / "c"),
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    for needle in (
        "FK and joint limits from",
        "FOOT HEIGHTS",
        "HEIGHT RATIO",
        "SKATING PEAK",
        "EXISTING metrics.json",
        "TRUE SOLE z",
        "MODEL COMPARISON",
        "agree",
    ):
        assert needle in out
    assert (tmp_path / "c" / "777_gmr.npz").is_file()
