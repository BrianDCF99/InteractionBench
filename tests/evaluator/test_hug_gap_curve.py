"""The hug hand-gap curve (tools/export_gap_curves.py): the closest of the four wrist pairs per
frame, for the human and each robot."""

import json
import os
import types
from pathlib import Path

import numpy as np
import pytest
from test_metrics_page import X, _loader  # noqa: F401  (the exporter module, loaded once)

T = 40


def _hug_clip(seed):
    from evalkit.keypoints import DEFAULT_HUMAN_KEYPOINTS
    from evalkit.robot_config import find_robot_config

    cfg = find_robot_config("g1")
    names = tuple(
        dict.fromkeys([*cfg.keypoints.values(), "left_wrist_yaw_link", "right_wrist_yaw_link"])
    )
    rng = np.random.default_rng(seed)
    Jh = max(DEFAULT_HUMAN_KEYPOINTS.values()) + 1
    return (
        types.SimpleNamespace(
            fps=30.0,
            n_frames=T,
            link_names=names,
            pos_h1=rng.normal(size=(T, Jh, 3)),
            pos_h2=rng.normal(size=(T, Jh, 3)),
            pos_r1=rng.normal(size=(T, len(names), 3)),
            pos_r2=rng.normal(size=(T, len(names), 3)),
        ),
        names,
        cfg,
    )


def _hug_report(tmp_path, wrong=0.0):
    clips, runs = {}, []
    for k, v in enumerate(("gmr", "omni")):
        clip, names, cfg = _hug_clip(11 + k)
        clips[v] = clip
        ia, ib = names.index("left_wrist_yaw_link"), names.index("right_wrist_yaw_link")
        d = np.stack(
            [
                np.linalg.norm(clip.pos_r1[:, a] - clip.pos_r2[:, b], axis=-1)
                for a in (ia, ib)
                for b in (ia, ib)
            ]
        ).min(0)  # independent numpy: closest of 4 pairs
        meta = {
            "clip_id": "1137",
            "method": v,
            "robot": "g1",
            "source": "reference",
            "fps": 30.0,
            "n_frames": T,
            "scenario": "hug",
            "height_ratio_robot_over_human": 0.8,
            "height_ratio_source": "fixed: synthetic",
            "hand_offset_m": {kk: [float(x) for x in o] for kk, o in cfg.hand_offset_m.items()},
        }
        runs.append(
            {
                "clip_id": "1137",
                "variant": v,
                "keypoint_profile": "anatomical",
                "tags": {},
                "origin": {},
                "verified": {},
                "result": {
                    "meta": meta,
                    "scenario": {"windows": [[0, T]]},
                    "in_window": {},
                    "warnings": [],
                    "hand_gap_definitions": {
                        "wrist_link": {"in_window": {"robot_mean_m": float(d.mean()) + wrong}}
                    },
                },
            }
        )
    p = tmp_path / "in" / "report.json"
    p.parent.mkdir(exist_ok=True)
    p.write_text(json.dumps(runs))
    return p, clips


def test_hug_curve_is_the_closest_wrist_pair_and_reproduces_the_stored_mean(tmp_path):
    p, clips = _hug_report(tmp_path)
    site = tmp_path / "site"
    out = X.export(
        p, clips_config=None, out=site / "g", load=_loader(clips), site=site, echo=lambda s: None
    )
    d = json.loads(out.read_text())
    # the hug export carries its schema too, first
    assert d["schema"] == "interaction-eval.gap-curves.v1" and d["schema_version"] == 1
    assert list(d)[:2] == ["schema", "schema_version"]
    assert (
        d["metric"] == "hand_gap_wrist_min4_hug"
        and d["unit"] == "cm"
        and d["pairs"] == ["left-left", "left-right", "right-left", "right-right"]
    )
    clip, names, _ = _hug_clip(11)
    ia, ib = names.index("left_wrist_yaw_link"), names.index("right_wrist_yaw_link")
    four = (
        np.stack(
            [
                np.linalg.norm(clip.pos_r1[:, a] - clip.pos_r2[:, b], axis=-1)
                for a in (ia, ib)
                for b in (ia, ib)
            ]
        )
        * 100
    )
    assert (
        np.allclose(d["candidates"]["gmr"]["values"], four.min(0), atol=1e-6)
        and d["candidates"]["gmr"]["pair_idx"] == four.argmin(0).tolist()
    )
    for v in ("gmr", "omni"):
        s = d["self_check"][v]
        assert abs(s["mean_over_window_cm"] - s["stored_in_report_cm"]) <= 1e-6 * abs(
            s["stored_in_report_cm"]
        )
    assert (
        d["threshold_cm"] == 20.0
        and "shipped hug default" in d["threshold_source"]
        and "guess" in d["threshold_source"]
    )
    assert len(d["human_raw"]) == T and len(d["human_pair_idx"]) == T
    assert {
        "clip_id",
        "unit",
        "fps",
        "pair",
        "human_raw",
        "human_scaled",
        "candidates",
        "threshold_cm",
        "threshold_source",
        "rule",
        "alignment",
        "self_check",
    } <= set(d)  # every handshake key is there


def test_hug_curve_refuses_a_series_that_does_not_reproduce_the_report(tmp_path):
    p, clips = _hug_report(tmp_path, wrong=0.01)  # 1 cm off
    site = tmp_path / "site"
    with pytest.raises(X.ExportError, match="nothing was written"):
        X.export(p, out=site / "g", load=_loader(clips), site=site, echo=lambda s: None)
    assert not (site / "g").exists()


def test_handshake_curve_gains_pair_keys_and_keeps_the_old_ones(tmp_path):
    from test_metrics_page import _syn_report

    p, clips = _syn_report(tmp_path)
    site = tmp_path / "site"
    d = json.loads(
        X.export(p, out=site / "h", load=_loader(clips), site=site, echo=lambda s: None).read_text()
    )
    assert d["metric"] == "hand_gap_wrist_rr_handshake" and set(
        d["candidates"]["gmr"]["pair_idx"]
    ) == {3}  # right wrist to right wrist
    assert {
        "human_raw",
        "human_scaled",
        "candidates",
        "threshold_cm",
        "threshold_source",
        "rule",
        "alignment",
        "self_check",
        "pair",
    } <= set(d)


@pytest.mark.external_assets
@pytest.mark.parametrize("method", ["gmr", "omni"])
def test_hug_curve_on_clip_1137_equals_the_stored_hand_gap(method):
    # EVALKIT_DEMO_WORK: the folder holding the demo's results/1137/report.json and
    # data/common/1137_<method>.npz (licensed, local)
    work = os.environ.get("EVALKIT_DEMO_WORK")
    if not work:
        pytest.skip(
            "set EVALKIT_DEMO_WORK to the folder with results/1137 and "
            "data/common (licensed InterHuman-derived data)"
        )
    rep, npz = (
        Path(work) / "results" / "1137" / "report.json",
        Path(work) / "data" / "common" / f"1137_{method}.npz",
    )
    if not (rep.is_file() and npz.is_file()):
        pytest.skip(
            f"EVALKIT_DEMO_WORK has no results/1137/report.json or data/common/1137_{method}.npz"
        )
    from evalkit.io import load_npz
    from evalkit.robot_config import find_robot_config

    clip = load_npz(npz)
    _, dr, _, _ = X.hug_gap_cm(clip, find_robot_config(clip.robot))
    res = next(
        r["result"]
        for r in json.loads(rep.read_text())
        if r["variant"] == method and r["keypoint_profile"] == "anatomical"
    )
    stored = res["hand_gap_definitions"]["wrist_link"]["in_window"]["robot_mean_m"] * 100
    a, b = res["scenario"]["windows"][0]
    assert dr[a:b].mean() == pytest.approx(stored, rel=1e-6)
