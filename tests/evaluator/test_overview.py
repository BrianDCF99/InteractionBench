import json

from evalkit.io import save_npz
from evalkit.overview_site import PD_NOTE, build_overview
from evalkit.synthetic import make_clip


def test_overview_data_reports_presence_and_missing_series(tmp_path):
    save_npz(
        make_clip(clip_id="377", method="omni", T=120, contact_frames=(40, 80)),
        tmp_path / "377_omni.npz",
    )
    runs = tmp_path / "runs" / "377" / "g1" / "gmr"
    (runs / "pd_scored").mkdir(parents=True)
    (runs / "p1.pkl").write_bytes(b"x")
    (runs / "pd_scored" / "physics_stats.json").write_text("{}")
    msgs, out = [], tmp_path / "site"
    out.mkdir()
    manifest = {"clips": {}}  # no per-frame series available
    p = build_overview(
        manifest, out, tmp_path / "runs", str(tmp_path), None, None, None, echo=msgs.append
    )
    d = json.loads(p.read_text().removeprefix("window.OVERVIEW = ").rstrip(";\n"))
    c = d["clips"]["377"]
    assert (
        c["check"]["status"] == "ok"
        and c["check"]["windows"][0]["start"] == 40
        and c["check"]["success"]["success"] is True
    )
    g = c["methods"]["gmr"]
    assert (
        g["kinematic"]["files"]["p1.pkl"] is True
        and g["kinematic"]["files"]["p2.pkl"] is False
        and g["kinematic"]["scored"] is False
    )
    assert (
        g["pd"]["present"] is True
        and g["pd"]["files"]["pd_scored/pd_trajectory.npz"] is False
        and g["pd"]["root_pinned"] is True
    )
    assert (
        c["methods"]["omni"]["pd"]["present"] is False
        and "series" not in c
        and c["grouped"] is None
        and c["composite"] is None
    )
    assert (
        any("clip 377: no series" in m for m in msgs)
        and "NOT APPLICABLE" in PD_NOTE
        and d["pd_note"] == PD_NOTE
    )
    assert (
        d["clips"]["1137"]["check"]["status"] == "missing"
    )  # no npz for it here: said, not invented
