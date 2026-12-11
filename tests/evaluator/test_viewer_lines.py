"""The metric distance line of the embedded Godot viewer (third_party/ib_viewer/viewer.patch): a
neutral 3D line between two named bodies of the two actors with its
length in cm, from the poses of the replay frame being shown.

* what the build writes from the model (measure.json: wrist bodies, palm sites and their offsets),
always runs;
* the patched viewer itself, run natively with Godot headless (`--measure SPEC --measure-dump`
prints the measurement of every frame): distances, the closest hug pair,
  the palm point, the label text against the page's fmt(), the after-the-fall mark. These need the
  InteractionBench checkout and a Godot 4.4.1 executable (IB_REPO and
  GODOT, both required settings) and skip without them;
* the label against the evaluator's own series for the same replay frames, on a made-up clip, and
on the local real runs (IB_RUNS) when present.
"""

import json
import math
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from evaluator_paths import PKG as ROOT
from evaluator_paths import REPO

from evalkit.tools import build_ib_viewer3d as B  # noqa: E402
from evalkit.tools import ib_godot as GW

GODOT_PROJECT = REPO / "src" / "interactionbench" / "godot"

PATCH = ROOT / "third_party" / "ib_viewer" / "viewer.patch"
WEB = ROOT / "web" / "metrics_prototype"
IB_REPO = Path(os.environ.get("IB_REPO", "IB_REPO-is-not-set")).expanduser()
GODOT = Path(os.environ.get("GODOT", "GODOT-is-not-set")).expanduser()
IB_RUNS = Path(os.environ.get("IB_RUNS", "IB_RUNS-is-not-set")).expanduser()
needs_godot = pytest.mark.skipif(
    not (GODOT.is_file() and (GODOT_PROJECT / "viewer.gd").is_file()),
    reason="needs the InteractionBench checkout (IB_REPO) and a Godot 4.4.1 executable (GODOT)",
)
LEFT, RIGHT = "left_wrist_yaw_link", "right_wrist_yaw_link"

MJCF = """<mujoco model="hands"><worldbody>
  <body name="pelvis" pos="0 0 1"><freejoint/>
    <body name="left_wrist_yaw_link" pos="0.3 0 0"><geom type="mesh" mesh="m" group="2"/><site name="left_palm" pos="0.08 0 0.001"/></body>
    <body name="right_wrist_yaw_link" pos="-0.3 0 0"><geom type="mesh" mesh="m" group="2"/><site name="right_palm" pos="0.07 -0.01 0"/></body>
  </body></worldbody>
  <asset><mesh name="m" vertex="0 0 0 1 0 0 0 1 0 0 0 1"/></asset></mujoco>"""  # noqa: E501 (retained literal/expectation)


# ================================================================================================
# what the build writes from the model
def model_of(xml):
    import mujoco

    return mujoco.MjModel.from_xml_string(xml)


def test_measure_doc_reads_the_palm_offsets_from_the_models_sites():
    m = model_of(MJCF)
    ids, names = B.mesh_bodies(m, 2)
    doc = B.measure_doc(m, names)
    assert doc["schema"] == "ib.measure.v1" and doc["wrist"] == {"left": LEFT, "right": RIGHT}
    assert doc["palm"]["left"] == {
        "site": "left_palm",
        "body": LEFT,
        "offset": [0.08, 0.0, 0.001],
    } and doc["palm"]["right"]["offset"] == [
        0.07,
        -0.01,
        0.0,
    ]  # from the MJCF, not typed in the build
    json.dumps(doc)


def test_without_palm_sites_or_wrist_bodies_the_build_says_so():
    no_sites = MJCF.replace('<site name="left_palm" pos="0.08 0 0.001"/>', "")
    m = model_of(no_sites)
    assert (
        B.measure_doc(m, B.mesh_bodies(m, 2)[1])["palm"] is None
    )  # the viewer then offers only the wrist origin
    other_body = MJCF.replace('<site name="right_palm" pos="0.07 -0.01 0"/>', "").replace(
        "</body></worldbody>", '<site name="right_palm" pos="0 0 0"/></body></worldbody>'
    )
    m2 = model_of(other_body)
    assert (
        B.measure_doc(m2, B.mesh_bodies(m2, 2)[1])["palm"] is None
    )  # a palm site that does not sit on the wrist body is not used
    assert (
        B.measure_doc(m, ["pelvis"]) is None
    )  # a build whose replays lack the wrist bodies has no line


# ================================================================================================
# the patch
def test_the_patch_draws_a_neutral_line_and_never_a_verdict():
    text = PATCH.read_text()
    for s in (
        "func _measure_sample",
        "func _measure_endpoint",
        "func _update_measure",
        "setMeasure",
        "measureInfo",
        "--measure-dump",
        "res://measure.json",
        'Color("#dfe3ea")',
    ):
        assert s in text, s
    added = "\n".join(ln for ln in text.splitlines() if ln.startswith("+"))
    assert "# neutral: never green, amber or red" in added
    for forbidden in (
        "Color.GREEN",
        "Color.RED",
        "Color.YELLOW",
        "Color.ORANGE",
        'Color("#1D9E75")',
        "verdict",
    ):  # no pass / fail colour, no default verdict
        assert forbidden.lower() not in added.lower(), forbidden
    assert "no_depth_test = true" in added and "BILLBOARD_ENABLED" in added


@pytest.mark.godot
@needs_godot
def test_the_patch_applies_exactly_to_the_interactionbench_checkout():
    assert GW.apply_patch(PATCH, GODOT_PROJECT, strip=3, dry_run=True) == []


# ================================================================================================
# the patched viewer, run natively
def rot(q):
    w, x, y, z = np.asarray(q, dtype=float) / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


S45 = math.sqrt(0.5)
OFFSETS = {"left": [0.08, 0.0, 0.001], "right": [0.07, -0.01, 0.0]}
MEASURE = {
    "schema": "ib.measure.v1",
    "wrist": {"left": LEFT, "right": RIGHT},
    "palm": {
        s: {"site": f"{s}_palm", "body": b, "offset": OFFSETS[s]}
        for s, b in (("left", LEFT), ("right", RIGHT))
    },
}


def pose(p, q=(1, 0, 0, 0)):
    return [*map(float, p), *map(float, q)]


def frames_of(spec):
    """spec: list of {actor: {body: (position, quaternion)}} per frame -> the replay.v1 frame
    list."""
    return [
        {
            "tick": i,
            "time_s": i / 30.0,
            "actors": {
                a: {"body_poses": {b: pose(*v) for b, v in bodies.items()}}
                for a, bodies in f.items()
            },
        }
        for i, f in enumerate(spec)
    ]


def two_hands(i):
    """Frame i of a made-up hug: robot 1's hands drift toward robot 2's, the closest pair
    changes."""
    t = i / 9.0
    return {
        "r1": {
            LEFT: ((0.20 + 0.30 * t, 0.10, 1.2), (S45, 0, 0, S45)),
            RIGHT: ((0.60 - 0.45 * t, -0.15, 1.1), (0.9, 0.1, 0.3, -0.3)),
        },
        "r2": {
            LEFT: ((0.90 - 0.20 * t, 0.35, 1.0), (1, 0, 0, 0)),
            RIGHT: ((0.95, -0.20 + 0.40 * t, 1.15), (S45, 0, S45, 0)),
        },
    }


def point(frame, actor, side, palm):
    p, q = frame[actor][LEFT if side == "left" else RIGHT]
    p = np.array(p, dtype=float)
    return p + rot(q) @ np.array(OFFSETS[side]) if palm else p


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    proj = tmp_path_factory.mktemp("godot") / "proj"
    shutil.copytree(GODOT_PROJECT, proj)
    GW.apply_patch(PATCH, proj, strip=3)
    (proj / "measure.json").write_text(json.dumps(MEASURE))
    spec = [two_hands(i) for i in range(10)]
    (proj / "hands.json").write_text(
        json.dumps(
            {
                **B.REPLAY_HEAD,
                "run_id": "hands",
                "execution_status": "completed",
                "frames": frames_of(spec),
            }
        )
    )
    subprocess.run(
        [str(GODOT), "--headless", "--path", str(proj), "--import"],
        capture_output=True,
        timeout=300,
    )
    return proj, spec


def dump(proj, replay, spec, expect_rows=None):
    o = subprocess.run(
        [
            str(GODOT),
            "--headless",
            "--path",
            str(proj),
            "--",
            "--source",
            f"res://{replay}.json",
            "--measure",
            spec,
            "--measure-dump",
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    rows = [json.loads(ln[8:]) for ln in o.stdout.splitlines() if ln.startswith("MEASURE ")]
    assert rows and "SCRIPT ERROR" not in o.stdout + o.stderr, o.stdout[-600:] + o.stderr[-600:]
    return rows


@pytest.mark.godot
@needs_godot
def test_handshake_is_right_wrist_to_right_wrist_in_cm(project):
    proj, frames = project
    rows = dump(proj, "hands", "handshake:wrist")
    for r, f in zip(rows, frames, strict=False):
        want = np.linalg.norm(point(f, "r1", "right", False) - point(f, "r2", "right", False)) * 100
        assert r["value_cm"] == pytest.approx(want, rel=1e-12) and r["pair"] == 0
        np.testing.assert_allclose(r["a"], point(f, "r1", "right", False), atol=1e-12)
        np.testing.assert_allclose(r["b"], point(f, "r2", "right", False), atol=1e-12)


@pytest.mark.godot
@needs_godot
def test_the_palm_point_is_the_models_offset_turned_by_the_stored_pose(project):
    proj, frames = project
    for scenario, pairs in (
        ("handshake", [("right", "right")]),
        ("hug", [(a, b) for a in ("left", "right") for b in ("left", "right")]),
    ):
        rows = dump(proj, "hands", f"{scenario}:palm")
        for r, f in zip(rows, frames, strict=False):
            d = [
                np.linalg.norm(point(f, "r1", a, True) - point(f, "r2", b, True)) * 100
                for a, b in pairs
            ]
            k = int(np.argmin(d))
            assert r["value_cm"] == pytest.approx(min(d), rel=1e-12) and r["pair"] == k
            np.testing.assert_allclose(r["a"], point(f, "r1", pairs[k][0], True), atol=1e-12)
            np.testing.assert_allclose(r["b"], point(f, "r2", pairs[k][1], True), atol=1e-12)
    assert (
        abs(
            np.linalg.norm(
                point(frames[0], "r1", "left", True) - point(frames[0], "r1", "left", False)
            )
            - np.linalg.norm(OFFSETS["left"])
        )
        < 1e-12
    )  # the offset has its length


@pytest.mark.godot
@needs_godot
def test_the_hug_line_is_the_closest_of_the_four_pairs_chosen_again_for_every_frame(project):
    proj, frames = project
    rows = dump(proj, "hands", "hug:wrist")
    picks = []
    for r, f in zip(rows, frames, strict=False):
        d = [
            np.linalg.norm(point(f, "r1", a, False) - point(f, "r2", b, False)) * 100
            for a in ("left", "right")
            for b in ("left", "right")
        ]
        assert r["pair"] == int(np.argmin(d)) and r["value_cm"] == pytest.approx(
            min(d), rel=1e-12
        )  # pair k = 2 * (wrist of robot 1) + (wrist of robot 2), numpy's argmin on ties
        picks.append(r["pair"])
    assert len(set(picks)) >= 2, "the made-up hug must switch pairs, or this test proves nothing"


def js_fmt(values, decimals=None):
    js = r"""
global.window = { EM_CONFIG: { theme: {}, tabs: {}, metrics: { headline: {}, curveKeys: [] }, viewer: {} }, EM_DATA: { data: null, spec: null, presets: null } };
const C = require(process.argv[1]), job = JSON.parse(require('fs').readFileSync(0, 'utf8'));
console.log(JSON.stringify(job.values.map((v) => C.fmt(job.decimals === null ? v : Number(v.toFixed(job.decimals))))));
"""  # noqa: E501 (retained literal/expectation)
    o = subprocess.run(
        ["node", "-e", js, str(WEB / "js" / "00_core.js")],
        input=json.dumps({"values": values, "decimals": decimals}),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert o.returncode == 0, o.stderr
    return json.loads(o.stdout)


@pytest.mark.godot
@needs_godot
@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
@pytest.mark.parametrize("decimals", [None, 3, 6])
def test_the_label_is_the_pages_number_for_values_of_every_size(project, decimals, tmp_path):
    proj, _ = project
    values = [
        0.0123,
        0.5,
        5.57462,
        9.995,
        9.9949,
        12.34,
        13.549984,
        25.0,
        30.19,
        34.7083521942374,
        35.15,
        63.25,
        63.24999999999999,
        63.25000000000001,
        1.125,
        0.03125,
        99.95,
        99.4,
        100.0,
        124.5,
        305.4146,
        999.4,
        1234.5,
        5000.0,
    ]
    spec = [
        {"r1": {RIGHT: ((0, 0, 1), (1, 0, 0, 0))}, "r2": {RIGHT: ((v / 100.0, 0, 1), (1, 0, 0, 0))}}
        for v in values
    ]
    (proj / "sizes.json").write_text(
        json.dumps(
            {
                **B.REPLAY_HEAD,
                "run_id": "sizes",
                "execution_status": "completed",
                "frames": frames_of(spec),
            }
        )
    )
    rows = dump(proj, "sizes", "handshake:wrist" + ("" if decimals is None else f":{decimals}"))
    got = [r["label"].removesuffix(" cm") for r in rows]
    want = js_fmt([r["value_cm"] for r in rows], decimals)
    assert got == want, [(v, g, w) for v, g, w in zip(values, got, want, strict=False) if g != w]
    assert all(r["label"].endswith(" cm") for r in rows)


@pytest.mark.godot
@needs_godot
def test_the_label_says_after_the_fall_from_the_fall_frame_on(project):
    proj, _ = project
    rows = dump(proj, "hands", "handshake:wrist:3:4")
    assert [r["label"].endswith("(after the fall)") for r in rows] == [i >= 4 for i in range(10)]
    assert all(" cm" in r["label"] for r in rows) and not any(
        r["label"].endswith("(after the fall)") for r in dump(proj, "hands", "handshake:wrist:3")
    )


@pytest.mark.godot
@needs_godot
def test_a_frame_without_the_bodies_has_no_line_and_no_crash(project, tmp_path):
    proj, frames = project
    spec = [two_hands(i) for i in range(4)]
    del spec[2]["r2"][RIGHT]
    (proj / "gap.json").write_text(
        json.dumps(
            {
                **B.REPLAY_HEAD,
                "run_id": "gap",
                "execution_status": "completed",
                "frames": frames_of(spec),
            }
        )
    )
    rows = dump(proj, "gap", "handshake:wrist")
    assert [r["value_cm"] is not None for r in rows] == [True, True, False, True]
    (proj / "measure.json").rename(
        proj / "measure.off"
    )  # a build without measure.json: no line anywhere
    try:
        assert all(r["value_cm"] is None for r in dump(proj, "hands", "handshake:wrist"))
    finally:
        (proj / "measure.off").rename(proj / "measure.json")


# ================================================================================================
# the label against the evaluator's own series
@pytest.mark.godot
@needs_godot
def test_the_label_equals_the_evaluators_series_for_the_same_replay_frames_on_a_made_up_clip(
    tmp_path, project
):
    """The kinematic replay of a made-up clip (FK of its reference, as the build writes it) and
    the evaluator's hand-gap series of the same clip."""
    from test_adapters import CFG
    from test_ib_adapter import MODEL, write_fixture

    from evalkit import ib_physics as IP
    from evalkit.adapters.ib import convert_reference
    from evalkit.scenarios.scenario import load_scenario

    d = write_fixture(tmp_path)
    clip = convert_reference(
        d / "reference.json", d / MODEL, d / "import", CFG, clip_id="999", method="ib_gmr"
    )
    ratio = 1.0
    series = np.round(
        IP.headline_gap_cm(clip, load_scenario("handshake"), CFG, ratio), 3
    )  # the series the page's chart shows: cm, rounded to 0.001
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(d / MODEL))
    names = [LEFT.replace("left", "left"), RIGHT, LEFT]
    names = sorted({LEFT, RIGHT})
    ids = [model.body(n).id for n in names]
    ref, idx, t_keep, fps, stride = B.kept_times(d / "reference.json")
    frames = B.reference_frames(ref, idx, fps, model, ids, names)
    proj, _ = project
    (proj / "fixture.json").write_text(
        json.dumps(
            {
                **B.REPLAY_HEAD,
                "run_id": "fixture",
                "execution_status": "completed",
                "frames": frames,
            }
        )
    )
    rows = dump(proj, "fixture", "handshake:wrist:3")
    assert len(rows) == len(series) == clip.n_frames
    assert (
        max(abs(r["value_cm"] - s) for r, s in zip(rows, series, strict=False)) < 5e-4 + 1e-9
    )  # the same distance, up to the series' own rounding
    if shutil.which("node"):
        assert [r["label"].removesuffix(" cm") for r in rows] == js_fmt(
            [float(s) for s in series], None
        )  # and the label is the page's number for that series value


@pytest.mark.godot
@needs_godot
@pytest.mark.skipif(
    not (IB_RUNS / "manifest.json").is_file() or shutil.which("node") is None,
    reason="needs the local runs (IB_RUNS) and node",
)
@pytest.mark.external_assets
def test_the_label_equals_the_reports_series_on_the_real_runs_including_the_worst_and_first_fall_frames(  # noqa: E501 (retained literal/expectation)
    tmp_path, project
):
    """For every clip, retargeter and mode of the local runs: the line's label equals the number
    the report's series gives for that frame, on all frames, so also on the clip's
    worst frame and the first fall frame (both are named in the failure message when they
    differ)."""
    import mujoco

    from evalkit.tools import ib_manifest as M

    man = M.load(IB_RUNS / "manifest.json")
    model = mujoco.MjModel.from_xml_path(str(man["runs"][0]["model"]))
    ids, names = B.mesh_bodies(model, 2)
    proj, _ = project
    for r in man["runs"]:
        rep = json.loads((IB_RUNS / "reports" / r["clip"] / "report.json").read_text())
        rec = next(
            x
            for x in rep
            if x["variant"] == f"ib_{r['retargeter']}" and x["keypoint_profile"] == "anatomical"
        )["result"]
        scen = "hug" if rec["scenario"]["scenario"] == "hug" else "handshake"
        ref, idx, t_keep, fps, stride = B.kept_times(r["reference"])
        actors = sorted(ref["actors"])
        replays = {"kinematic": (B.reference_frames(ref, idx, fps, model, ids, names), "completed")}
        for ctl, dirn in r["outcomes"].items():
            replays[ctl] = B.outcome_frames(dirn, t_keep, fps, actors, names, "x")
        for mode, (frames, status) in replays.items():
            name = f"{r['clip']}_{r['method']}_{mode}"
            (proj / f"{name}.json").write_text(
                json.dumps(
                    {**B.REPLAY_HEAD, "run_id": name, "execution_status": status, "frames": frames}
                )
            )
            block = (
                rec["physics_ib"][mode]
                if mode != "kinematic"
                else next(iter(rec["physics_ib"].values()))
            )
            series = block["interaction"]["series_cm"][
                "kinematic_reference" if mode == "kinematic" else "physics"
            ]
            fall = block["fall"]["first_fall_frame"] if mode != "kinematic" else None
            rows = dump(proj, name, f"{scen}:wrist:3" + (f":{fall}" if fall is not None else ""))
            assert len(rows) == len(series), name
            got = [x["label"].split(" cm")[0] for x in rows]
            want = js_fmt([float(s) for s in series], None)
            worst = int(np.argmax(series))
            bad = [(i, got[i], want[i]) for i in range(len(rows)) if got[i] != want[i]]
            assert not bad, (
                f"{name}: label differs from the chart value at frames {bad[:4]} (worst frame {worst}, first fall frame {fall})"  # noqa: E501 (retained literal/expectation)
            )
            assert got[worst] == want[worst]
            if fall is not None:
                assert rows[fall]["label"].endswith("(after the fall)") and not rows[fall - 1][
                    "label"
                ].endswith("(after the fall)")
