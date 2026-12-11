"""Build the embedded Brian viewer (Godot web, single-threaded) with SEVERAL replays baked in: for
each run of the manifest (clip x retargeter) his kinematic
reference and one replay per outcome (controller).

Replays (replay.v1 JSON, names <clip>_<method>_kinematic and <clip>_<method>_<controller>, method =
ib_<retargeter>) are written at the page's frames: the reference's every `stride`-th sample
(stride from the reference rate and the human's ~30 Hz, as the adapter does), the physics run at
its sampled state nearest to each of those times
(evalkit.ib_physics.align_samples: only a state within half the outcome's sampling interval of the
frame, so the last frame may use the last state when
it lies at most half an interval after it, never further). The page shows whole clips, so an
outcome that ends before its reference (a terminated or
shorter run: a kept frame more than half an interval after its last state) is REFUSED here with the
coverage in the message, instead of being padded with its last pose;
`evalkit report` reports such a run on the frames it observed. A physics replay's execution_status
is the outcome's own (completed or terminated).
Reference poses are MuJoCo forward kinematics of its qpos; physics poses are the outcome's own
`body_poses`. Tick i = page frame i, time_s = i / fps.
Before anything is built the manifest's lineage is checked (tools/ib_manifest.verify): reference,
model bundle, human import and outcomes must belong together.
The page picks one with <iframe src="viewer3d/index.html?replay=NAME">. Everything goes to <out>
(must not exist); nothing is written into either repo.
Needs (not installed by this tool): this Python with mujoco, trimesh, scipy, numpy (pip install -e
".[ib-web]"); Godot 4.4.1 and its single-threaded web
template web_nothreads_release.zip. The Godot project is read only: the one installed with
interactionbench, or with --ib-repo a checkout's (src/interactionbench/godot, or integrations/godot
before the evaluator integration), is copied and the copy is patched.
Usage: python tools/build_ib_viewer3d.py --godot GODOT --web-template web_nothreads_release.zip
--ib-repo DIR --manifest ib_runs/manifest.json --out site/ib_viewer3d
       (--templates-home DIR, the old XDG layout <DIR>/godot/export_templates/4.4.1.stable/, still
       works in place of --web-template; --check: checks only)
"""

from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
import tempfile
from pathlib import Path

from evalkit.resources import THIRD_PARTY_DIR as THIRD

from . import ib_godot as GW

HUMAN_FPS = 30.0
REPLAY_HEAD = {
    "schema": "interactionbench.replay.v1",
    "coordinates": "right_handed_z_up_metres",
    "pose_layout": "xyz_qw_qx_qy_qz",
}


def mesh_bodies(model, group: int):
    import mujoco

    ids = sorted(
        {
            int(model.geom_bodyid[g])
            for g in range(model.ngeom)
            if model.geom_bodyid[g] != 0
            and model.geom_group[g] == group
            and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH
        }
    )
    return ids, [model.body(b).name for b in ids]


WRIST_BODIES = {"left": "left_wrist_yaw_link", "right": "right_wrist_yaw_link"}


def measure_doc(model, names):
    """The data the viewer's distance line needs (res://measure.json), from the model: the wrist
    bodies, and the palm site of each hand (the body it sits on and its
    offset in that body's frame, read from the MJCF, not typed here). None when a wrist body is
    not among the bodies the replays carry: the build then has no line.
    `palm` is None when the model has no palm site on each wrist body; the viewer then offers only
    the wrist origin."""
    import mujoco

    if any(b not in names for b in WRIST_BODIES.values()):
        return None
    palm = {}
    for side, body in WRIST_BODIES.items():
        sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{side}_palm")
        if sid < 0 or model.body(int(model.site_bodyid[sid])).name != body:
            palm = None
            break
        palm[side] = {
            "site": f"{side}_palm",
            "body": body,
            "offset": [float(x) for x in model.site_pos[sid]],
        }
    return {"schema": "ib.measure.v1", "wrist": dict(WRIST_BODIES), "palm": palm}


def kept_times(reference: Path):
    """(reference doc, kept sample indices, times_ns of the kept frames, page fps, stride): every
    `stride`-th sample of the reference."""
    import numpy as np

    ref = json.loads(Path(reference).read_text(encoding="utf-8"))
    times = np.asarray(ref["times_ns"], dtype=np.int64)
    fps_native = 1e9 / float(np.median(np.diff(times)))
    stride = max(1, int(round(fps_native / HUMAN_FPS)))
    if abs(fps_native / stride - HUMAN_FPS) / HUMAN_FPS > 0.01:
        raise SystemExit(f"cannot match {fps_native} fps to {HUMAN_FPS} fps with an integer stride")
    idx = np.arange(0, len(times), stride)
    return ref, idx, times[idx], fps_native / stride, stride


def reference_frames(ref, idx, fps, model, ids, names):
    import mujoco

    actors = sorted(ref["actors"])
    data = mujoco.MjData(model)
    frames = []
    for i, k in enumerate(idx):
        poses = {}
        for j, a in enumerate(actors):
            data.qpos[:] = ref["actors"][a]["qpos"][k]
            mujoco.mj_kinematics(model, data)
            poses[f"r{j + 1}"] = {
                "body_poses": {
                    n: [*map(float, data.xpos[b]), *map(float, data.xquat[b])]
                    for n, b in zip(names, ids, strict=False)
                }
            }
        frames.append({"tick": i, "time_s": i / fps, "actors": poses})
    return frames


def outcome_frames(outcome: Path, t_keep_ns, fps, actors, names, label: str = ""):
    """(frames, execution status): the outcome's own body_poses at its sampled state nearest to
    each kept time. Refuses (SystemExit) an outcome
    that does not cover every kept frame (each within half its sampling interval of a state) or
    whose sampling is too coarse: the page shows whole
    clips and never pads a run with its last pose beyond that half-interval tolerance."""
    import numpy as np

    from evalkit.adapters.common import AdapterError
    from evalkit.adapters.ib_outcome import sqlite_ro_uri
    from evalkit.ib_physics import align_samples

    con = sqlite3.connect(sqlite_ro_uri(Path(outcome) / "run.sqlite3"), uri=True)
    try:
        res = con.execute("select result from run where id = 1").fetchone()[0]
        status = (json.loads(res) if res else {}).get("status")
        rows = con.execute(
            "select tick, state from step where state is not null order by tick"
        ).fetchall()
    finally:
        con.close()
    if status not in ("completed", "terminated"):
        raise SystemExit(
            f"{label} {outcome}: the trial is not finalized as completed or "
            f"terminated (status {status!r})"
        )
    states = [json.loads(r[1]) for r in rows]
    try:
        al = align_samples(
            np.asarray(t_keep_ns, dtype=np.float64) / 1e9, [float(s["time_s"]) for s in states], fps
        )
    except AdapterError as e:
        raise SystemExit(f"{label} {outcome}: {e}") from e
    if not al["complete"]:
        raise SystemExit(
            f"{label} {outcome}: the outcome ({status}) has states up to "
            f"{al['last_sample_s']:.3f} s, its reference runs to "
            f"{al['reference_end_s']:.3f} s; "
            f"it covers frames 0..{al['frames_observed'] - 1} of "
            f"{al['frames_total']}. The page shows whole clips only and does "
            "not pad a run past "
            "its end: remove this outcome from the manifest (list it under "
            '"missing" with the reason) and use `evalkit report '
            "--ib-outcome` for it"
        )
    frames = []
    for i, j in enumerate(al["sample_index"]):
        s = states[int(j)]
        frames.append(
            {
                "tick": i,
                "time_s": i / fps,
                "actors": {
                    f"r{m + 1}": {"body_poses": {n: s["actors"][a]["body_poses"][n] for n in names}}
                    for m, a in enumerate(actors)
                },
            }
        )
    return frames, status


def resolve_template(a) -> Path:
    if a.web_template:
        return Path(a.web_template).expanduser()
    if a.templates_home:
        return GW.legacy_template(a.templates_home)
    raise SystemExit(
        f"give --web-template (the {GW.TEMPLATE_NAME} of the Godot "
        f"{GW.PINNED_GODOT} export templates)"
    )


def preflight(a, man=None) -> dict:
    """Everything that can be checked before writing: Godot version, the web template, the viewer
    source and the exact patch (dry run on the
    checkout's file, nothing written), the output folder, the lineage of the manifest's runs.
    SystemExit with the reason on the first failure."""
    from . import ib_manifest

    out = Path(a.out).resolve()
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    try:
        exe, version = GW.check_godot(a.godot)
        tpl = GW.check_web_template(resolve_template(a))
    except GW.GodotError as e:
        raise SystemExit(str(e)) from e
    src = GW.viewer_source(a.ib_repo)
    if not (src / "viewer.gd").is_file():
        raise SystemExit(
            f"{src}: no viewer.gd; --ib-repo must be an InteractionBench "
            "checkout (the viewer comes from its Godot project), or omit it "
            "to use the installed project"
        )
    try:
        notes = GW.apply_patch(THIRD / "viewer.patch", src, strip=3, dry_run=True)
    except GW.PatchError as e:
        raise SystemExit(str(e)) from e
    man = man or ib_manifest.load(a.manifest)
    lineage = ib_manifest.verify(man)
    return {
        "godot": exe,
        "godot_version": version,
        "template": Path(tpl["path"]),
        "viewer_source": src,
        "patch_notes": notes,
        "manifest": man,
        "lineage": lineage,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--manifest", required=True, help="ib_runs/manifest.json (see evalkit.tools.ib_manifest)"
    )
    ap.add_argument(
        "--mesh-group",
        type=int,
        default=2,
        help="MJCF geom group that holds the visual meshes (the mjlab G1: 2)",
    )
    ap.add_argument(
        "--godot",
        required=True,
        help="the Godot 4.4.1 executable (macOS: the Godot.app bundle also "
        "works; Windows: the _console.exe)",
    )
    ap.add_argument(
        "--web-template",
        help=f"path to {GW.TEMPLATE_NAME} of the Godot {GW.PINNED_GODOT} export templates",
    )
    ap.add_argument(
        "--templates-home",
        help="LEGACY: an XDG data folder holding "
        "godot/export_templates/4.4.1.stable/ (use --web-template)",
    )
    ap.add_argument(
        "--ib-repo",
        help="an InteractionBench checkout to take the Godot project from "
        "(default: the installed package's project)",
    )
    ap.add_argument("--out", required=True)
    ap.add_argument("--check", action="store_true", help="run the checks only; write nothing")
    a = ap.parse_args(argv)
    pf = preflight(a)
    for n in pf["patch_notes"]:
        print(f"note: viewer.patch {n}")
    print(
        f"checks passed: Godot {pf['godot_version']}, template "
        f"{pf['template']}, viewer {pf['viewer_source']}, "
        f"{len(pf['lineage'])} runs with verified lineage"
    )
    if a.check:
        return 0
    import mujoco

    from evalkit.adapters.ib import model_bundle_sha256
    from evalkit.third_party.ib_viewer import visuals

    man, out = pf["manifest"], Path(a.out).resolve()
    with tempfile.TemporaryDirectory(prefix="ib_viewer_build_") as tmp:
        work = Path(tmp) / "project"
        shutil.copytree(pf["viewer_source"], work)
        try:
            GW.apply_patch(
                THIRD / "viewer.patch", work, strip=3
            )  # the COPY is patched; the checkout is never written
        except GW.PatchError as e:
            raise SystemExit(str(e)) from e
        model_xml = man["runs"][0]["model"]
        bundle = model_bundle_sha256(model_xml)[0]
        visuals.export(model_xml, work / "g1.bin", group=a.mesh_group)
        model = mujoco.MjModel.from_xml_path(str(model_xml))
        ids, names = mesh_bodies(model, a.mesh_group)
        meta = {"replays": {}, "runs": {}, "status": {}}
        measure = measure_doc(model, names)
        if measure:
            (work / "measure.json").write_text(json.dumps(measure), encoding="utf-8")
        else:
            print(
                "note: the model's wrist bodies are not in the replays: this build has no distance line"  # noqa: E501 (retained literal/expectation)
            )
        meta["measure"] = {"available": bool(measure), "palm": bool(measure and measure["palm"])}
        for r in man["runs"]:
            if model_bundle_sha256(r["model"])[0] != bundle:
                raise SystemExit(
                    f"clip {r['clip']} {r['retargeter']}: its model bundle differs "
                    "from the first run's; one mesh file serves every replay"
                )
            ref, idx, t_keep, fps, stride = kept_times(r["reference"])
            actors = sorted(ref["actors"])
            # the kinematic reference is not an execution: it is the whole reference, so the replay
            # is complete
            one = {"kinematic": (reference_frames(ref, idx, fps, model, ids, names), "completed")}
            for ctl, d in r["outcomes"].items():
                one[ctl] = outcome_frames(
                    d,
                    t_keep,
                    fps,
                    actors,
                    names,
                    f"clip {r['clip']} {r['retargeter']} controller {ctl}:",
                )
            for mode, (frames, status) in one.items():
                name = f"{r['clip']}_{r['method']}_{mode}"
                (work / f"{name}.json").write_text(
                    json.dumps(
                        {
                            **REPLAY_HEAD,
                            "run_id": name,
                            "execution_status": status,
                            "frames": frames,
                        }
                    ),
                    encoding="utf-8",
                )
                meta["replays"].setdefault(r["clip"], {}).setdefault(r["method"], {})[mode] = name
                meta["status"][name] = status
            prev = meta["runs"].setdefault(r["clip"], {"n_frames": len(idx), "fps": fps})
            if prev["n_frames"] != len(idx):
                raise SystemExit(
                    f"clip {r['clip']}: the retargeters' runs have different frame "
                    f"counts ({prev['n_frames']} and {len(idx)})"
                )
        out.mkdir(parents=True)
        try:
            GW.export_web(pf["godot"], work, out, pf["template"])
        except GW.GodotError as e:
            raise SystemExit(str(e)) from e
    shutil.copy(THIRD / "LICENSE", out / "LICENSE-InteractionBench")
    (out / "viewer3d.json").write_text(json.dumps(meta), encoding="utf-8")
    print(
        f"wrote {out}: {sum(len(m) for c in meta['replays'].values() for m in c.values())} replays"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
