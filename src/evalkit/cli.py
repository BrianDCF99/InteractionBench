"""evalkit command line: `evalkit run` scores one clip, `evalkit synth` writes a synthetic clip."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

from .cli_util import to_jsonable
from .io import load_npz, save_npz
from .robot_config import find_robot_config, load_robot_config
from .runner import run_clip
from .scenarios.scenario import load_scenario, scenario_for_clip

_SKIP_IN_TABLE = (
    "matrix",
    "grid",
    "qualifying_runs",
    "definition",
    "note",
    "phases",
    "theta_sweep",
    "model",
    "worst_pair",
)
# Leaves left out of the printed table (the JSON has everything).
_SKIP_LEAVES = {
    "tp",
    "fp",
    "fn",
    "tn",
    "tau_m",
    "near_ground_m",
    "floor_height_m",
    "sole_offset_m",
    "skating_theta_m_s",
    "n_stance_frames",
    "n_near_ground_frames",
    "n_skating_frames",
    "stance_definition",
    "n_jerk_samples",
    "n_joints",
    "n_keypoints_per_agent",
    "height_ratio",
    "contact_tolerance_cm",
    "n_contact_pairs",
    "qualifying_runs",
    "dist_m",
    "min_frames",
    "max_std_m",
    "std_of",
    "type",
    "wrists",
    "agents",
    "taus_m",
    "ks_frames",
    "reference_cell",
    "k_frames",
    "n_window_frames",
    "torso_depth_m_used",
    "torso_margin_m",
}


def table_rows(result: dict) -> list:
    """(scope, metric, value) for every scalar leaf under whole_clip / in_window /
    window_sensitivity."""
    rows = []

    def walk(scope, prefix, node):
        if isinstance(node, dict):
            for k, v in node.items():
                if not any(s in str(k) for s in _SKIP_IN_TABLE):
                    walk(scope, f"{prefix}.{k}" if prefix else str(k), v)
        elif isinstance(node, (list, tuple)):
            return
        else:
            leaf = prefix.rsplit(".", 1)[-1]
            if leaf in _SKIP_LEAVES or (
                leaf == "n_frames" and ".f1" not in f".{prefix}" and "f1_wrist" not in prefix
            ):
                return
            rows.append((scope, prefix, node))

    for scope in ("whole_clip", "in_window", "window_sensitivity"):
        walk(scope, "", result.get(scope) or {})
    return rows


def format_table(result: dict) -> str:
    m = result["meta"]
    lines = [
        f"clip {m['clip_id']}  method {m['method']}  robot {m['robot']}  source {m['source']}  "
        f"scenario {m['scenario']}  fps {m['fps']:g}  frames {m['n_frames']}",
        f"floor_height {m['floor_height_m']:g} m  theta {m['skating_theta_m_s']:g} m/s  "
        f"contact tolerance {m['contact_tolerance_cm']:g} cm  height "
        f"ratio {m['height_ratio_robot_over_human']:.3f}",
        f"windows {result['scenario']['windows']}  (tau {result['scenario']['tau_m']:g} m, "
        f"k {result['scenario']['k_frames']}, margin {result['scenario']['margin_m']:g} m)",
        "",
    ]
    rows = table_rows(result)
    w = max([len(r[1]) for r in rows] + [6])
    lines.append(f"{'scope':<18} {'metric':<{w}}  value")
    for scope, key, val in rows:
        v = (
            "NaN"
            if isinstance(val, float) and math.isnan(val)
            else (f"{val:.4g}" if isinstance(val, float) else str(val))
        )
        lines.append(f"{scope:<18} {key:<{w}}  {v}")
    for msg in result["warnings"]:
        lines.append(f"WARNING: {msg}")
    return "\n".join(lines)


def _cmd_run(a) -> int:
    clip = load_npz(a.clip)
    if a.scenario:
        scn = load_scenario(a.scenario)
    else:
        scn, origin = scenario_for_clip(clip.clip_id, a.clips_config)
        print(f"scenario: {origin}")
    cfg = (
        load_robot_config(a.robot_config) if a.robot_config else find_robot_config(clip.robot)
    ).with_profile(a.keypoint_profile)
    S = a.settings
    result = run_clip(
        clip,
        scn,
        cfg,
        floor_height=S.value("floor.height_m"),
        theta=S.value("skating.theta_m_s"),
        contact_tolerance_cm=S.value("contact.tolerance_cm"),
        f1_taus=tuple(S.value("f1.taus_m")),
        near_ground_m=S.value("skating.near_ground_m"),
        settings=S,
    )
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{clip.clip_id}_{clip.method}_{scn.name}.json"
    path.write_text(json.dumps(to_jsonable(result), indent=2, allow_nan=False))
    print(format_table(result))
    print(f"\nwrote {path}")
    return 0


def _paths(a) -> dict:
    """Optional configs/paths.yaml (or --paths) supplies runs_root / g1_mjcf when flags are
    omitted."""
    import yaml

    f = Path(a.paths) if getattr(a, "paths", None) else Path("configs/paths.yaml")
    return yaml.safe_load(f.read_text()) if f.is_file() else {}


def _print_frame_check(prov, clip, method, n) -> None:
    c = prov.get("frame_check")
    if c and n:
        print(
            f"frame check {clip}/{method}: robot "
            f"{c['robot_frames_after_stride']} frames after stride, human {c['human_frames']}, "
            f"difference {c['difference_human_minus_robot']}, allowed "
            f"{c['allowed_trim_human_tail']} -> {c['result']}"
        )


def _cmd_convert(a) -> int:
    from .adapters import convert_for_method

    pp = _paths(a)
    root, mjcf = a.runs_root or pp.get("runs_root"), a.mjcf or pp.get("g1_mjcf")
    if not root or not mjcf:
        raise SystemExit(
            "need --runs-root and --mjcf (or configs/paths.yaml with runs_root and g1_mjcf)"
        )
    hs = Path(root) / str(a.clip) / "g1" / "omni" / "work" / "hs_data"
    cfg = load_robot_config(a.robot_config) if a.robot_config else find_robot_config("g1")
    clip = convert_for_method(
        a.method,
        runs_root=root,
        clip_id=a.clip,
        mjcf=mjcf,
        cfg=cfg,
        human_p1=a.human_p1 or hs / f"{a.clip}_p1.npz",
        human_p2=a.human_p2 or hs / f"{a.clip}_p2.npz",
        human_fps=a.human_fps,
        human_key=a.human_key,
        trim_human_tail=a.trim_human_tail,
    )
    path = save_npz(clip, Path(a.out) / f"{a.clip}_{a.method}.npz")
    prov = json.loads(clip.provenance)
    print(
        f"wrote {path}: {clip.n_frames} frames at {clip.fps:.4f} fps, "
        f"{clip.n_links} links; {prov['resample']}"
    )
    for w in prov["warnings"]:
        print(f"WARNING: {w}")
    _print_frame_check(prov, a.clip, a.method, a.trim_human_tail)
    if prov.get("human_tail_trim_note"):
        print(f"NOTE: {prov['human_tail_trim_note']}")
    print("next: evalkit verify-adapter --clip-npz", path, "--mjcf", mjcf)
    return 0


def outcome_pair(item: str) -> tuple:
    """--ib-outcome RUN_DIR,MODEL.xml -> (RUN_DIR, MODEL.xml). A path may itself hold a comma: the
    one split whose left side is a folder and
    right side a file wins; otherwise the first comma."""
    if "," not in item:
        raise SystemExit("--ib-outcome needs RUN_DIR,MODEL.xml")
    cuts = [
        i
        for i, ch in enumerate(item)
        if ch == "," and Path(item[:i]).is_dir() and Path(item[i + 1 :]).is_file()
    ]
    i = cuts[0] if len(cuts) == 1 else item.index(",")
    return item[:i], item[i + 1 :]


def _cmd_convert_ib(a) -> int:
    from .adapters.ib import convert_reference

    cfg = load_robot_config(a.robot_config) if a.robot_config else find_robot_config("g1_mjlab")
    clip = convert_reference(
        a.reference,
        a.model,
        a.import_dir,
        cfg,
        clip_id=a.clip,
        method=a.method,
        human_fps=a.human_fps,
    )
    path = save_npz(clip, Path(a.out) / f"{a.clip}_{a.method}.npz")
    prov = json.loads(clip.provenance)
    print(
        f"wrote {path}: {clip.n_frames} frames at {clip.fps:.4f} fps, "
        f"{clip.n_links} links; {prov['resample']}"
    )
    if prov["smplx_stand_in"]:
        print(f"NOTE: {prov['smplx_stand_in_note']}")
    return 0


def _cmd_verify(a) -> int:
    from .adapters.verify import format_verify, verify_clip

    clip = load_npz(a.clip_npz)
    cfg = (
        load_robot_config(a.robot_config) if a.robot_config else find_robot_config(clip.robot)
    ).with_profile(a.keypoint_profile)
    mjcf = a.mjcf or _paths(a).get("g1_mjcf")
    if not mjcf:
        raise SystemExit("need --mjcf (or configs/paths.yaml with g1_mjcf)")
    v = verify_clip(clip, cfg, mjcf, a.raw_p1, a.raw_p2)
    print(format_verify(v))
    if a.raw_qpos:
        from .adapters.diagnostics import compare_qpos

        with np.load(a.raw_qpos, allow_pickle=False) as z:
            raw = z["qpos"]
        for _i, q in enumerate((clip.qpos_r1,), start=1):
            if raw.shape != q.shape:
                print(
                    f"\nRAW QPOS: shape {raw.shape} differs from the converted "
                    f"{q.shape} (stride-1 clips only); not compared"
                )
            else:
                c = compare_qpos(q, raw)
                print(
                    "\nRAW QPOS vs converted qpos (robot 1): "
                    + ", ".join(f"{k} {x:.3g}" for k, x in c.items())
                )
        v["raw_qpos_compare"] = (
            None if raw.shape != clip.qpos_r1.shape else compare_qpos(clip.qpos_r1, raw)
        )
    if a.json:
        Path(a.json).write_text(json.dumps(to_jsonable(v), indent=2, allow_nan=False))
    return 0


def _cmd_compare_models(a) -> int:
    from .adapters.modelcheck import compare_models, format_compare

    cfg = load_robot_config(a.robot_config) if a.robot_config else find_robot_config("g1")
    r = compare_models(a.a, a.b, aliases=cfg.body_aliases, tol_mm=a.tol_mm)
    print(
        format_compare(
            r,
            key_bodies=(
                "pelvis",
                "left_wrist_yaw_link",
                "left_rubber_hand",
                "left_ankle_roll_link",
                "left_shoulder_pitch_link",
                "torso_link",
            ),
        )
    )
    return 0


def _cmd_verify_all(a) -> int:
    """convert + verify + crosscheck each method with the MJCF its retargeter used, then compare
    the MJCFs."""
    from .adapters import convert_for_method
    from .adapters.crosscheck import format_crosscheck
    from .adapters.modelcheck import compare_models, format_compare
    from .adapters.runs import run_dir

    pp = _paths(a)
    root, mg, mh = (
        a.runs_root or pp.get("runs_root"),
        a.mjcf_gmr or pp.get("g1_mjcf"),
        a.mjcf_omni or pp.get("holosoma_g1_mjcf"),
    )
    if not (root and mg and mh):
        raise SystemExit(
            "need --runs-root, --mjcf-gmr, --mjcf-omni (or "
            "configs/paths.yaml: runs_root, g1_mjcf, holosoma_g1_mjcf)"
        )
    cfg = load_robot_config(a.robot_config) if a.robot_config else find_robot_config("g1")
    hs = Path(root) / str(a.clip) / "g1" / "omni" / "work" / "hs_data"
    from .adapters.verify import format_verify, verify_clip

    for method in a.methods.split(","):
        mjcf = mh if method.startswith("omni") else mg
        print("=" * 100 + f"\n{method}  (FK and joint limits from {mjcf})\n" + "=" * 100)
        clip = convert_for_method(
            method,
            runs_root=root,
            clip_id=a.clip,
            mjcf=mjcf,
            cfg=cfg,
            human_p1=hs / f"{a.clip}_p1.npz",
            human_p2=hs / f"{a.clip}_p2.npz",
        )
        path = save_npz(clip, Path(a.out) / f"{a.clip}_{method}.npz")
        d = run_dir(root, a.clip, method)
        raw1, raw2 = d / "p1_raw.npz", d / "p2_raw.npz"
        have_raw = raw1.is_file() and raw2.is_file()
        print(
            format_verify(
                verify_clip(clip, cfg, mjcf, raw1 if have_raw else None, raw2 if have_raw else None)
            )
        )
        if raw1.is_file() and clip.fps == 30.0:
            from .adapters.diagnostics import compare_qpos

            with np.load(raw1, allow_pickle=False) as z:
                q = z["qpos"]
            if q.shape == clip.qpos_r1.shape:
                print(
                    "\nRAW QPOS vs converted qpos (robot 1): "
                    + ", ".join(f"{k} {x:.3g}" for k, x in compare_qpos(clip.qpos_r1, q).items())
                )
        if (d / "metrics.json").is_file():
            print(
                "\n"
                + format_crosscheck(json.loads((d / "metrics.json").read_text()), clip, cfg, 0.0)
            )
        print(f"\nwrote {path}")
    print("=" * 100 + "\nMODEL COMPARISON (A = GMR MJCF, B = holosoma g1_29dof.xml)\n" + "=" * 100)
    print(format_compare(compare_models(mg, mh, aliases=cfg.body_aliases)))
    return 0


def _limits_by_model(paths: dict) -> dict:
    """{label: {joint: [lo, hi]}} for cross-model observation lines (INFERRED comparisons)."""
    from .adapters import fk

    out = {}
    for label, p in paths.items():
        if p and Path(p).is_file():
            ji = fk.joint_info(fk.load_model(p))
            out[label] = {
                n: [float(lo), float(hi)]
                for n, lo, hi in zip(ji["names"], ji["lower"], ji["upper"], strict=False)
            }
    return out


def _cmd_report(a) -> int:
    """Comparison report: tables, observations, JSON, CSV and plots for one or more clips and
    variants."""
    from .adapters import convert_for_method
    from .report import run_report

    pp = _paths(a)
    cfg = load_robot_config(a.robot_config) if a.robot_config else find_robot_config("g1")
    mg, mh = a.mjcf_gmr or pp.get("g1_mjcf"), a.mjcf_omni or pp.get("holosoma_g1_mjcf")
    clips, sources = [], None
    if a.clips:
        clips, sources = [load_npz(f) for f in a.clips], [str(f) for f in a.clips]
    else:
        root = a.runs_root or pp.get("runs_root")
        if not (a.clip and a.methods and root and mg and mh):
            raise SystemExit(
                "give --clips FILE... or --clip ID --methods A,B --runs-root "
                "--mjcf-gmr --mjcf-omni (or configs/paths.yaml)"
            )
        hs = Path(root) / str(a.clip) / "g1" / "omni" / "work" / "hs_data"
        for method in a.methods.split(","):
            clip = convert_for_method(
                method,
                runs_root=root,
                clip_id=a.clip,
                mjcf=mh if method.startswith("omni") else mg,
                cfg=cfg,
                human_p1=hs / f"{a.clip}_p1.npz",
                human_p2=hs / f"{a.clip}_p2.npz",
                trim_human_tail=a.trim_human_tail,
            )
            save_npz(clip, Path(a.npz_dir) / f"{a.clip}_{method}.npz")
            _print_frame_check(json.loads(clip.provenance), a.clip, method, a.trim_human_tail)
            clips.append(clip)
    origins = []
    if a.scenario:
        scn = load_scenario(a.scenario)
    else:
        scn = {}
        for cid in dict.fromkeys(str(c.clip_id) for c in clips):
            scn[cid], o = scenario_for_clip(cid, a.clips_config)
            origins.append(f"SCENARIO chosen from the clips config: {o}")
    from .adapters.ib import report_lines

    for c in clips:
        origins += report_lines(c)
    profiles = a.profiles.split(",") if a.profiles else None
    runs = run_report(
        clips,
        scn,
        cfg,
        profiles,
        ratio_from=a.ratio_from,
        height_ratio=a.height_ratio,
        source_files=sources,
        floor_height=a.settings.value("floor.height_m"),
        theta=a.settings.value("skating.theta_m_s"),
        contact_tolerance_cm=a.settings.value("contact.tolerance_cm"),
        f1_taus=tuple(a.settings.value("f1.taus_m")),
        near_ground_m=a.settings.value("skating.near_ground_m"),
        settings=a.settings,
    )
    physics_part = ""
    if a.ib_outcome:
        from .ib_physics import attach_outcomes, physics_text

        pairs = [outcome_pair(item) for item in a.ib_outcome]
        attach_outcomes(
            runs,
            clips,
            pairs,
            lambda prof: cfg.with_profile(prof),
            lambda cid: scn[cid] if isinstance(scn, dict) else scn,
            a.settings,
        )
        physics_part = physics_text(runs)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    expect = None
    if a.expect_f1:
        m, rest = a.expect_f1.split("@")
        t, v = rest.split("=")
        expect = (m, float(t), float(v))
    root = a.runs_root or pp.get("runs_root")
    existing = {}
    # the existing metrics.json of each run, shown beside our numbers (never read when there is no
    # runs root)
    for c in clips:
        f = Path(root) / str(c.clip_id) / "g1" / c.method / "metrics.json" if root else None
        if f is not None and f.is_file():
            existing.setdefault(c.method, json.loads(f.read_text()))
    from .registry import DEFAULT_SELECTION, RegistryError, resolve
    from .report_workflow import report_text, write_outputs

    try:
        keys = resolve(a.metrics or DEFAULT_SELECTION)
    except RegistryError as e:
        raise SystemExit(f"--metrics: {e}") from e
    text = report_text(
        runs,
        keys,
        origins=origins,
        physics_part=physics_part,
        expect=expect,
        existing=existing,
        limits=_limits_by_model({"GMR MJCF": mg, "holosoma MJCF": mh}),
        only_selected=a.only_selected,
    )
    print(text)
    written = write_outputs(
        runs, out, keys, text, plots=not a.no_plots, theme=a.theme, plot_tau=a.plot_tau
    )
    jpath = written[1]
    print("\nwrote:\n  " + "\n  ".join(str(w) for w in written))
    from .summary import make_style, read_records, summary_text

    print(
        "\n" + summary_text(read_records([jpath]), make_style(sys.stdout, a.no_color))
    )  # reads the file just written
    return 0


def _cmd_export_long(a) -> int:
    from .export_long import export_long

    print(f"wrote {export_long(a.report, a.out, a.metrics)}")
    return 0


def _cmd_export_summary(a) -> int:
    from .export_summary import export_summary

    path = export_summary(
        a.reports_dir,
        a.out,
        a.clips.split(","),
        a.methods.split(","),
        a.clips_config,
        a.metrics,
    )
    print(f"wrote {path}")
    return 0


def _cmd_check_scenarios(a) -> int:
    from .scenario_check import check_scenarios
    from .summary import make_style

    style = None if a.plain else make_style(sys.stdout, a.no_color)
    check_scenarios(
        a.clips.split(","), a.npz_dir, a.method, a.clips_config, scenario=a.scenario, style=style
    )
    return 0


def _cmd_summary(a) -> int:
    from . import rules as R
    from .schemas import check as check_schema
    from .summary import make_style, read_records, summary_json, summary_text

    rules = None
    if a.targets_report and not a.rules:
        raise SystemExit("summary: --targets-report needs --rules")
    try:
        records = read_records(a.reports)
        curves = []
        for path in a.curves:
            with open(path, encoding="utf-8") as fh:
                curves.append(json.load(fh))
            check_schema(curves[-1], "gap_curves", path)
        if a.rules:
            from .summary import build

            with open(a.rules, encoding="utf-8") as fh:
                rules = R.validate(R.load_text(fh.read()), build(records))
        if a.targets_report:
            # the records with the new key passing_targets, as the page's Full results export
            # writes them; serialized first, then written to a new file only
            from .summary import build

            tables = build(records)
            R.attach_curves(tables, curves)
            text = json.dumps(
                R.with_passing_targets(rules, records, tables), indent=1, allow_nan=False
            )
            try:
                with open(a.targets_report, "x", encoding="utf-8") as fh:
                    fh.write(text + "\n")
            except FileExistsError as e:
                raise SystemExit(
                    f"summary: {a.targets_report} already exists; give a new file name"
                ) from e
        output = (
            summary_json(records, rules=rules, curves=curves)
            if a.json
            else summary_text(
                records,
                make_style(sys.stdout, a.no_color),
                verbose=a.verbose,
                rules=rules,
                curves=curves,
            )
        )
    except R.RulesError as e:
        raise SystemExit("summary: rules file " + a.rules + ":\n  " + "\n  ".join(e.errors)) from e
    except (OSError, ValueError) as e:
        raise SystemExit(f"summary: {e}") from e
    print(output)
    return 0


def _cmd_serve(a) -> int:
    from .serve import serve

    serve(
        a.site, a.port, a.npz_dir, a.clips_config, applied_root=a.applied_root, user_dir=a.user_dir
    )
    return 0


def _cmd_new_scenario(a) -> int:
    from .scenarios.builder import sentence, write_scenario

    try:
        write_scenario(a.choices, a.out)
        choices = json.loads(Path(a.choices).read_text())
        text = sentence(choices)
    except (ValueError, FileExistsError, OSError) as e:
        print(f"new-scenario: {e}")
        return 2
    print(
        f"wrote {a.out}\n{text}\n\nCheck it on the human clips (no robot data needed):\n"
        f"  python -m evalkit check-scenarios --clips 377,1137 --scenario {a.out}"
    )
    return 0


def _cmd_export_site(a) -> int:
    from .site import export_site

    path = export_site(
        a.reports,
        a.out,
        a.videos,
        a.videos_config,
        a.npz_dir,
        a.robot_config,
        a.metrics,
        a.index,
        runs_root=a.runs_root,
        charts_dir=a.charts,
        composites_dir=a.composites,
    )
    print(f"wrote {path}")
    return 0


def _cmd_list_metrics(a) -> int:
    from .registry import list_text, load_registry, resolve

    print(list_text(resolve(a.metrics) if a.metrics else list(load_registry())))
    return 0


def _cmd_cite(a) -> int:
    from .registry import cite_text, resolve

    print(cite_text(resolve(a.metrics)))
    return 0


def _cmd_metrics_table(a) -> int:
    from .metric_tags import metrics_markdown, metrics_text

    print(metrics_markdown() if a.markdown else metrics_text())
    return 0


def _cmd_crosscheck(a) -> int:
    from .adapters.crosscheck import format_crosscheck

    clip = load_npz(a.clip_npz)
    cfg = load_robot_config(a.robot_config) if a.robot_config else find_robot_config(clip.robot)
    print(
        format_crosscheck(json.loads(Path(a.metrics_json).read_text()), clip, cfg, a.floor_height)
    )
    return 0


def _cmd_synth(a) -> int:
    from .synthetic import make_clip

    path = save_npz(make_clip(clip_id="synthetic", method="synthetic"), a.out)
    print(f"wrote {path}")
    return 0


THRESHOLD_FLAGS = {
    "--theta": "skating.theta_m_s",
    "--floor-height": "floor.height_m",
    "--tolerance-cm": "contact.tolerance_cm",
}


def threshold_origins(argv) -> dict:
    """threshold key -> 'CLI flag --x' for each threshold flag given on the command line (even
    when it repeats the default: the user set it)."""
    given = {t.split("=", 1)[0] for t in argv if str(t).startswith("--")}
    return {k: f"CLI flag {flag}" for flag, k in THRESHOLD_FLAGS.items() if flag in given}


# flag, argparse attribute, threshold key: every flag that sets a threshold (an explicitly given
# flag is a user value even when it repeats the default)
THRESHOLD_ARGS = (
    ("--theta", "theta", "skating.theta_m_s"),
    ("--floor-height", "floor_height", "floor.height_m"),
    ("--tolerance-cm", "tolerance_cm", "contact.tolerance_cm"),
    ("--near-ground", "near_ground", "skating.near_ground_m"),
    ("--f1-taus", "f1_taus", "f1.taus_m"),
    ("--fall-pelvis-z", "fall_pelvis_z", "fall.custom.pelvis_z_m"),
    ("--fall-min-seconds", "fall_min_seconds", "fall.custom.min_duration_s"),
    ("--fall-force-n", "fall_force_n", "fall.custom.torso_force_n"),
)


def build_settings(a, argv):
    """The ThresholdSettings of a command: shipped defaults, then --thresholds FILE, then the
    flags given (a flag given outranks the file)."""
    from .thresholds import ThresholdSettings

    given = {t.split("=", 1)[0] for t in argv if str(t).startswith("--")}
    cli = {}
    for flag, attr, key in THRESHOLD_ARGS:
        if flag in given and getattr(a, attr, None) is not None:
            v = getattr(a, attr)
            cli[key] = (
                [float(x) for x in v.split(",")] if key == "f1.taus_m" else v,
                f"CLI flag {flag}",
            )
    try:
        return ThresholdSettings.load(
            getattr(a, "thresholds", None),
            cli,
            getattr(a, "fall_rule", None) if "--fall-rule" in given else None,
        )
    except ValueError as e:
        raise SystemExit(f"thresholds: {e}") from e


def add_threshold_args(sp, physics=False):
    sp.add_argument(
        "--thresholds",
        metavar="FILE",
        help="thresholds config file (YAML/JSON): fall_rule and values, see evalkit.thresholds.ThresholdSettings; flags outrank it",  # noqa: E501 (retained literal/expectation)
    )
    sp.add_argument(
        "--near-ground",
        type=float,
        help="near-ground foot height for skating, m (default 0.05, PDF 2.1)",
    )
    sp.add_argument(
        "--f1-taus",
        help="contact F1 distance thresholds, m, comma separated (default 0.2,0.35,0.5, PDF 4.3)",
    )
    if physics:
        sp.add_argument(
            "--fall-rule",
            choices=("A", "C", "custom"),
            help="fall rule for the fall time and the 'after a fall' marks: A = InteractionBench's (default), C = the PDF's, custom = yours",  # noqa: E501 (retained literal/expectation)
        )
        sp.add_argument(
            "--fall-pelvis-z",
            type=float,
            help="custom fall rule: pelvis height below which the robot is falling, m",
        )
        sp.add_argument(
            "--fall-min-seconds",
            type=float,
            help="custom fall rule: how long it must stay below, s",
        )
        sp.add_argument(
            "--fall-force-n",
            type=float,
            help="custom fall rule, optional: a pelvis or torso floor contact above this force, N, also counts as a fall",  # noqa: E501 (retained literal/expectation)
        )


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="evalkit", description="Interaction retargeting metrics")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="score one clip")
    r.add_argument("--clip", required=True, help="common-format npz")
    r.add_argument(
        "--scenario",
        help="handshake | hug | dance | reach, or a YAML path (default: "
        "configs/clips.yaml by clip id)",
    )
    r.add_argument("--clips-config", help="default: configs/clips.yaml")
    r.add_argument("--out", required=True, help="output directory for the JSON")
    r.add_argument("--robot-config", help="robot YAML (default: found by the clip's robot name)")
    r.add_argument("--floor-height", type=float, default=0.0)
    r.add_argument(
        "--theta", type=float, default=0.2, help="skating speed threshold, m/s (GUESS default)"
    )
    r.add_argument(
        "--tolerance-cm",
        type=float,
        default=2.0,
        help="inter-robot contact-pair tolerance, cm (GUESS default)",
    )
    r.add_argument(
        "--keypoint-profile",
        default="anatomical",
        help="anatomical | gmr_targets | omni_targets (see configs/robots/g1.yaml)",
    )
    add_threshold_args(r)
    r.set_defaults(fn=_cmd_run)
    c = sub.add_parser("convert", help="convert a runs_fixed method directory to the common npz")
    c.add_argument("--clip", required=True)
    c.add_argument(
        "--method",
        required=True,
        help="gmr | gmr_partner | omni | omni_partner | omni_sticking-off ...",
    )
    c.add_argument("--out", required=True)
    (
        c.add_argument("--runs-root"),
        c.add_argument("--mjcf"),
        c.add_argument("--paths"),
        c.add_argument("--robot-config"),
    )
    c.add_argument("--human-p1"), c.add_argument("--human-p2")
    c.add_argument("--human-fps", type=float, default=30.0)
    c.add_argument("--human-key", default="global_joint_positions")
    c.add_argument(
        "--trim-human-tail",
        type=int,
        default=0,
        help="allow dropping up to N trailing human frames when the robot is "
        "shorter (default 0 = refuse)",
    )
    c.set_defaults(fn=_cmd_convert)
    ib = sub.add_parser(
        "convert-ib",
        help="convert an InteractionBench reference.json (kinematic) to the common npz",
    )
    ib.add_argument(
        "--reference", required=True, help="reference.json written by `interactionbench prepare`"
    )
    ib.add_argument(
        "--model",
        required=True,
        help="the MJCF the reference targets (e.g. the staged mjlab g1.xml)",
    )
    ib.add_argument(
        "--import-dir",
        required=True,
        help="the import folder: joint-motion.json and import-receipt.json",
    )
    (
        ib.add_argument("--clip", required=True),
        ib.add_argument(
            "--method", default="ib_gmr", help="label of this run in reports (default: ib_gmr)"
        ),
    )
    (
        ib.add_argument("--out", required=True),
        ib.add_argument("--robot-config", help="default: the g1_mjlab config"),
    )
    ib.add_argument("--human-fps", type=float, default=30.0)
    ib.set_defaults(fn=_cmd_convert_ib)

    v = sub.add_parser(
        "verify-adapter", help="print foot heights, keypoint geometry, alignment, observations"
    )
    v.add_argument("--clip-npz", required=True)
    (
        v.add_argument("--mjcf"),
        v.add_argument("--paths"),
        v.add_argument("--robot-config"),
        v.add_argument("--json"),
    )
    v.add_argument("--keypoint-profile", default="anatomical")
    v.add_argument(
        "--raw-p1", help="p1_raw.npz with 'human_joints' (the human the retargeter used)"
    )
    v.add_argument("--raw-p2", help="p2_raw.npz")
    v.add_argument(
        "--raw-qpos",
        help="npz with a 'qpos' array (e.g. omni/p1_raw.npz) to compare robot "
        "1's converted qpos with",
    )
    v.set_defaults(fn=_cmd_verify)
    rp = sub.add_parser(
        "report", help="tables, observations, JSON, CSV and plots for several variants of a clip"
    )
    rp.add_argument("--no-color", action="store_true", help="never colour the closing summary")
    rp.add_argument(
        "--clips",
        nargs="*",
        help="converted npz files (or use --clip/--methods to convert on the fly)",
    )
    (
        rp.add_argument("--clip"),
        rp.add_argument("--methods", help="e.g. gmr,omni,omni_partner,omni_sticking-off"),
    )
    (
        rp.add_argument("--runs-root"),
        rp.add_argument("--mjcf-gmr"),
        rp.add_argument("--mjcf-omni"),
        rp.add_argument("--paths"),
    )
    rp.add_argument("--npz-dir", default="data/common")
    (
        rp.add_argument("--scenario", help="default: chosen per clip from configs/clips.yaml"),
        rp.add_argument("--clips-config"),
    )
    rp.add_argument("--out", required=True), rp.add_argument("--robot-config")
    rp.add_argument(
        "--profiles",
        help="comma list; default: every profile in the robot config (anatomical is primary)",
    )
    rp.add_argument(
        "--ratio-from", help="method whose height ratio is used for every variant (default: first)"
    )
    rp.add_argument("--height-ratio", type=float, help="override with one explicit ratio")
    rp.add_argument("--floor-height", type=float, default=0.0)
    (
        rp.add_argument("--theta", type=float, default=0.2),
        rp.add_argument("--tolerance-cm", type=float, default=2.0),
    )
    add_threshold_args(rp, physics=True)
    (
        rp.add_argument("--plot-tau", type=float, default=0.35),
        rp.add_argument("--theme", choices=("light", "dark"), default="light"),
    )
    rp.add_argument("--no-plots", action="store_true")
    rp.add_argument(
        "--metrics",
        help="presets and/or registry keys, comma separated (default: quick): "
        "selected-metrics table, footers, plots",
    )
    rp.add_argument(
        "--only-selected",
        action="store_true",
        help="print only the selected-metrics table, warnings and footer (JSON/CSV stay complete)",
    )
    rp.add_argument("--trim-human-tail", type=int, default=0, help="as in `convert`")
    rp.add_argument(
        "--ib-outcome",
        action="append",
        default=[],
        metavar="RUN_DIR,MODEL.xml",
        help="add the physics section of an InteractionBench outcome folder "
        "(run.sqlite3 + reference.json) and the MJCF its robots use; it "
        "is matched to the clip "
        "whose reference.json it carries; repeatable (several retargeters, several controllers)",
    )
    rp.add_argument(
        "--expect-f1",
        default="gmr@0.2=0.586",
        metavar="METHOD@TAU=VALUE",
        help="a REPORTED F1 to check against (default: the PDF's GMR F1 at 0.2 m); pass '' to skip",
    )
    rp.set_defaults(fn=_cmd_report)
    cm = sub.add_parser("compare-models", help="compare two G1 MJCFs: joint ranges, body origins")
    cm.add_argument("--a", required=True, help="e.g. the GMR g1_mocap_29dof.xml")
    cm.add_argument("--b", required=True, help="e.g. holosoma's g1_29dof.xml")
    cm.add_argument("--robot-config"), cm.add_argument("--tol-mm", type=float, default=1.0)
    cm.set_defaults(fn=_cmd_compare_models)
    va = sub.add_parser(
        "verify-all",
        help="ONE command: convert + verify + crosscheck gmr and omni, then compare the MJCFs",
    )
    va.add_argument("--clip", required=True), va.add_argument("--out", required=True)
    va.add_argument("--methods", default="gmr,omni")
    va.add_argument("--runs-root"), va.add_argument("--mjcf-gmr"), va.add_argument("--mjcf-omni")
    va.add_argument("--paths"), va.add_argument("--robot-config")
    va.set_defaults(fn=_cmd_verify_all)
    x = sub.add_parser(
        "crosscheck", help="print an existing metrics.json beside evalkit's foot metrics"
    )
    x.add_argument("--clip-npz", required=True)
    x.add_argument("--metrics-json", required=True)
    x.add_argument("--robot-config")
    x.add_argument("--floor-height", type=float, default=0.0)
    x.set_defaults(fn=_cmd_crosscheck)
    el = sub.add_parser(
        "export-long",
        help="headline metrics of a report.json in the long CSV format used by plot_metrics.py",
    )
    (
        el.add_argument("--report", required=True, help="results/<clip>/report.json"),
        el.add_argument("--out", required=True),
    )
    el.set_defaults(fn=_cmd_export_long)
    el.add_argument(
        "--metrics", help="presets and/or registry keys, comma separated (default: quick)"
    )
    esu = sub.add_parser(
        "export-summary",
        help="one filtered CSV (clip x method x metric) from results/<clip>/report.json files",
    )
    (
        esu.add_argument("--reports-dir", default="results"),
        esu.add_argument("--out", default="results/summary_gmr_vs_omni.csv"),
    )
    (
        esu.add_argument("--clips", default="1137,377,2367,1000"),
        esu.add_argument("--methods", default="gmr,omni"),
    )
    esu.add_argument(
        "--clips-config", default=None, help="default: the packaged configs/clips.yaml"
    )
    esu.add_argument(
        "--metrics",
        default="full",
        help="presets and/or registry keys, comma separated (default: full)",
    )
    esu.set_defaults(fn=_cmd_export_summary)
    cs = sub.add_parser(
        "check-scenarios",
        help="run each clip's scenario trigger and success detector on the HUMAN reference only",
    )
    (
        cs.add_argument("--clips", default="1137,377,2367,1000"),
        cs.add_argument("--npz-dir", default="data/common"),
    )
    cs.add_argument(
        "--method",
        default="omni",
        help="which converted npz supplies the human arrays (default: omni)",
    )
    cs.add_argument("--clips-config", default=None)
    cs.add_argument(
        "--scenario",
        help="a built-in name or a scenario YAML (e.g. from new-scenario) "
        "used for every clip instead of configs/clips.yaml",
    )
    cs.add_argument(
        "--plain",
        action="store_true",
        help="the long plain-text output instead of the short summary",
    )
    cs.add_argument("--no-color", action="store_true", help="never use colour")
    cs.set_defaults(fn=_cmd_check_scenarios)
    su = sub.add_parser(
        "summary", help="readable terminal summary of one or more report.json files (reads only)"
    )
    su.add_argument(
        "reports", nargs="+", help="report.json file(s); one column per run, one table per clip"
    )
    su.add_argument("--no-color", action="store_true", help="never use colour")
    su.add_argument(
        "--verbose",
        action="store_true",
        help="print every warning in full instead of one line per kind",
    )
    su.add_argument("--json", action="store_true", help="print the grouped table as JSON instead")
    su.add_argument(
        "--rules",
        metavar="FILE",
        help="rules file v1 (yours; read only): per candidate met / not met / "
        "not evaluated, no overall verdict",
    )
    su.set_defaults(fn=_cmd_summary)
    su.add_argument(
        "--curves",
        action="extend",
        nargs="+",
        default=[],
        metavar="FILE",
        help="gap_curves.json of the clips, one per clip (--curves A B or repeated): per-frame "
        "passing targets, worst frames and hard limits; a missing or incomplete curve stays "
        "not evaluated",
    )
    su.add_argument(
        "--targets-report",
        metavar="NEW_FILE",
        help="with --rules: also write the report.json records with the new key "
        "passing_targets, as the page's Full results export does (a new file; the reports are "
        "never changed)",
    )
    ns = sub.add_parser(
        "new-scenario", help="validate scenario-builder choices (JSON) and write the scenario YAML"
    )
    (
        ns.add_argument(
            "--from",
            dest="choices",
            required=True,
            help="choices JSON, same fields as the builder page",
        ),
        ns.add_argument("--out", required=True),
    )
    ns.set_defaults(fn=_cmd_new_scenario)
    sv = sub.add_parser(
        "serve",
        help="serve an exported site on 127.0.0.1 only, with a bounded "
        "/api/validate for the builder page",
    )
    (
        sv.add_argument("--site", required=True, help="folder written by export-site"),
        sv.add_argument("--port", type=int, default=8765),
    )
    (
        sv.add_argument("--npz-dir", default="data/common"),
        sv.add_argument("--clips-config", default=None),
    )
    sv.add_argument(
        "--applied-root",
        help="folder site/applied/ that POST /api/apply writes into (default: "
        "$EVALKIT_SITE_ROOT/applied or ./site/applied)",
    )
    sv.add_argument(
        "--user-dir",
        help="folder for your own interaction types (default: $EVALKIT_USER_DIR or ./configs/user)",
    )
    sv.set_defaults(fn=_cmd_serve)
    es = sub.add_parser(
        "export-site", help="manifest.json, videos and index.html for a static results viewer"
    )
    es.add_argument(
        "--reports",
        nargs="+",
        required=True,
        help="results/<clip> directories (each with report.json)",
    )
    es.add_argument("--videos", help="directory the paths in configs/videos.yaml are relative to")
    (
        es.add_argument(
            "--videos-config", default=None, help="default: the packaged configs/videos.yaml"
        ),
        es.add_argument("--out", required=True),
    )
    es.add_argument(
        "--npz-dir",
        default="data/common",
        help="converted clips written by `report` (read, never copied)",
    )
    (
        es.add_argument("--robot-config"),
        es.add_argument("--index", help="your index.html (copied into the site)"),
    )
    es.add_argument(
        "--metrics",
        default="full",
        help="presets and/or keys whose values go into the manifest (default: full)",
    )
    es.add_argument(
        "--runs-root",
        help="runs_fixed folder: only file EXISTENCE per clip/method is "
        "listed on the overview page",
    )
    es.add_argument(
        "--charts",
        help="folder with grouped_clip_<clip>.csv/.png/.svg from "
        "plot_metrics.py (copied for the drill-down)",
    )
    es.add_argument(
        "--composites", help="folder with composite .mp4 + .panels.json from make_composites2.py"
    )
    es.set_defaults(fn=_cmd_export_site)
    lm = sub.add_parser(
        "list-metrics",
        help="key, stage, unit, scope, origin, sources, needs, verified status of every metric",
    )
    lm.add_argument("--metrics", help="only these presets/keys (default: all)")
    lm.set_defaults(fn=_cmd_list_metrics)
    ci = sub.add_parser("cite", help="source and deviation text for selected metrics")
    ci.add_argument(
        "--metrics", required=True, help="presets and/or registry keys, comma separated"
    )
    ci.set_defaults(fn=_cmd_cite)
    mt = sub.add_parser(
        "metrics-table", help="print the flat metric list per stage and the derived-metrics table"
    )
    mt.add_argument("--markdown", action="store_true")
    mt.set_defaults(fn=_cmd_metrics_table)
    s = sub.add_parser("synth", help="write a synthetic two-person clip")
    s.add_argument("--out", required=True)
    s.set_defaults(fn=_cmd_synth)
    a = p.parse_args(argv)
    a.threshold_origins = threshold_origins(sys.argv[1:] if argv is None else argv)
    if hasattr(a, "near_ground"):
        a.settings = build_settings(a, sys.argv[1:] if argv is None else argv)
    from .schemas import SchemaError

    try:
        return a.fn(a)
    except SchemaError as error:  # another schema or a newer version: its message, no traceback
        raise SystemExit(f"evalkit {a.cmd}: {error}") from None


if __name__ == "__main__":
    raise SystemExit(main())
