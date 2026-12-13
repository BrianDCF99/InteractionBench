"""Scenario spec (YAML) and its use on the HUMAN data: contact distance, windows, phases.

Roles (evalkit.keypoints.ROLES) are the vocabulary; 'torso' as the partner side of a pair
means the partner's oriented torso box (evalkit.geometry.torso_box).
Pair semantics: pair {a, b} is agent1.a <-> agent2.b; with symmetric: true, agent2.a <-> agent1.b
is added too. The contact distance of a frame is the minimum over all pair series.
"""

from __future__ import annotations

import dataclasses
import itertools
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from .. import thresholds as TH
from ..geometry import point_to_box, torso_box
from ..keypoints import ROLES
from .windows import (
    distance_duration_success,
    distance_share_success,
    find_contact_windows,
    handshake_success,
    hug_success,
    phase_labels,
    phase_ranges,
    window_mask,
    window_share,
)

KNOWN_METRICS = frozenset(
    {
        "foot_skating",
        "foot_floor_penetration",
        "inter_robot_penetration",
        "jerk",
        "contact_preservation",
        "awd",
        "jpe",
        "f1_whole_clip",
        "f1_in_window",
        "f1_wrist_pdf",
        "hand_gap",
        "success",
        "wrist_in_torso",
    }
)
SUCCESS_TYPES = ("handshake", "hug", "distance_duration", "distance_share", "none")
BUILTIN_DIR = Path(__file__).parent


@dataclass(frozen=True)
class PairSpec:
    a: str
    b: str
    symmetric: bool = False


@dataclass(frozen=True)
class Scenario:
    name: str
    contact_pairs: tuple
    tau_m: float
    k_frames: int
    margin_m: float
    hysteresis: bool
    k_end_frames: int
    hold_trim_frac: float
    torso_depth_m: float
    torso_margin_m: float
    success: dict
    whole_clip_metrics: tuple
    in_window_metrics: tuple
    tuned: bool = True
    expect_contact: bool = True
    forbidden_pairs: tuple = ()
    forbidden_tau_m: float = 0.2
    basis: dict = field(
        default_factory=dict
    )  # threshold key -> {basis, source}, from the scenario file's `basis:` (a missing entry is a stated guess)  # noqa: E501 (retained literal/expectation)
    origin: dict = field(
        default_factory=dict
    )  # threshold key -> where the value used came from (evalkit.thresholds.origin_*)
    source_file: str = None  # file name the scenario was read from (None: built in code)
    source_sha256: str = None

    def threshold_values(self) -> dict:
        """key -> (value, unit) of every threshold this scenario uses. A key is `section.name` as
        in the scenario file."""
        v = {
            "trigger.tau_m": (self.tau_m, "m"),
            "trigger.k_frames": (self.k_frames, "frames"),
            "trigger.margin_m": (self.margin_m, "m"),
            "trigger.k_end_frames": (self.k_end_frames, "frames"),
            "trigger.hysteresis": (self.hysteresis, ""),
            "phases.hold_trim_frac": (self.hold_trim_frac, "fraction of the window"),
        }
        if any(p.b == "torso" for p in self.contact_pairs):
            v["torso_box.depth_m"] = (self.torso_depth_m, "m")
            v["torso_box.margin_m"] = (self.torso_margin_m, "m")
        for k, unit in (
            ("dist_m", "m"),
            ("min_frames", "frames"),
            ("share_of_window", "fraction of the window"),
            ("max_std_m", "m"),
            ("wrists", ""),
            ("pairs", ""),
            ("agents", ""),
        ):
            if k in self.success:
                v[f"success.{k}"] = (self.success[k], unit)
        if self.forbidden_pairs:
            v["sanity.tau_m"] = (self.forbidden_tau_m, "m")
        return v

    def thresholds(self) -> dict:
        """key -> record {value, unit, basis, basis_source, origin} for every threshold of this
        scenario (what report.json meta.thresholds holds)."""
        out = {}
        for k, (val, unit) in self.threshold_values().items():
            out[k] = TH.entry(
                val,
                unit,
                self.basis.get(k) or TH.default_basis(),
                self.origin.get(k) or TH.origin_user("scenario built in code (no file)"),
                changeable="scenario file (trigger keys: clips.yaml override)",
            )
        return out

    def params(self) -> dict:
        """Everything that shaped the output; stored in every scenario result."""
        return {
            "scenario": self.name,
            "tuned": self.tuned,
            "basis_summary": TH.summary_text(TH.summarize(self.thresholds())),
            "tau_m": self.tau_m,
            "k_frames": self.k_frames,
            "k_end_frames": self.k_end_frames,
            "margin_m": self.margin_m,
            "hysteresis": self.hysteresis,
            "hold_trim_frac": self.hold_trim_frac,
            "torso_depth_m": self.torso_depth_m,
            "torso_margin_m": self.torso_margin_m,
            "contact_pairs": [(p.a, p.b, p.symmetric) for p in self.contact_pairs],
            "success": dict(self.success),
            "expect_contact": self.expect_contact,
            "forbidden_tau_m": self.forbidden_tau_m,
        }

    def metrics_in_scope(self, scope: str) -> tuple:
        if scope not in ("whole_clip", "in_window"):
            raise ValueError("scope must be 'whole_clip' or 'in_window'")
        return self.whole_clip_metrics if scope == "whole_clip" else self.in_window_metrics


def _pairs(raw, what: str) -> tuple:
    out = []
    for p in raw or []:
        a, b = p["a"], p["b"]
        if a not in ROLES or (b not in ROLES and b != "torso"):
            raise ValueError(f"{what}: bad pair {p}; roles are {ROLES} (+ 'torso' as b)")
        out.append(PairSpec(a, b, bool(p.get("symmetric", False))))
    return tuple(out)


def _check_distance_duration(s: dict, contact_pairs) -> None:
    for k in ("dist_m", "min_frames"):
        if k not in s:
            raise ValueError(f"success.type distance_duration needs {k}")
    if (
        not float(s["dist_m"]) > 0
        or int(s["min_frames"]) < 1
        or int(s["min_frames"]) != s["min_frames"]
    ):
        raise ValueError("distance_duration needs dist_m > 0 and an integer min_frames >= 1")
    for k in ("pairs", "agents"):
        if s.get(k, "any") not in ("any", "all"):
            raise ValueError(f"success.{k} must be 'any' or 'all'")
    if not contact_pairs:
        raise ValueError("distance_duration success needs at least one contact pair to measure")
    if s.get("agents", "any") == "all" and not all(p.get("symmetric") for p in contact_pairs):
        raise ValueError(
            "agents: all needs every contact pair to be symmetric so both agents are measured"
        )


def _check_distance_share(s: dict, contact_pairs) -> None:
    extra = set(s) - {"type", "dist_m", "share_of_window", "pairs", "agents"}
    if extra:
        raise ValueError(f"distance_share has unsupported success fields: {sorted(extra)}")
    window_share(s.get("share_of_window"))
    distance = s.get("dist_m")
    if (
        isinstance(distance, bool)
        or not isinstance(distance, (int, float))
        or not np.isfinite(distance)
        or distance <= 0
    ):
        raise ValueError("success.dist_m must be finite and above 0")
    # Reuse the distance, pair and agent contract without adding a duration condition.
    _check_distance_duration({**s, "min_frames": 1}, contact_pairs)


SCENARIO_THRESHOLD_KEYS = frozenset(
    {
        "trigger.tau_m",
        "trigger.k_frames",
        "trigger.margin_m",
        "trigger.k_end_frames",
        "trigger.hysteresis",
        "phases.hold_trim_frac",
        "torso_box.depth_m",
        "torso_box.margin_m",
        "success.dist_m",
        "success.min_frames",
        "success.share_of_window",
        "success.max_std_m",
        "success.wrists",
        "success.pairs",
        "success.agents",
        "sanity.tau_m",
    }
)


def _read_basis(d: dict) -> dict:
    raw = d.get("basis") or {}
    if not isinstance(raw, dict):
        raise ValueError("basis must be a mapping from threshold key to {basis, source}")
    unknown = set(raw) - SCENARIO_THRESHOLD_KEYS
    if unknown:
        raise ValueError(
            f"basis names unknown thresholds {sorted(unknown)}; known: {sorted(SCENARIO_THRESHOLD_KEYS)}"  # noqa: E501 (retained literal/expectation)
        )
    return {k: TH.check_basis(k, v) for k, v in raw.items()}


def scenario_from_dict(d: dict) -> Scenario:
    for k in ("name", "contact_pairs", "trigger", "phases", "success", "metric_scope"):
        if k not in d:
            raise ValueError(f"scenario missing key {k!r}")
    t, ph, ms = d["trigger"], d["phases"], d["metric_scope"]
    success = dict(d["success"])
    if success.get("type") not in SUCCESS_TYPES:
        raise ValueError(f"success.type must be one of {SUCCESS_TYPES}")
    if success["type"] == "distance_duration":
        _check_distance_duration(success, d["contact_pairs"])
    elif success["type"] == "distance_share":
        _check_distance_share(success, d["contact_pairs"])
    whole, inw = tuple(ms.get("whole_clip") or ()), tuple(ms.get("in_window") or ())
    unknown = (set(whole) | set(inw)) - KNOWN_METRICS
    if unknown:
        raise ValueError(f"unknown metrics in metric_scope: {sorted(unknown)}")
    box = d.get("torso_box") or {}
    if not t["tau_m"] > 0 or t["k_frames"] < 1 or t.get("margin_m", 0.0) < 0:
        raise ValueError("trigger needs tau_m > 0, k_frames >= 1, margin_m >= 0")
    if not 0.0 <= ph["hold_trim_frac"] < 0.5:
        raise ValueError("phases.hold_trim_frac must be in [0, 0.5)")
    san = d.get("sanity") or {}
    scn = Scenario(
        name=str(d["name"]),
        contact_pairs=_pairs(d["contact_pairs"], "contact_pairs"),
        tau_m=float(t["tau_m"]),
        k_frames=int(t["k_frames"]),
        margin_m=float(t.get("margin_m", 0.0)),
        hysteresis=bool(t.get("hysteresis", True)),
        k_end_frames=int(t.get("k_end_frames", t["k_frames"])),
        hold_trim_frac=float(ph["hold_trim_frac"]),
        torso_depth_m=float(box.get("depth_m", 0.2)),
        torso_margin_m=float(box.get("margin_m", 0.0)),
        success=success,
        whole_clip_metrics=whole,
        in_window_metrics=inw,
        tuned=False,
        expect_contact=bool(d.get("expect_contact", True)),
        forbidden_pairs=_pairs(san.get("forbidden_pairs"), "sanity.forbidden_pairs"),
        forbidden_tau_m=float(san.get("tau_m", 0.2)),
        basis=_read_basis(d),
    )
    # `tuned` (kept for old readers) is true only when EVERY threshold is calibrated; a file's own
    # `tuned: true` can no longer make it so,
    # and `tuned: false` (the stubs) stays false
    ents = scn.thresholds()
    return dataclasses.replace(
        scn,
        tuned=bool(d.get("tuned", True))
        and bool(ents)
        and all(e["basis"] == "calibrated" for e in ents.values()),
    )


def untuned_warning(scn: Scenario) -> str:
    """The warning an untuned scenario carries: it names what the thresholds actually rest on
    instead of calling every one a placeholder."""
    c = TH.summarize(scn.thresholds())
    return (
        f"scenario {scn.name!r} is untuned: none of its {c['total']} thresholds is calibrated ({TH.summary_text(c)}); "  # noqa: E501 (retained literal/expectation)
        "the basis and origin of each are in meta.thresholds"
    )


TRIGGER_KEYS = ("tau_m", "k_frames", "margin_m", "hysteresis", "k_end_frames")
DEFAULT_CLIPS_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "clips.yaml"


def load_scenario(
    name_or_path,
    trigger_overrides: dict = None,
    override_source: str = "clips.yaml trigger override",
) -> Scenario:
    """A built-in name ('handshake') or a path to a YAML file; `trigger_overrides` replaces keys
    of its `trigger`.
    Each threshold's origin is recorded: 'default' for a value read from a shipped scenario file
    untouched (file name and sha256), 'user' for a value
    from any other file, from a trigger override (`override_source` says where it came from) or
    from a file the Rules page wrote."""
    p = Path(name_or_path)
    if not p.suffix:
        p = BUILTIN_DIR / f"{name_or_path}.yaml"
    text = p.read_text()
    d = yaml.safe_load(text)
    shipped = p.resolve().parent == BUILTIN_DIR.resolve()
    keys_overridden, was = set(), dict(d.get("trigger") or {})
    if trigger_overrides:
        bad = set(trigger_overrides) - set(TRIGGER_KEYS)
        if bad:
            raise ValueError(
                f"unknown trigger override keys {sorted(bad)}; allowed: {TRIGGER_KEYS}"
            )
        d["trigger"] = {**d["trigger"], **trigger_overrides}
        keys_overridden = {f"trigger.{k}" for k in trigger_overrides}
    scn = scenario_from_dict(d)
    sha = TH.sha256_file(p)
    made_by = (
        (d.get("provenance") or {}).get("created_by")
        if isinstance(d.get("provenance"), dict)
        else None
    )
    ref = None  # the shipped scenario of the same name, to say whether a user value equals its default  # noqa: E501 (retained literal/expectation)
    if not shipped and (BUILTIN_DIR / f"{scn.name}.yaml").is_file():
        ref = scenario_from_dict(
            yaml.safe_load((BUILTIN_DIR / f"{scn.name}.yaml").read_text())
        ).threshold_values()
    origin = {}
    for k, (val, _unit) in scn.threshold_values().items():
        same = None if ref is None or k not in ref else ref[k][0] == val
        if k in keys_overridden:
            origin[k] = TH.origin_user(
                override_source, p.name, sha, was.get(k[len("trigger.") :]) == val
            )
        elif shipped:
            origin[k] = TH.origin_default(p.name, sha)
        elif made_by == "rules_page":
            origin[k] = TH.origin_user(f"Rules page (scenario file {p.name})", p.name, sha, same)
        else:
            origin[k] = TH.origin_user(f"scenario file {p.name}", p.name, sha, same)
    if (
        made_by == "rules_page"
    ):  # a value the user set on the Rules page with no basis of its own is that user's stated guess  # noqa: E501 (retained literal/expectation)
        scn = dataclasses.replace(
            scn,
            basis={
                **{
                    k: TH.default_basis("set by the user on the Rules page; no source given")
                    for k in scn.threshold_values()
                },
                **scn.basis,
            },
        )
    return dataclasses.replace(scn, origin=origin, source_file=p.name, source_sha256=sha)


def load_clip_defaults(path=None) -> dict:
    """{clip_id: {'scenario': name, 'trigger': {...}}} from configs/clips.yaml (or `path`)."""
    f = Path(path) if path else DEFAULT_CLIPS_CONFIG
    return {str(k): v for k, v in (yaml.safe_load(f.read_text()).get("clips") or {}).items()}


def scenario_for_clip(clip_id, path=None):
    """(Scenario, origin text) chosen from clips.yaml for a clip id; ValueError if the clip is not
    listed."""
    table = load_clip_defaults(path)
    e = table.get(str(clip_id))
    if e is None:
        raise ValueError(
            f"clip {clip_id} is not in the clips config "
            f"({path or DEFAULT_CLIPS_CONFIG}); pass --scenario"
        )
    ov = dict(e.get("trigger") or {})
    return load_scenario(
        e["scenario"],
        ov,
        f"clips.yaml override ({Path(path).name if path else DEFAULT_CLIPS_CONFIG.name})",
    ), f"clip {clip_id} -> {e['scenario']} (clips.yaml, trigger overrides: {ov or 'none'})"


@dataclass
class PairSeries:
    agent_a: int  # the agent whose role `a` is measured (1 or 2)
    role_a: str
    role_b: str
    d: np.ndarray  # (T,) metres


def pair_distance_series(
    pairs,
    kp1: dict,
    kp2: dict,
    torso_depth_m: float,
    torso_margin_m: float = 0.0,
    depth_scale: float = 1.0,
    torso_distance: str = "surface",
) -> list:
    """Distance series per pair. kp1/kp2: role -> (T,3). depth_scale scales the torso-box depth
    (1.0 for the human, robot/human height ratio for a robot). For 'torso' pairs,
    torso_distance is 'surface' (to the box surface, 0 inside) or 'center' (to the box centre)."""
    if torso_distance not in ("surface", "center"):
        raise ValueError("torso_distance must be 'surface' or 'center'")
    boxes = {}

    def box(kp, key):
        if key not in boxes:
            boxes[key] = torso_box(
                kp["pelvis"],
                kp["left_shoulder"],
                kp["right_shoulder"],
                torso_depth_m * depth_scale,
                torso_margin_m,
            )
        return boxes[key]

    out = []
    for p in pairs:
        legs = [(1, kp1, kp2, 2)] + ([(2, kp2, kp1, 1)] if p.symmetric else [])
        for agent, ka, kb, partner in legs:
            if p.b == "torso" and torso_distance == "center":
                d = np.linalg.norm(ka[p.a] - box(kb, partner)[0], axis=-1)
            elif p.b == "torso":
                d, _ = point_to_box(ka[p.a], box(kb, partner))
            else:
                d = np.linalg.norm(ka[p.a] - kb[p.b], axis=-1)
            out.append(PairSeries(agent, p.a, p.b, d))
    return out


def min_distance(series) -> np.ndarray:
    return np.min(np.stack([s.d for s in series]), axis=0)


def contact_link_pairs(pairs, role_to_link: dict, torso_links, link_names) -> list:
    """Scenario pairs -> sorted (i, j) link-index pairs (i into robot 1, j into robot 2), for
    inter_robot_penetration(contact_pairs=...). 'torso' expands to `torso_links`."""
    names = list(link_names)
    out = set()
    for p in pairs:
        a_links = [role_to_link[p.a]]
        b_links = list(torso_links) if p.b == "torso" else [role_to_link[p.b]]
        for a in a_links:
            for b in b_links:
                out.add((names.index(a), names.index(b)))
                if p.symmetric:
                    out.add((names.index(b), names.index(a)))
    return sorted(out)


@dataclass
class HumanAnalysis:
    params: dict
    n_frames: int
    series: list = field(repr=False)
    d_contact: np.ndarray = field(repr=False, default=None)
    windows: list = field(default_factory=list)
    phases: list = field(default_factory=list)
    phase_labels: np.ndarray = field(repr=False, default=None)
    warnings: list = field(default_factory=list)

    @property
    def mask(self) -> np.ndarray:
        return window_mask(self.n_frames, self.windows)

    def to_dict(self) -> dict:
        return {
            **self.params,
            "n_frames": self.n_frames,
            "windows": [list(w) for w in self.windows],
            "n_windows": len(self.windows),
            "n_window_frames": int(self.mask.sum()),
            "phases": [{k: list(v) for k, v in ph.items()} for ph in self.phases],
            "warnings": self.warnings,
        }


def analyze_human(scn: Scenario, kp1: dict, kp2: dict) -> HumanAnalysis:
    """Contact windows and phases for a scenario, from HUMAN keypoints (unscaled metres)."""
    T = len(kp1["pelvis"])
    warnings = [] if scn.tuned else [untuned_warning(scn)]
    if not scn.contact_pairs:
        return HumanAnalysis(
            scn.params(), T, [], None, [], [], np.zeros(T, dtype=np.int8), warnings
        )
    series = pair_distance_series(
        scn.contact_pairs, kp1, kp2, scn.torso_depth_m, scn.torso_margin_m
    )
    d = min_distance(series)
    windows = find_contact_windows(
        d, scn.tau_m, scn.k_frames, scn.margin_m, scn.hysteresis, scn.k_end_frames
    )
    return HumanAnalysis(
        scn.params(),
        T,
        series,
        d,
        windows,
        phase_ranges(T, windows, scn.hold_trim_frac),
        phase_labels(T, windows, scn.hold_trim_frac),
        warnings,
    )


def evaluate_success(scn: Scenario, series, mask, kp1: dict = None, kp2: dict = None) -> dict:
    """Success criterion on ROBOT pair series (from pair_distance_series on robot keypoints),
    restricted to the human contact-window `mask`."""
    s = scn.success
    kind = s["type"]
    if kind == "none":
        return {"type": "none", "success": None}
    if kind == "handshake":
        if len(series) != 1:
            raise ValueError("handshake success expects exactly one pair series")
        pos = None
        if s.get("std_of", "distance") == "position":
            a, b = scn.contact_pairs[0].a, scn.contact_pairs[0].b
            pos = (kp1[a] + kp2[b]) / 2
        r = handshake_success(
            series[0].d,
            mask,
            s.get("dist_m", 0.3),
            s.get("min_frames", 10),
            s.get("max_std_m", 0.15),
            s.get("std_of", "distance"),
            pos,
        )
    elif kind in ("distance_duration", "distance_share"):
        by_agent = {}
        for ps in series:
            by_agent.setdefault(ps.agent_a, []).append(ps.d)
        compute = distance_share_success if kind == "distance_share" else distance_duration_success
        r = compute(
            [np.stack(by_agent[a]) for a in sorted(by_agent)],
            mask,
            float(s["dist_m"]),
            s["share_of_window"] if kind == "distance_share" else int(s["min_frames"]),
            s.get("pairs", "any"),
            s.get("agents", "any"),
        )
    else:  # hug
        by_agent = {}
        for ps in series:
            by_agent.setdefault(ps.agent_a, {})[ps.role_a] = ps.d
        if s.get("agents", "any") == "both" and len(by_agent) < 2:
            raise ValueError("agents: both needs symmetric pairs so both agents are measured")
        wd = np.stack(
            [np.stack([by_agent[a][r] for r in sorted(by_agent[a])]) for a in sorted(by_agent)]
        )
        r = hug_success(
            wd,
            mask,
            s.get("dist_m", 0.45),
            s.get("min_frames", 3),
            s.get("wrists", "any"),
            s.get("agents", "any"),
        )
    return {"type": kind, **r}


def evaluate_reach(scn: Scenario, kp1: dict, kp2: dict, depth_scale: float = 1.0) -> dict:
    """Reach sanity check on ROBOT keypoints: contact should be zero. Passes if no frame has
    a forbidden pair closer than forbidden_tau_m. There are no should-contact frames, so
    n_contact_frames is 0 and any F1 computed against it is NaN."""
    series = pair_distance_series(
        scn.forbidden_pairs, kp1, kp2, scn.torso_depth_m, scn.torso_margin_m, depth_scale
    )
    n = int((min_distance(series) < scn.forbidden_tau_m).sum()) if series else 0
    T = len(kp1["pelvis"])
    return {
        "pass": n == 0,
        "n_robot_contact_frames": n,
        "tau_m": scn.forbidden_tau_m,
        "n_frames": T,
        "n_contact_frames": 0,
    }


DEFAULT_SWEEP_TAUS_M = (0.2, 0.35, 0.5)
DEFAULT_SWEEP_KS = (3, 5, 10)


def window_sensitivity(
    scn: Scenario,
    d_human,
    robot_series,
    kp1=None,
    kp2=None,
    taus=DEFAULT_SWEEP_TAUS_M,
    ks=DEFAULT_SWEEP_KS,
) -> dict:
    """Re-run window detection (and the success criterion) over a tau x k grid and say whether
    the windows and the success result are stable. The scenario's own (tau, k) is always a cell
    and is the reference. k_end follows k in the other cells."""
    d_human = np.asarray(d_human, dtype=np.float64)
    T = len(d_human)
    ref = (scn.tau_m, scn.k_frames)
    cells = sorted(set(itertools.product(taus, ks)) | {ref})

    def run(tau, k):
        k_end = scn.k_end_frames if (tau, k) == ref else k
        w = find_contact_windows(d_human, tau, k, scn.margin_m, scn.hysteresis, k_end)
        ok = None
        if scn.success["type"] != "none":
            ok = evaluate_success(scn, robot_series, window_mask(T, w), kp1, kp2)["success"]
        return w, ok

    ref_w, ref_ok = run(*ref)
    grid, shifts = [], []
    for tau, k in cells:
        w, ok = run(tau, k)
        same = w == ref_w
        shift = None
        if not same and len(w) == len(ref_w) and w:
            shift = max(
                max(abs(a - c), abs(b - e)) for (a, b), (c, e) in zip(w, ref_w, strict=False)
            )
            shifts.append(shift)
        grid.append(
            {
                "tau_m": tau,
                "k_frames": k,
                "windows": [list(x) for x in w],
                "n_windows": len(w),
                "windows_match_reference": same,
                "success": ok,
                "max_boundary_shift_frames": shift,
            }
        )
    n_distinct = len({tuple(map(tuple, c["windows"])) for c in grid})
    oks = {c["success"] for c in grid}
    win_stable, ok_stable = n_distinct == 1, len(oks) == 1
    whole = [c["windows"] == [[0, T]] for c in grid]
    n_whole = int(sum(whole))
    return {
        "n_cells_window_is_whole_clip": n_whole,
        "n_cells": len(grid),
        "degenerate": bool(n_whole == len(grid)),
        "reference_cell": {"tau_m": ref[0], "k_frames": ref[1]},
        "taus_m": [float(t) for t in taus],
        "ks_frames": [int(k) for k in ks],
        "windows_stable": win_stable,
        "success_stable": ok_stable,
        "n_distinct_window_sets": n_distinct,
        "summary": (
            "windows IDENTICAL across the grid"
            if win_stable
            else f"windows FLIP across the grid: {n_distinct} distinct window sets"
            + (
                f", boundaries move up to {max(shifts)} frames where the window count matches"
                if shifts
                else ""
            )
        )
        + ("; success result stable" if ok_stable else "; success result FLIPS across the grid")
        + (
            f"; DEGENERATE: the window is the WHOLE CLIP in {n_whole} of "
            f"{len(grid)} cells, so 'stable' only means "
            "this grid cannot tell the cells apart (the human is inside the "
            "threshold for the entire clip)"
            if n_whole
            else ""
        ),
        "grid": grid,
    }
