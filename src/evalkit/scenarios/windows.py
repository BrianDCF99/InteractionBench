"""Pure contact-window, phase and success-criterion logic. Arrays in, plain values out."""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np

PHASE_NAMES = ("none", "approach", "contact", "hold", "release")  # index = label value


def find_contact_windows(
    d, tau: float, k: int, margin: float = 0.0, hysteresis: bool = True, k_end: int = None
) -> list:
    """Contact windows [start, end) from a distance series (apply to HUMAN data).

    Start: d < tau for >= k consecutive frames; start is the first frame of that run.
    End: d > tau + margin for >= k_end (default k) consecutive frames; end is the first frame
    of that run. Without hysteresis the end threshold is tau itself (margin ignored), so a
    series that flickers around tau splits into several windows. A window still open at the
    last frame ends at T. NaN frames never satisfy either condition.
    """
    if k < 1 or (k_end is not None and k_end < 1):
        raise ValueError("k and k_end must be >= 1")
    d = np.asarray(d, dtype=np.float64)
    k_end = k if k_end is None else k_end
    end_thr = tau + margin if hysteresis else tau
    windows, inside, below, above, start = [], False, 0, 0, 0
    for t in range(len(d)):
        if not inside:
            below = below + 1 if d[t] < tau else 0
            if below >= k:
                inside, start, above = True, t - k + 1, 0
        else:
            above = above + 1 if d[t] > end_thr else 0
            if above >= k_end:
                windows.append((start, t - k_end + 1))
                inside, below = False, 0
    if inside:
        windows.append((start, len(d)))
    return windows


def phase_ranges(T: int, windows, hold_trim_frac: float = 0.2) -> list:
    """Per window: approach, contact, hold, release as half-open (start, end) frame ranges.

    approach = previous window's end (or frame 0) up to the window start.
    hold = the window minus its first and last floor(hold_trim_frac * n) frames;
    contact = the trimmed start, release = the trimmed end.
    """
    if not 0.0 <= hold_trim_frac < 0.5:
        raise ValueError(f"hold_trim_frac must be in [0, 0.5), got {hold_trim_frac}")
    out, prev_end = [], 0
    for s, e in windows:
        trim = int(np.floor(hold_trim_frac * (e - s)))
        out.append(
            {
                "approach": (prev_end, s),
                "contact": (s, s + trim),
                "hold": (s + trim, e - trim),
                "release": (e - trim, e),
            }
        )
        prev_end = e
    return out


def phase_labels(T: int, windows, hold_trim_frac: float = 0.2) -> np.ndarray:
    """(T,) int8 labels indexing PHASE_NAMES; frames outside any phase are 0 ('none')."""
    lab = np.zeros(T, dtype=np.int8)
    for ranges in phase_ranges(T, windows, hold_trim_frac):
        for name, (a, b) in ranges.items():
            lab[a:b] = PHASE_NAMES.index(name)
    return lab


def window_mask(T: int, windows) -> np.ndarray:
    m = np.zeros(T, dtype=bool)
    for s, e in windows:
        m[s:e] = True
    return m


def runs(mask) -> list:
    """Maximal runs of True as half-open (start, end)."""
    m = np.concatenate([[False], np.asarray(mask, dtype=bool), [False]])
    edges = np.flatnonzero(m[1:] != m[:-1])
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2], strict=False)]


def _pos_std(p: np.ndarray) -> float:
    return float(np.sqrt(p.var(axis=0).sum()))


def handshake_success(
    d,
    mask,
    dist_m: float = 0.3,
    min_frames: int = 10,
    max_std_m: float = 0.15,
    std_of: str = "distance",
    positions=None,
) -> dict:
    """>= min_frames consecutive in-window frames with d < dist_m AND std over the run < max_std_m.

    NOTE: with std_of='distance' the std criterion can never fail when max_std_m >= dist_m / 2,
    because values in [0, dist_m) have population std < dist_m / 2. The output flags this
    (`std_criterion_can_fail`). std_of='position' uses the spread of `positions` (T,3) over the
    run instead (sqrt of summed per-axis variance).
    """
    d = np.asarray(d, dtype=np.float64)
    if std_of not in ("distance", "position"):
        raise ValueError("std_of must be 'distance' or 'position'")
    if std_of == "position" and positions is None:
        raise ValueError("std_of='position' needs positions (T,3)")
    ok = (d < dist_m) & np.asarray(mask, dtype=bool)
    rs = runs(ok)
    qualifying = []
    for s, e in rs:
        if e - s < min_frames:
            continue
        sd = float(d[s:e].std()) if std_of == "distance" else _pos_std(np.asarray(positions)[s:e])
        if sd < max_std_m:
            qualifying.append({"start": s, "end": e, "std_m": sd})
    return {
        "success": bool(qualifying),
        "longest_run_frames": max((e - s for s, e in rs), default=0),
        "n_qualifying_runs": len(qualifying),
        "qualifying_runs": qualifying,
        "std_of": std_of,
        "dist_m": dist_m,
        "min_frames": min_frames,
        "max_std_m": max_std_m,
        "std_criterion_can_fail": bool(std_of == "position" or dist_m / 2 > max_std_m),
        **_closeness(d, np.asarray(mask, dtype=bool), ok, dist_m),
    }


def _closeness(d, mask, ok, dist_m: float) -> dict:
    """How near the yes/no was, beside it (added information only; it does not enter the success
    logic). d: per-frame distance, mask: window,
    ok: frames of the window that meet the per-frame criterion. margin_m = threshold - closest
    gap: positive = the closest frame is that far
    inside the threshold, negative = it misses the threshold by that much, None when the window
    holds no finite value."""
    inwin = np.asarray(d, dtype=np.float64)[mask]
    inwin = inwin[np.isfinite(inwin)]
    closest = float(inwin.min()) if inwin.size else None
    return {
        "closest_gap_m": closest,
        "n_window_frames": int(mask.sum()),
        "n_frames_under_threshold": int(np.asarray(ok).sum()),
        "margin_m": None if closest is None else float(dist_m - closest),
        "margin_note": "threshold minus the closest gap in the window: positive = inside the threshold by that much, negative = misses it by that much",  # noqa: E501 (retained literal/expectation)
        "threshold_label": f"at default threshold {dist_m:g} m",
    }


def hug_success(
    wrist_d,
    mask,
    dist_m: float = 0.45,
    min_frames: int = 3,
    wrists: str = "any",
    agents: str = "any",
) -> dict:
    """wrist_d: (A, W, T) distances from each agent's wrists to the partner torso.

    Per agent, 'any' / 'both' wrists must be within dist_m; across agents 'any' / 'both'
    must satisfy that. Success = in-window run of >= min_frames frames.
    """
    if wrists not in ("any", "both") or agents not in ("any", "both"):
        raise ValueError("wrists and agents must each be 'any' or 'both'")
    near = np.asarray(wrist_d, dtype=np.float64) < dist_m
    per_agent = near.any(axis=1) if wrists == "any" else near.all(axis=1)
    frame = per_agent.any(axis=0) if agents == "any" else per_agent.all(axis=0)
    rs = runs(frame & np.asarray(mask, dtype=bool))
    longest = max((e - s for s, e in rs), default=0)
    m = np.asarray(mask, dtype=bool)
    return {
        "success": longest >= min_frames,
        "longest_run_frames": longest,
        "dist_m": dist_m,
        "min_frames": min_frames,
        "wrists": wrists,
        "agents": agents,
        **_closeness(
            np.min(np.asarray(wrist_d, dtype=np.float64), axis=(0, 1)), m, frame & m, dist_m
        ),
    }


def distance_duration_success(
    agent_d, mask, dist_m: float, min_frames: int, pairs: str = "any", agents: str = "any"
) -> dict:
    """Generic success: distance below dist_m for >= min_frames CONSECUTIVE in-window frames.

    agent_d: list with one (P, T) array per measured agent (P = that agent's pair distances).
    Per frame and agent, `pairs` 'any' / 'all' of its P distances must be < dist_m; across agents
    `agents`
    'any' / 'all' must satisfy that. Success = a run of >= min_frames such frames inside `mask`
    (a run is cut at every frame that fails or lies outside the window).
    """
    if pairs not in ("any", "all") or agents not in ("any", "all"):
        raise ValueError("pairs and agents must each be 'any' or 'all'")
    if min_frames < 1:
        raise ValueError("min_frames must be >= 1")
    per_agent = []
    for d in agent_d:
        near = np.asarray(d, dtype=np.float64) < dist_m  # NaN compares False
        per_agent.append(near.any(axis=0) if pairs == "any" else near.all(axis=0))
    frame = np.stack(per_agent).any(axis=0) if agents == "any" else np.stack(per_agent).all(axis=0)
    rs = runs(frame & np.asarray(mask, dtype=bool))
    longest = max((e - s for s, e in rs), default=0)
    return {
        "success": longest >= min_frames,
        "longest_run_frames": longest,
        "dist_m": dist_m,
        "min_frames": min_frames,
        "pairs": pairs,
        "agents": agents,
        "qualifying_runs": [{"start": s, "end": e} for s, e in rs if e - s >= min_frames],
    }


def window_share(value) -> Fraction:
    """Validate the declared decimal fraction, without floating-point ceil errors."""
    if (
        isinstance(value, (bool, str))
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or not 0 < value <= 1
    ):
        raise ValueError("success.share_of_window must be a finite fraction above 0 and at most 1")
    return Fraction(str(value))


def distance_share_success(agent_d, mask, dist_m, share_of_window, pairs="any", agents="any"):
    """Distance < dist_m for ceil(share * human-window frames), anywhere in that window.

    A missing distance does not satisfy the rule and does not shrink the denominator.
    Pairs and agents use the same per-frame any/all meanings as distance_duration_success.
    Empty windows never succeed. This is a reader-selected rule, not a calibrated default.
    """
    share = window_share(share_of_window)
    if pairs not in ("any", "all") or agents not in ("any", "all"):
        raise ValueError("pairs and agents must each be 'any' or 'all'")
    if (
        isinstance(dist_m, bool)
        or not isinstance(dist_m, (int, float))
        or not math.isfinite(dist_m)
        or dist_m <= 0
    ):
        raise ValueError("success.dist_m must be finite and above 0")
    m = np.asarray(mask, dtype=bool)
    if m.ndim != 1 or not len(agent_d):
        raise ValueError("a share rule needs a one-dimensional window and measured agents")
    distances = []
    for values in agent_d:
        d = np.asarray(values, dtype=float)
        if d.ndim != 2 or not d.shape[0] or d.shape[1] != len(m):
            raise ValueError("each agent needs pair distances aligned to the window frames")
        if np.any(np.isfinite(d) & (d < 0)):
            raise ValueError("pair distances cannot be negative")
        d = np.where(np.isfinite(d), d, np.inf)
        distances.append(d.min(axis=0) if pairs == "any" else d.max(axis=0))
    stacked = np.stack(distances)
    d = stacked.min(axis=0) if agents == "any" else stacked.max(axis=0)
    ok = (d < dist_m) & m
    n = int(m.sum())
    required = math.ceil(share * n)
    count = int(ok.sum())
    rs = runs(ok)
    return {
        "success": bool(n and count >= required),
        "dist_m": dist_m,
        "share_of_window": float(share),
        "required_window_frames": required,
        "observed_window_share": count / n if n else None,
        "longest_run_frames": max((b - a for a, b in rs), default=0),
        "pairs": pairs,
        "agents": agents,
        "qualifying_runs": [{"start": a, "end": b} for a, b in rs],
        **_closeness(d, m, ok, dist_m),
    }
