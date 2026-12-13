"""Metric selection for report / export-long / plots: headline values, 'not run: <reason>', and the
references footer."""

from __future__ import annotations

import math

from .registry import effective_key, expand_keys, flags, load_registry, source_text

NAN = float("nan")
_HAND = {
    "hand_gap_wrist_min4_hug": ("hug", "wrist_link"),
    "hand_gap_wrist_rr_handshake": ("handshake", "wrist_link"),
    "hand_gap_handbody_min4_hug": ("hug", "hand_body"),
    "hand_gap_handbody_rr_handshake": ("handshake", "hand_body"),
}
_PROBE = {
    "foot_penetration_max_depth": ["whole_clip.foot_floor_penetration"],
    "true_sole_foot_height": ["whole_clip.foot_floor_penetration"],
    "baseline_f1": ["whole_clip.f1"],
}


def _value_text(v) -> str:
    """A headline value for the table: n/a for a missing or NaN value."""
    from .report import fmt

    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "n/a"
    return fmt(float(v), 4)


def _at(node, *path):
    for k in path:
        if not isinstance(node, dict) or k not in node:
            return None
        node = node[k]
    return node


def _num(x):
    return x if isinstance(x, (int, float)) and not isinstance(x, bool) else None


def _worse(vals):
    v = [x for x in map(_num, vals) if x is not None and not math.isnan(x)]
    return max(v) if v else None


def _both(res, scope, *p):
    return [_at(res.get(scope) or {}, *p[:1], r, *p[1:]) for r in ("robot1", "robot2")]


def _present(res, rk: str) -> bool:
    if "." not in rk:
        return bool(res.get(rk))
    scope, k = rk.split(".", 1)
    return k in (res.get(scope) or {})


def metric_status(key: str, res: dict, registry=None):
    """None if the metric ran for this run result, else ONE reason string (shown as 'not run:
    <reason>').
    Includes the reasons of metrics that do not apply to the scenario; use `applies` to tell them
    apart."""
    return _status(key, res, registry)[1]


def applies(key: str, res: dict, registry=None) -> bool:
    """False when the metric is not defined for this clip's scenario (hand-gap keys of the other
    scenario, an alias without a target,
    a metric outside the scenario's metric_scope). Such metrics are skipped silently; a metric that
    applies and cannot run is not."""
    return _status(key, res, registry)[0] != "na"


def _status(key: str, res: dict, registry=None):
    reg = registry or load_registry()
    rec = reg[key]
    if rec["alias_of"]:
        tgt = effective_key(key, res["meta"]["scenario"], reg)
        if tgt is None:
            return "na", f"alias {key} has no definition for scenario {res['meta']['scenario']}"
        return _status(tgt, res, reg)
    return _status_record(key, rec, res)


def _status_record(key, rec, res):
    if rec["status"] != "implemented":
        return "not_run", f"not implemented ({rec['stage']} stage; needs {', '.join(rec['needs'])})"
    src, scn = res["meta"]["source"], res["meta"]["scenario"]
    if rec["source_required"] == "physics_output":
        if src != "physics_output":
            return "not_run", f"needs a physics_output clip; this run is source={src}"
        return (
            "not_run",
            "physics metrics are not part of `evalkit report` yet (step 7: PD adapter)",
        )
    keys = rec["result_keys"] or _PROBE.get(key, [])
    if (res.get("scenario") or {}).get("expect_contact") is False and (
        rec["scope"] == "in_window" or key == "baseline_f1"
    ):
        return "na", f"scenario {scn} expects no contact, so contact-window metrics do not apply"
    if key in _HAND:
        want, blk = _HAND[key]
        if scn != want:
            return "na", f"definition is for the {want} scenario; this clip is {scn}"
        b = _at(res, "hand_gap_definitions", blk)
        if b is None:
            return "not_run", "no hand-gap definitions in this result"
        if b.get("status") == "not run":
            return "not_run", b["reason"]
        if not _at(b, "in_window", "n_frames"):
            return "not_run", f"scenario {scn}: no human contact window for this clip"
        return None, None
    if keys and not any(_present(res, k) for k in keys):
        iw = res.get("in_window") or {}
        if rec["scope"] == "in_window" and iw.get("status") == "no_contact_pairs_in_scenario":
            return "na", f"scenario {scn} has no contact pairs"
        if rec["scope"] == "in_window" and iw.get("status"):
            return "not_run", f"scenario {scn}: {iw['status'].replace('_', ' ')} for this clip"
        return "na", f"scenario {scn} does not compute it (metric_scope)"
    if key == "jpe" and _at(res, "whole_clip", "jpe", "status") == "skipped":
        return "not_run", _at(res, "whole_clip", "jpe", "reason")
    if (
        key == "foot_sliding_holosoma_style"
        and _at(res, "whole_clip", "foot_sliding_holosoma_style", "robot1", "status") == "skipped"
    ):
        return "not_run", _at(res, "whole_clip", "foot_sliding_holosoma_style", "robot1", "reason")
    if (
        key == "penetration_duration_tol_1cm"
        and _at(res, "whole_clip", "foot_floor_penetration_tol", "robot1", "status") == "skipped"
    ):
        return "not_run", _at(res, "whole_clip", "foot_floor_penetration_tol", "robot1", "reason")
    if key == "true_sole_foot_height" and not str(
        res["meta"].get("foot_height_primary", "")
    ).startswith("true per-frame sole z"):
        return "not_run", "the clip carries no sole geometry (link-origin height used)"
    if key == "baseline_f1" and not _at(res, "whole_clip", "f1", "tau_0.35", "n_contact_frames"):
        return (
            "not_run",
            "no human contact frames, so the always-touching/always-apart baselines are undefined",
        )
    return None, None


def headline(key: str, res: dict) -> list:
    """[(metric name, value or None, unit, better, degenerate)] for a metric that ran; [] = ran but
    has no single headline value."""
    w, iw = res.get("whole_clip") or {}, res.get("in_window") or {}
    f35 = _at(w, "f1", "tau_0.35")
    if key in _HAND:
        v = _at(res, "hand_gap_definitions", _HAND[key][1], "in_window", "robot_mean_m")
        return [(key, None if v is None else v * 100.0, "cm", "lower", 0)]
    if key == "foot_penetration_max_depth":
        return [
            (
                "sole_penetration_max_depth",
                _worse(
                    _both(
                        res,
                        "whole_clip",
                        "foot_floor_penetration",
                        "headline_true_sole",
                        "max_depth_cm",
                    )
                ),
                "cm",
                "lower",
                0,
            )
        ]
    if key == "foot_penetration_duration":
        return [
            (
                "sole_penetration_duration",
                _worse(
                    _both(
                        res,
                        "whole_clip",
                        "foot_floor_penetration",
                        "secondary_duration_tol0_true_sole",
                        "duration_frac",
                    )
                ),
                "fraction",
                "lower",
                0,
            )
        ]
    if key == "penetration_duration_tol_1cm":
        return [
            (
                "penetration_duration_tol_1cm",
                _worse(_both(res, "whole_clip", "foot_floor_penetration_tol", "duration_frac")),
                "fraction",
                "lower",
                0,
            )
        ]
    if key == "foot_sliding_holosoma_style":
        return [
            (
                "foot_sliding_holosoma_style",
                _worse(
                    _both(res, "whole_clip", "foot_sliding_holosoma_style", "foot_sliding_frac")
                ),
                "fraction",
                "lower",
                0,
            ),
            (
                "foot_sliding_holosoma_style_max_speed",
                _worse(
                    _both(
                        res, "whole_clip", "foot_sliding_holosoma_style", "max_sliding_speed_cm_s"
                    )
                ),
                "cm/s",
                "lower",
                0,
            ),
        ]
    if key == "foot_skating_duration":
        return [
            (
                "skating_duration_pdf",
                _worse(
                    _both(
                        res,
                        "whole_clip",
                        "foot_skating",
                        "primary_pdf_definition",
                        "skating_duration_frac",
                    )
                ),
                "fraction",
                "lower",
                0,
            )
        ]
    if key == "foot_skating_max_velocity":
        return [
            (
                "skating_max_velocity",
                _worse(
                    _both(
                        res,
                        "whole_clip",
                        "foot_skating",
                        "primary_pdf_definition",
                        "skating_max_vel_cm_s",
                    )
                ),
                "cm/s",
                "lower",
                0,
            )
        ]
    if key == "sphere_inter_robot_penetration":
        return [
            (
                "inter_robot_penetration_max_depth",
                _at(w, "inter_robot_penetration", "inter_robot_penetration_max_depth_cm"),
                "cm",
                "lower",
                0,
            )
        ]
    if key == "awd":
        return [("awd_cross", _at(w, "awd", "awd_cross_m"), "m", "lower", 0)]
    if key == "contact_prf1":
        return [
            (
                "contact_f1_0.35",
                f35 and f35.get("f1"),
                "fraction",
                "higher",
                int(bool(f35 and f35.get("degenerate"))),
            )
        ]
    if key == "contact_prf1_in_window":
        f = _at(iw, "f1", "tau_0.35")
        return [
            (
                "contact_f1_0.35_in_window",
                f and f.get("f1"),
                "fraction",
                "higher",
                int(bool(f and f.get("degenerate"))),
            )
        ]
    if key == "baseline_f1":
        from .report import f1_baselines

        b = f1_baselines(f35)["best"] if f35 else None
        return [
            (
                "contact_f1_0.35_baseline",
                b,
                "fraction",
                "none",
                int(bool(f35 and f35.get("degenerate"))),
            )
        ]
    if key == "contact_preservation":
        return [
            (
                "contact_preservation_frac",
                _at(w, "contact_preservation", "contact_preservation_frac"),
                "fraction",
                "higher",
                0,
            )
        ]
    if key == "wrist_in_torso_share":
        return [
            (
                "wrist_in_torso_share",
                _at(iw, "wrist_in_torso", "robot", "share_any_wrist"),
                "fraction",
                "lower",
                0,
            )
        ]
    if key == "wrist_to_torso_box_distance":
        v = _at(iw, "hand_gap", "in_window", "robot_mean_m")
        return [("scenario_contact_gap", None if v is None else v * 100.0, "cm", "lower", 0)]
    if key == "jerk":
        return [
            (
                "jerk_mean",
                _worse(_both(res, "whole_clip", "jerk", "robot", "jerk_mean_m_s3")),
                "m/s^3",
                "lower",
                0,
            )
        ]
    if key == "jpe":
        v = [_at(w, "jpe", r, "jpe_m") for r in ("robot1", "robot2")]
        return [("jpe", _worse(v), "m", "lower", 0)]
    if key == "task_success":
        s = _at(iw, "success") or {}
        b = (
            _at(s, "distance_std", "success")
            if "distance_std" in s
            else _at(s, "distance_duration", "success")
            if "distance_duration" in s
            else _at(s, "distance_share", "success")
            if "distance_share" in s
            else _at(s, "box_surface", "success")
        )
        return [("task_success", None if b is None else int(bool(b)), "bool", "higher", 0)]
    return []


def selected_table(runs, keys, primary: str = "anatomical") -> str:
    """Selected metrics x (clip, variant): the headline value, or 'not run: <reason>'. Nothing is
    dropped silently."""
    from .report import _table, variant_display

    reg = load_registry()
    P = [r for r in runs if r.profile == primary]
    rows = []
    for k0 in keys:
        for r in P:
            if not applies(k0, r.result, reg):
                continue
            k = effective_key(k0, r.result["meta"]["scenario"], reg)
            why = metric_status(k, r.result, reg)
            if why:
                cell = f"not run: {why}"
            else:
                hs = headline(k, r.result)
                cell = (
                    "; ".join(
                        f"{n} {_value_text(v)} {u}" + (" (degenerate)" if d else "")
                        for n, v, u, _, d in hs
                    )
                    or f"ran; see report.json ({', '.join(reg[k]['result_keys']) or 'derived'})"
                )
            rows.append(
                [k0 if k == k0 else f"{k0} -> {k}", r.clip_id, variant_display(r.variant), cell]
            )
    return _table(
        "SELECTED METRICS (--metrics)   headline value per clip and variant; 'not run' says why",
        ["metric", "clip", "variant", "value"],
        rows,
    )


def references_footer(keys, scenarios=None) -> str:
    """One line per selected metric: origin and source; custom and unverified ones are marked.
    Aliases are replaced by the
    definitions of the given scenarios."""
    reg = load_registry()
    keys = expand_keys(keys, scenarios, reg) if scenarios else keys
    lines = [
        "METRIC REFERENCES (selected metrics; sources REPORTED from "
        "docs/metrics.pdf, not checked against the papers)"
    ]
    for k in keys:
        r = reg[k]
        fl = flags(r)
        lines.append(
            f"  {k}: {r['origin']}, {source_text(r)}"
            + (f"  [{fl}]" if fl else "")
            + (f"\n      definition: {r['definition']}" if r["definition"] else "")
        )
    return "\n".join(lines)


def footer_one_line(keys, scenarios=None) -> str:
    """Compact version for a chart footer."""
    reg = load_registry()
    keys = expand_keys(keys, scenarios, reg) if scenarios else keys
    return "metrics: " + "; ".join(
        f"{k} ({reg[k]['origin']}"
        + (", custom" if reg[k]["origin"] == "custom" else "")
        + (", unverified" if not reg[k]["verified_against_paper"] else "")
        + (f"; {reg[k]['definition']}" if reg[k]["definition"] else "")
        + ")"
        for k in keys
    )


def not_run_reasons(runs, keys, primary: str = "anatomical") -> dict:
    """{(metric, reason): [clip/variant, ...]} over the primary-profile runs."""
    reg = load_registry()
    out = {}
    for k0 in keys:
        for r in (x for x in runs if x.profile == primary):
            if not applies(k0, r.result, reg):
                continue
            k = effective_key(k0, r.result["meta"]["scenario"], reg)
            why = metric_status(k, r.result, reg)
            if why:
                out.setdefault((k, why), []).append(f"{r.clip_id}/{r.variant}")
    return out
