"""Scenario builder: a small set of CHOICES -> scenario YAML text and a plain-language sentence.

Everything that decides the output (YAML template, sentence templates, option tables, limits) lives
in
builder_spec.json, which the web page reads too, so the page preview and `evalkit new-scenario`
cannot drift apart.
Distances in the choices are cm; the YAML is in metres. The YAML is validated by loading it back
through
scenario_from_dict before anything is written.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import yaml

from .scenario import scenario_from_dict

SPEC_PATH = Path(__file__).with_name("builder_spec.json")
NAME_RE = re.compile(r"^[a-z][a-z0-9_]{0,40}$")


def load_spec() -> dict:
    return json.loads(SPEC_PATH.read_text())


def fmt_num(x) -> str:
    """Shortest text: integers without '.0', else repr (JS String() gives the same text for these
    ranges)."""
    x = float(x)
    return str(int(x)) if x == int(x) else repr(x)


def _need(c: dict, key: str):
    if key not in c:
        raise ValueError(f"choices missing {key!r}")
    return c[key]


def _num_in(c: dict, key: str, lim, what: str):
    v = c.get(key) if isinstance(c, dict) else None
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not lim[0] <= v <= lim[1]:
        raise ValueError(f"{what} must be a number between {lim[0]} and {lim[1]}, got {v!r}")
    return v


def validate_choices(choices: dict, spec: dict = None) -> dict:
    """Return the choices with defaults filled in, or raise ValueError naming the problem."""
    spec = spec or load_spec()
    if not isinstance(choices, dict):
        raise ValueError("choices must be a JSON object")
    lim = spec["limits"]
    inter = _need(choices, "interaction")
    if inter not in spec["interactions"]:
        raise ValueError(
            f"interaction must be one of {sorted(spec['interactions'])}, got {inter!r}"
        )
    name = _need(choices, "name")
    if not isinstance(name, str) or not NAME_RE.match(name):
        raise ValueError(
            "name must be lowercase letters, digits and underscores, starting with a letter"
        )
    pair = choices.get("contact_pair", spec["interactions"][inter]["default_pair"])
    if pair not in spec["pairs"]:
        raise ValueError(f"contact_pair must be one of {sorted(spec['pairs'])}, got {pair!r}")
    out = {
        "name": name,
        "interaction": inter,
        "contact_pair": pair,
        "trigger_cm": _num_in(choices, "trigger_cm", lim["trigger_cm"], "trigger_cm"),
        "trigger_min_frames": _num_in(
            choices, "trigger_min_frames", lim["trigger_min_frames"], "trigger_min_frames"
        ),
    }
    if int(out["trigger_min_frames"]) != out["trigger_min_frames"]:
        raise ValueError("trigger_min_frames must be a whole number of frames")
    forb = choices.get("forbidden_pairs") or []
    if not isinstance(forb, list) or any(f not in spec["pairs"] for f in forb):
        raise ValueError(f"forbidden_pairs must be a list of {sorted(spec['pairs'])}")
    out["forbidden_pairs"] = list(dict.fromkeys(forb))
    succ = choices.get("success")
    if inter != "reach":
        out["forbidden_cm"] = _num_in(
            {"forbidden_cm": choices.get("forbidden_cm", 20)},
            "forbidden_cm",
            lim["forbidden_cm"],
            "forbidden_cm",
        )
    if inter == "reach":
        if succ:
            raise ValueError("reach has no success rule (it expects no contact); remove 'success'")
        out["success"] = None
        out["forbidden_cm"] = _num_in(choices, "forbidden_cm", lim["forbidden_cm"], "forbidden_cm")
    elif succ is None:
        out["success"] = None
    else:
        out["success"] = {
            "cm": _num_in(succ, "cm", lim["success_cm"], "success.cm"),
            "min_frames": _num_in(
                succ, "min_frames", lim["success_min_frames"], "success.min_frames"
            ),
            "pairs": succ.get("pairs", "any"),
            "agents": succ.get("agents", "any"),
        }
        if int(out["success"]["min_frames"]) != out["success"]["min_frames"]:
            raise ValueError("success.min_frames must be a whole number of frames")
        for k in ("pairs", "agents"):
            if out["success"][k] not in spec["enums"]["any_all"]:
                raise ValueError(f"success.{k} must be 'any' or 'all'")
    return out


def tokens(c: dict, spec: dict = None) -> dict:
    """Template tokens (text, or lists of lines) for validated choices."""
    spec = spec or load_spec()
    inter, pair = spec["interactions"][c["interaction"]], spec["pairs"][c["contact_pair"]]
    reach = c["interaction"] == "reach"
    t = {
        "title": inter["title"],
        "tuned_note": inter["tuned_note"],
        "name": c["name"],
        "tau_m": fmt_num(c["trigger_cm"] / 100),
        "k_frames": fmt_num(c["trigger_min_frames"]),
        "expect_contact_lines": ["expect_contact: false"] if reach else [],
        "contact_pairs_lines": ["contact_pairs: []"]
        if reach
        else ["contact_pairs:"] + pair["yaml"],
        "torso_box_lines": [
            "torso_box:",
            "  depth_m: 0.20         # front-back thickness on the human; "
            "scaled by height ratio for robots",
        ]
        if pair["torso"] and not reach
        else [],
    }
    forb = list(dict.fromkeys(([c["contact_pair"]] if reach else []) + c["forbidden_pairs"]))
    t["sanity_lines"] = (
        (
            ["sanity:", f"  tau_m: {fmt_num(c['forbidden_cm'] / 100)}", "  forbidden_pairs:"]
            + [f"    - {f}" for k in forb for f in spec["pairs"][k]["flow"]]
        )
        if forb
        else []
    )
    s = c["success"]
    t["success_lines"] = (
        ["success: {type: none}"]
        if s is None
        else [
            "success:",
            "  type: distance_duration",
            f"  dist_m: {fmt_num(s['cm'] / 100)}",
            f"  min_frames: {fmt_num(s['min_frames'])}",
            f"  pairs: {s['pairs']}",
            f"  agents: {s['agents']}",
        ]
    )
    ms = spec["metric_scope"]
    t["whole_clip"] = ms["whole_clip_reach"] if reach else ms["whole_clip"]
    inw = (
        []
        if reach
        else [ms["in_window_base"][0]]
        + ([ms["in_window_success"]] if s else [])
        + ([ms["in_window_torso"]] if pair["torso"] else [])
        + ms["in_window_base"][1:]
    )
    t["in_window"] = "[" + ", ".join(inw) + "]"
    return t


def render(template, toks: dict) -> str:
    """Line template engine shared with the web page: '{{x}}' alone on a line expands to a list of
    lines."""
    out = []
    for line in template:
        m = re.fullmatch(r"\{\{(\w+)\}\}", line)
        if m and isinstance(toks[m.group(1)], list):
            out.extend(toks[m.group(1)])
        else:
            out.append(re.sub(r"\{\{(\w+)\}\}", lambda mm: str(toks[mm.group(1)]), line))
    return "\n".join(out) + "\n"


def scenario_yaml(choices: dict) -> str:
    spec = load_spec()
    c = validate_choices(choices, spec)
    text = render(spec["yaml_template"], tokens(c, spec))
    scenario_from_dict(
        yaml.safe_load(text)
    )  # raises ValueError if the scenario loader would refuse it
    return text


def sentence(choices: dict) -> str:
    """Window sentence + success sentence, from the same spec."""
    spec = load_spec()
    c = validate_choices(choices, spec)
    st, w = spec["sentence_template"], spec["words"]
    pair = spec["pairs"][c["contact_pair"]]
    base = {"phrase": pair["phrase"], "fps": fmt_num(spec["fps_for_seconds"])}
    if c["interaction"] == "reach":
        return render([st["reach"]], {**base, "cm": fmt_num(c["forbidden_cm"])}).strip()
    win = render(
        [st["window"]],
        {
            **base,
            "trigger_cm": fmt_num(c["trigger_cm"]),
            "trigger_n": fmt_num(c["trigger_min_frames"]),
            "release_cm": fmt_num(c["trigger_cm"] + 5),
        },
    ).strip()
    s = c["success"]
    if s is None:
        return win + " " + st["none"]
    n = s["min_frames"]
    secs = f"{n / spec['fps_for_seconds']:.2f}"
    return (
        win
        + " "
        + render(
            [st["success"]],
            {
                **base,
                "agents_word": w["agents"][s["agents"]],
                "pairs_word": w["pairs"][s["pairs"]],
                "cm": fmt_num(s["cm"]),
                "n": fmt_num(n),
                "secs": secs,
            },
        ).strip()
    )


def write_scenario(choices_path, out_path) -> str:
    choices = json.loads(Path(choices_path).read_text())
    text = scenario_yaml(choices)
    out = Path(out_path)
    if out.exists():
        raise FileExistsError(f"{out} already exists; refusing to overwrite")
    out.write_text(text)
    return text
