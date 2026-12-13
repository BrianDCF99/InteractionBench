"""Files for the scenario-builder page: the page itself, the shared spec as a script (works from
file:// too), and the
precomputed HUMAN-clip result of each built-in preset. Used by `evalkit export-site`; nothing is
computed in the browser."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from .cli_util import to_jsonable
from .scenario_check import check_clip
from .scenarios.builder import SPEC_PATH
from .scenarios.scenario import load_clip_defaults

WEB_DIR = Path(__file__).with_name("web")
WEB_FILES = (
    "builder.html",
    "builder_core.js",
    "overview.html",
    "research-help.js",
    "research-help.css",
)


def preset_results(npz_dir="data/common", clips_config=None, method="omni", echo=print) -> dict:
    """{interaction: result} for the first clip of each built-in scenario found in clips.yaml.
    Human reference only."""
    out = {}
    for clip, entry in load_clip_defaults(clips_config).items():
        kind = entry["scenario"]
        npz = Path(npz_dir) / f"{clip}_{method}.npz"
        if kind in out:
            continue
        if not npz.is_file():
            # The human reference is the same in every converted copy of a clip: any method's
            # file serves (InteractionBench evaluation sets name their methods after the
            # retargeter, as the overview's check does).
            npz = next(iter(sorted(Path(npz_dir).glob(f"{clip}_*.npz"))), npz)
        if not npz.is_file():
            echo(f"builder presets: {npz} not found, no human-clip result for {kind}")
            continue
        r = check_clip(clip, npz, clips_config)
        s = r["success"]
        out[kind] = to_jsonable(
            {
                "clip": clip,
                "scenario": r["scenario"],
                "tuned": r["tuned"],
                "n_frames": r["n_frames"],
                "fps": r["fps"],
                "windows": r.get("windows", []),
                "trigger": r["trigger"],
                "flags": r["flags"],
                "success": {
                    k: s.get(k)
                    for k in (
                        "type",
                        "success",
                        "longest_run_frames",
                        "dist_m",
                        "min_frames",
                        "share_of_window",
                        "n_window_frames",
                        "n_frames_under_threshold",
                        "required_window_frames",
                        "observed_window_share",
                    )
                    if k in s
                },
                "sanity_human": r.get("sanity_human"),
                "source": "built-in scenario on the HUMAN reference of the clip (evalkit "
                "check-scenarios); not your edited values",
            }
        )
    return out


def write_builder_files(out, npz_dir="data/common", clips_config=None, echo=print) -> list:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for f in WEB_FILES:
        shared = {
            "research-help.js": WEB_DIR / "metrics_prototype/js/15_help.js",
            "research-help.css": WEB_DIR / "metrics_prototype/css/help.css",
        }
        shutil.copyfile(shared.get(f, WEB_DIR / f), out / f)
    spec = json.loads(SPEC_PATH.read_text())
    (out / "builder_spec.js").write_text("window.BUILDER_SPEC = " + json.dumps(spec) + ";\n")
    pre = preset_results(npz_dir, clips_config, echo=echo)
    (out / "builder_presets.js").write_text(
        "window.BUILDER_PRESETS = " + json.dumps(pre, allow_nan=False) + ";\n"
    )
    return [*WEB_FILES, "builder_spec.js", "builder_presets.js"]
