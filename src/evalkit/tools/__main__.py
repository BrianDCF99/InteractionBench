"""`evalkit-tool NAME ARGS...` (or `python -m evalkit.tools NAME ARGS...`): run an evaluator tool
from the installed package.

The tools were scripts in the evaluator's source checkout (`tools/*.py`, `plot_metrics.py`,
`make_composites2.py`). Each is
now a module of `evalkit.tools` with a `main(argv)`; `python -m evalkit.tools.<module>` runs one
directly as well. The two
legacy shell wrappers are package data; `evalkit-tool --print-path NAME.sh` prints where they are
installed.
"""

from __future__ import annotations

import importlib
import sys

from evalkit.resources import TOOLS_DIR

# command name -> (module, one-line purpose)
TOOLS = {
    "build-demo": ("build_demo", "the demo page (handshake and hug, baked replay frames)"),
    "build-ib-data": (
        "build_ib_data",
        "convert InteractionBench references and write one report per clip from a runs manifest",
    ),
    "build-ib-page": (
        "build_ib_page",
        "the InteractionBench results page from a manifest, its reports and a viewer build",
    ),
    "build-ib-viewer3d": (
        "build_ib_viewer3d",
        "the embedded Godot web viewer with every replay of a manifest baked in",
    ),
    "build-metrics-page": (
        "build_metrics_page",
        "the local four-tab metrics page from report.json files",
    ),
    "build-viewer3d": ("build_viewer3d", "the embedded Godot web viewer for one converted clip"),
    "export-gap-curves": (
        "export_gap_curves",
        "per-frame hand-gap curves of a handshake or hug report",
    ),
    "ib-demo": (
        "ib_demo",
        "check, build and serve the InteractionBench results page (portable launcher)",
    ),
    "ib-godot": ("ib_godot", "dry-run the viewer patch against a Godot project folder"),
    "make-composites": (
        "make_composites2",
        "labelled 2x2 / side-by-side video composites with ffmpeg",
    ),
    "plot-metrics": ("plot_metrics", "slide-style metric charts from a long-format CSV"),
    "render-demo-frames": (
        "render_demo_frames",
        "JPEG replay frames and wrist overlays for the demo page (MuJoCo)",
    ),
}
SCRIPTS = ("build_demo_viewer.sh", "build_ib_demo.sh")


def usage() -> str:
    width = max(map(len, TOOLS))
    rows = "\n".join(f"  {name:<{width}}  {purpose}" for name, (_, purpose) in TOOLS.items())
    return (
        "usage: evalkit-tool NAME [ARGS...]\n       evalkit-tool --print-path SCRIPT\n\ntools:\n"
        + rows
        + "\n\nlegacy shell wrappers (bash; --print-path shows where they are installed): "
        + ", ".join(SCRIPTS)
    )


def run(fn, name: str, args=None) -> int:
    """Run a tool's `main`: a document of another schema or a newer version (evalkit.schemas)
    is refused with its message on stderr and exit status 2, never a traceback."""
    from evalkit.schemas import SchemaError

    try:
        return int(fn(args) or 0)
    except SchemaError as error:
        print(f"{name}: {error}", file=sys.stderr)
        return 2


def main(argv=None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help"):
        print(usage())
        return 0 if args else 2
    if args[0] == "--print-path":
        if len(args) != 2 or args[1] not in SCRIPTS:
            print(f"--print-path needs one of {', '.join(SCRIPTS)}", file=sys.stderr)
            return 2
        print(TOOLS_DIR / args[1])
        return 0
    name, rest = args[0], args[1:]
    if name not in TOOLS:
        print(f"unknown tool {name!r}\n\n{usage()}", file=sys.stderr)
        return 2
    module = importlib.import_module(f"evalkit.tools.{TOOLS[name][0]}")
    saved = sys.argv
    sys.argv = [f"evalkit-tool {name}", *rest]
    try:
        return run(module.main, f"evalkit-tool {name}", rest)
    finally:
        sys.argv = saved


if __name__ == "__main__":
    raise SystemExit(main())
