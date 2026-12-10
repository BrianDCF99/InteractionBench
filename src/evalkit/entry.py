"""Console entry points of the installed evaluator: `evalkit`, `evalkit-tool`, `python -m evalkit`.

The evaluator ships inside the `interactionbench` wheel, but its dependencies are optional extras:

  evaluation-core   PyYAML, matplotlib: every `evalkit` command (forward kinematics, which needs
                    MuJoCo, says so itself), the page builders, charts, serving a built page
  evaluation        the core plus MuJoCo and Pillow: forward kinematics, rendered frames,
                    `interactionbench evaluate`
  evaluation-web    the evaluation extra plus trimesh and SciPy: the Godot web viewer builds
  evaluation-video  Pillow and imageio-ffmpeg: labelled video composites, nothing else

These entry points check what the requested operation needs, and only that, before importing
anything that needs it, so an installation without an extra answers with what to install instead
of a ModuleNotFoundError traceback, and an installation with a small extra is never asked for a
larger one. Help, `--print-path` and the patch dry run (`ib-godot`) need no extra; the portable
launcher's `check` and `build` run their own complete dependency checks and list everything that
is missing at once.
"""

from __future__ import annotations

import importlib.util
import sys

CORE = {"numpy": "numpy", "yaml": "pyyaml", "matplotlib": "matplotlib"}
# module -> distribution to install, for every command of `evalkit`
COMMAND_MODULES = CORE
SIMULATION = {"mujoco": "mujoco"}
WEB_BUILD = {"mujoco": "mujoco", "trimesh": "trimesh", "scipy": "scipy"}
VIDEO = {"PIL": "pillow", "imageio_ffmpeg": "imageio-ffmpeg"}
PAGES = {"numpy": "numpy", "yaml": "pyyaml"}
# tool -> (extra, {module: distribution}) the tool needs to run
TOOL_MODULES: dict[str, tuple[str, dict[str, str]]] = {
    "build-demo": ("evaluation-core", CORE),
    "build-ib-data": ("evaluation", {**CORE, **SIMULATION}),
    "build-ib-page": ("evaluation-core", CORE),
    "build-metrics-page": ("evaluation-core", CORE),
    "build-viewer3d": ("evaluation-web", {**CORE, **WEB_BUILD}),
    "build-ib-viewer3d": ("evaluation-web", {**CORE, **WEB_BUILD}),
    "export-gap-curves": ("evaluation-core", CORE),
    "ib-godot": ("", {}),
    "make-composites": ("evaluation-video", VIDEO),
    "plot-metrics": ("evaluation-core", CORE),
    "render-demo-frames": ("evaluation", {**CORE, **SIMULATION, "PIL": "pillow"}),
}


def missing(modules: dict[str, str]) -> list[str]:
    """The distributions of `modules` that are not importable."""
    return [dist for module, dist in modules.items() if importlib.util.find_spec(module) is None]


def _report(what: str, absent: list[str], extra: str = "evaluation-core") -> int:
    print(
        f"{what} needs {', '.join(absent)} (not installed here): "
        f"python -m pip install 'interactionbench[{extra}]'",
        file=sys.stderr,
    )
    return 2


def tool_requirements(name: str, args: list[str]) -> tuple[str, dict[str, str]]:
    """(extra, {module: distribution}) that `evalkit-tool NAME ARGS` needs to run.

    Operation specific: `ib-demo serve` serves a built page (numpy and PyYAML, no simulator or
    web build tools); `ib-demo check`/`build` and their help need nothing here (the launcher
    checks every module itself and reports all that are missing); a viewer build's `--check`
    checks inputs only (the core, without MuJoCo or trimesh)."""
    if name in LIGHT and {"-h", "--help"} & set(args):
        return "", {}
    if name == "ib-demo":
        operation = next((a for a in args if not a.startswith("-")), None)
        return ("evaluation-core", PAGES) if operation == "serve" else ("", {})
    if name in ("build-viewer3d", "build-ib-viewer3d") and "--check" in args:
        return "evaluation-core", CORE
    return TOOL_MODULES.get(name, ("", {}))


# Tools whose modules import nothing optional: their help needs no extra.
LIGHT = frozenset({"ib-demo", "ib-godot", "build-viewer3d", "build-ib-viewer3d"})


def main(argv: list[str] | None = None) -> int:
    """`evalkit COMMAND ...`: the evaluator's command line, after the dependency check."""
    absent = missing(COMMAND_MODULES)
    if absent:
        return _report("evalkit", absent)
    from .cli import main as cli_main

    return int(cli_main(argv) or 0)


def tool(argv: list[str] | None = None) -> int:
    """`evalkit-tool NAME ...`: an evaluator tool, after the checks of what it needs."""
    args = list(sys.argv[1:] if argv is None else argv)
    from .tools.__main__ import TOOLS
    from .tools.__main__ import main as tools_main

    if args and args[0] in TOOLS:
        extra, modules = tool_requirements(args[0], args[1:])
        absent = missing(modules)
        if absent:
            return _report(f"evalkit-tool {args[0]}", absent, extra)
    # The usage, --print-path and an unknown name are answered without any extra.
    return int(tools_main(args) or 0)
