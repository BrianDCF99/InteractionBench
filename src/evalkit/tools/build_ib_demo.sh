#!/usr/bin/env bash
# LEGACY entrypoint, kept so old habits still work on macOS and Linux. It only forwards to the portable launcher
# `python -m evalkit.tools.ib_demo` (which also runs on Windows: see docs/evaluator/README.md "InteractionBench page"). Nothing here assumes a
# home-folder layout: every input is given explicitly through these variables, and every Python step runs with $PYTHON (the one with
# "interactionbench[evaluation-web]" installed).
#   IB_WORK       work folder (reports, converted clips, build logs)             required
#   MANIFEST      manifest.json of the runs                                       default $IB_WORK/manifest.json
#   IB_REPO       InteractionBench checkout (read only)                           optional; default: the installed package's Godot project
#   GODOT         Godot 4.4.1 executable (macOS: Godot.app)                       required
#   WEB_TEMPLATE  web_nothreads_release.zip of the Godot 4.4.1 export templates   required
#   PYTHON        the Python to use                                               default python3
# Usage: IB_WORK=... GODOT=... WEB_TEMPLATE=... bash build_ib_demo.sh [port]   then open http://127.0.0.1:<port>/index.html
set -euo pipefail
: "${IB_WORK:?set IB_WORK (the work folder); see python -m evalkit.tools.ib_demo --help}"
: "${GODOT:?set GODOT (the Godot 4.4.1 executable)}"
: "${WEB_TEMPLATE:?set WEB_TEMPLATE (web_nothreads_release.zip of Godot 4.4.1)}"
repo=()
if [ -n "${IB_REPO:-}" ]; then repo=(--ib-repo "$IB_REPO"); fi
exec "${PYTHON:-python3}" -m evalkit.tools.ib_demo build --manifest "${MANIFEST:-$IB_WORK/manifest.json}" --work "$IB_WORK" \
  "${repo[@]}" --godot "$GODOT" --web-template "$WEB_TEMPLATE" --serve --port "${1:-8766}"
