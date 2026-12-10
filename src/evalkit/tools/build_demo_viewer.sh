#!/bin/bash
# Build the demo page with the InteractionBench viewer as the GMR pane of the demo's handshake clip, then serve it. Every input is explicit
# (environment variables below); nothing is read from a home-folder layout. Writes only into $SITE (default ./site, the same folder
# EVALKIT_SITE_ROOT names): $SITE/viewer3d_<clip>_gmr (built once, reused), $SITE/demo_viewer_<time> (new each run).
#   GODOT         Godot 4.4.1 executable                                          required
#   WEB_TEMPLATE  web_nothreads_release.zip of the Godot 4.4.1 export templates   required (TEMPLATES, a legacy XDG data folder, also works)
#   G1_MODEL      the G1 MJCF of the converted clips                              required
#   IB_REPO       InteractionBench checkout (read only)                           optional; default: the installed package's Godot project
#   PYTHON        a Python with "interactionbench[evaluation-web]" installed      default python3
#   CLIP          the clip id of the viewer pane                                  default 377 (the demo's handshake clip, configs/demo.yaml)
# Usage: GODOT=... WEB_TEMPLATE=... G1_MODEL=... bash build_demo_viewer.sh [port]      then open http://127.0.0.1:<port>/index.html
set -euo pipefail
PORT=${1:-8766}
PY=${PYTHON:-python3}
SITE=${SITE:-site}
CLIP=${CLIP:-377}
: "${GODOT:?set GODOT (the Godot 4.4.1 executable)}"
: "${G1_MODEL:?set G1_MODEL (the G1 MJCF)}"
export PYTHONDONTWRITEBYTECODE=1
template=()
if [ -n "${WEB_TEMPLATE:-}" ]; then template=(--web-template "$WEB_TEMPLATE"); else template=(--templates-home "${TEMPLATES:?set WEB_TEMPLATE}"); fi
repo=()
if [ -n "${IB_REPO:-}" ]; then repo=(--ib-repo "$IB_REPO"); fi
[ -d "$SITE/viewer3d_${CLIP}_gmr" ] || "$PY" -m evalkit.tools.build_viewer3d --clip "$CLIP" --godot "$GODOT" "${template[@]}" "${repo[@]}" \
  --model "$G1_MODEL" --out "$SITE/viewer3d_${CLIP}_gmr"
OUT="$SITE/demo_viewer_$(date +%m%d_%H%M%S)"
"$PY" -m evalkit.tools.build_demo --viewer3d "$SITE/viewer3d_${CLIP}_gmr" --frames "$SITE/demo_frames" \
  --curves "$SITE/demo_gap_377b/gap_curves.json" --curves "$SITE/demo_gap_1137/gap_curves.json" --out "$OUT"
echo "open http://127.0.0.1:$PORT/index.html  (Viewer tab)"
exec "$PY" -m evalkit serve --site "$OUT" --port "$PORT"
