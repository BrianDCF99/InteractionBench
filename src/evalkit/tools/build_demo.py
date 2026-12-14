"""Build the demo folder (handshake clip 377, hug clip 1137): the v1 page + replay frames + the
menu of configs/demo.yaml.

Read-only on the inputs. Writes a NEW folder: <out>/{index.html, js/, css/, config.js, data.js,
demo.js, frames/<clip>/<run>/NNNN.jpg}.
Opens from file:// and from `evalkit serve`. Needs the frames of tools/render_demo_frames.py and
the gap curves of tools/export_gap_curves.py.
Usage: python tools/build_demo.py [--viewer3d site/viewer3d_377_gmr] --frames site/demo_frames
--curves site/demo_gap_377b/gap_curves.json --curves site/demo_gap_1137/gap_curves.json --out
site/demo
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import yaml

from evalkit.resources import CONFIG_DIR, WEB_DIR

from . import build_metrics_page as B

MANIFEST = CONFIG_DIR / "demo.yaml"
FOOTER = "Demo build: handshake and hug, baked data"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--frames", required=True)
    ap.add_argument("--curves", action="append", default=[])
    ap.add_argument(
        "--viewer3d",
        help="folder made by tools/build_viewer3d.py (one clip, one method); "
        "copied to <out>/viewer3d and used as that run's pane",
    )
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--reports-root",
        default=".",
        help="folder the report paths of configs/demo.yaml are relative to "
        "(default: the current folder)",
    )
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(MANIFEST.read_text(encoding="utf-8"))
    out = Path(a.out)
    B.build_page(
        [Path(a.reports_root) / c["report"] for c in cfg["clips"].values()], out, curves=a.curves
    )
    index = json.loads((Path(a.frames) / "frames.json").read_text())
    for c in cfg["clips"].values():
        for run in index[c["clip"]]:
            shutil.copytree(Path(a.frames) / c["clip"] / run, out / "frames" / c["clip"] / run)
    overlay = json.loads(
        (Path(a.frames) / "overlay.json").read_text()
    )  # 2D wrist positions per frame (tools/render_demo_frames.py)
    demo = {
        **{
            k: cfg[k]
            for k in (
                "clips",
                "source",
                "viewer",
                "hold_frames",
                "success_cm",
                "lines",
                "not_in_demo",
            )
        },
        "frames": index,
        "overlay": overlay,
        "footer": FOOTER,
    }
    if a.viewer3d:
        v3 = json.loads((Path(a.viewer3d) / "viewer3d.json").read_text())
        shutil.copytree(a.viewer3d, out / "viewer3d")
        demo["viewer3d"] = {
            "method": v3["method"],
            "replays": {v3["clip"]: {"kinematic": "replay"}},
        }
    finish(out, demo)
    print(f"wrote {out / 'index.html'}")
    return 0


def finish(out: Path, demo: dict) -> None:
    """Write demo.js (the DEMO data and the page code of web/demo_page.js) and load it from
    index.html. Also used by tools/build_ib_page.py."""
    (out / "demo.js").write_text(
        '"use strict";\nwindow.EM_DEMO = '
        + B.embed(demo)
        + ";\n"
        + (WEB_DIR / "demo_page.js").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    html = (
        (out / "index.html")
        .read_text(encoding="utf-8")
        .replace(
            '<script defer src="data.js"></script>',
            '<script defer src="data.js"></script>\n<script defer src="demo.js"></script>',
        )
    )
    (out / "index.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    from evalkit.tools.__main__ import run

    raise SystemExit(run(main, "build_demo"))
