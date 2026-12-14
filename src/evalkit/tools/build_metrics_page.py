"""Build the local metrics prototype page from report.json files.

Read-only on the inputs: it reuses `evalkit.summary` (the same data as `evalkit summary --json`),
embeds the result as a
JS object in data.js and writes a folder: <out>/{index.html, css/, js/, config.js, data.js}. No
server, no network: the page opens from file://.
Usage: python tools/build_metrics_page.py results/377/report.json [more report.json ...] [--out
site/metrics_prototype_377]
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from evalkit import summary as S
from evalkit.data_sources import data_sources
from evalkit.library import library_data
from evalkit.page_data import (  # noqa: F401  (report_fields, web_labels: shared with POST /api/apply)
    page_data,
    report_fields,
    web_labels,
)
from evalkit.resources import PRESETS_DIR, PROTOTYPE_DIR, SCENARIOS_DIR, WEB_DIR, site_root
from evalkit.schemas import check as check_schema
from evalkit.viewer_options import viewer_options

TEMPLATE = PROTOTYPE_DIR / "index.html"
SRC = TEMPLATE.parent  # index.html, css/page.css, js/*.js, config/*.json
CONFIG_FILES = (
    "theme",
    "tabs",
    "metrics",
    "viewer",
)  # SRC/config/<name>.json -> window.EM_CONFIG.<name> in config.js
RULES_CORE = (
    WEB_DIR / "rules_core.js"
)  # validate / evaluate / read / write the rules file in the page
# PRESETS_DIR (evalkit.resources): one rules file v1 (JSON) per interaction type; every source is
# guess
CORE = (
    WEB_DIR / "builder_core.js"
)  # the scenario builder's own JS: YAML and sentence for the file:// download
SCHEMA_CORE = WEB_DIR / "schema_core.js"  # the versions of the page data, checked before it is read
SPEC = SCENARIOS_DIR / "builder_spec.json"
# The default output parent is resources.site_root() (EVALKIT_SITE_ROOT or ./site), resolved when
# used.


def embed(data) -> str:
    """JSON that is safe inside a <script> block: no raw <, > or &, ASCII only."""
    return (
        json.dumps(data, allow_nan=False, ensure_ascii=True)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )


def default_out(report_paths) -> Path:
    ids = "_".join(t["clip_id"] for t in S.build(S.read_records(report_paths)))
    return site_root() / f"metrics_prototype_{ids}"


def build_page(report_paths, out, template=TEMPLATE, curves=()) -> Path:
    out = Path(out)
    if out.exists():
        raise FileExistsError(f"refusing to overwrite {out}")
    for p in report_paths:
        if (
            out.resolve() == Path(p).resolve().parent
            or Path(p).resolve().parent in out.resolve().parents
        ):
            raise ValueError(f"refusing to write next to or under the folder of {p}")
    src = Path(template).parent
    files = {
        "index.html": Path(template).read_text(encoding="utf-8"),
        "css/page.css": (src / "css" / "page.css").read_text(encoding="utf-8"),
    }
    if (src / "css" / "help.css").is_file():
        files["css/help.css"] = (src / "css" / "help.css").read_text(encoding="utf-8")
    files.update(
        {f"js/{p.name}": p.read_text(encoding="utf-8") for p in sorted((src / "js").glob("*.js"))}
    )
    for name, path in (
        ("js/00_schemas.js", SCHEMA_CORE),
        ("js/05_builder.js", CORE),
        ("js/10_rules.js", RULES_CORE),
    ):  # single source stays in evalkit/web/
        if name in files:
            raise ValueError(f"{name} is copied from {path}; remove it from {src / 'js'}")
        files[name] = path.read_text(encoding="utf-8")
    for ref in re.findall(r'(?:src|href)="([^"]+)"', files["index.html"]):
        if not ref.startswith("#") and ref not in files and ref not in ("config.js", "data.js"):
            raise ValueError(f"index.html refers to {ref}, which is not in the template folder")
    data = {
        **page_data(report_paths),
        "library": library_data(),
        "viewer": viewer_options(),
        "sources": data_sources(),
        "reports": S.read_records(report_paths),
    }
    for cp in curves:
        cv = json.loads(Path(cp).read_text(encoding="utf-8"))
        check_schema(cv, "gap_curves", str(cp))
        t = next((x for x in data["tables"] if x["clip_id"] == str(cv.get("clip_id"))), None)
        if t is None:
            raise ValueError(f"{cp}: no report for clip {cv.get('clip_id')}")
        t["curves"] = cv
    cfg = {
        n: json.loads((src / "config" / f"{n}.json").read_text(encoding="utf-8"))
        for n in CONFIG_FILES
    }
    files["config.js"] = '"use strict";\nwindow.EM_CONFIG = ' + embed(cfg) + ";\n"
    presets = {
        p.stem: json.loads(p.read_text(encoding="utf-8"))
        for p in sorted(PRESETS_DIR.glob("*.json"))
    }
    files["data.js"] = (
        '"use strict";\nwindow.EM_DATA = {};\nwindow.EM_DATA.data = '
        + embed(data)
        + ";\nwindow.EM_DATA.spec = "
        + embed(json.loads(SPEC.read_text(encoding="utf-8")))
        + ";\nwindow.EM_DATA.presets = "
        + embed(presets)
        + ";\n"
    )
    for ref in re.findall(r'<script defer src="([^"]+)"', files["index.html"]):
        if ref not in files:
            raise ValueError(f"index.html loads {ref}, which was not built")
    out.mkdir(parents=True)
    for name, text in files.items():
        (out / name).parent.mkdir(exist_ok=True)
        with open(out / name, "x", encoding="utf-8") as fh:
            fh.write(text)
    return out / "index.html"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("reports", nargs="+", help="report.json file(s); only read")
    ap.add_argument(
        "--curves",
        action="append",
        default=[],
        help="gap_curves.json from evalkit-tool export-gap-curves (only read; repeatable)",
    )
    ap.add_argument(
        "--out",
        help="new folder to create (default: site/metrics_prototype_<clips>); "
        "an existing folder is refused",
    )
    a = ap.parse_args(argv)
    try:
        path = build_page(a.reports, a.out or default_out(a.reports), curves=a.curves)
    except (OSError, ValueError) as e:
        raise SystemExit(f"build_metrics_page: {e}") from e
    print(f"wrote {path}\nopen it from file:// in a browser (no server needed)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
