"""Every evaluator reader checks document versions (evalkit.schemas): a report record or physics
block of a newer version or another schema is refused, with the versions named, before anything
is written; a curves file likewise; legacy (unstamped) and current documents give identical
results."""

import contextlib
import io
import json
from pathlib import Path

import pytest
import test_summary

from evalkit.schemas import SchemaError, stamp

NEWER = "report data is schema version 2; this evaluator reads up to version 1"
NEWER_BLOCK = "physics_ib data is schema version 2; this evaluator reads up to version 1"
FOREIGN = 'report data has schema "interaction-eval.page-data.v1", not interaction-eval.report.vN'


def _records():
    """Two runs of clip 377, the second with a physics block (a legacy, hand-made report)."""
    gmr, omni = (
        test_summary._run("gmr", 0.294, 10.2, 14.3),
        test_summary._run("omni", 0.154, 0, 0.07),
    )
    omni["result"]["physics_ib"] = {"pd": {"fall": {}, "interaction": {}}}
    return [gmr, omni]


DAMAGE = {
    "newer record": (
        lambda rs: rs[0].update(schema="interaction-eval.report.v2", schema_version=2),
        NEWER,
    ),
    "newer block": (
        lambda rs: rs[1]["result"]["physics_ib"]["pd"].update(
            schema="interaction-eval.physics-ib.v2", schema_version=2
        ),
        NEWER_BLOCK,
    ),
    "foreign record": (lambda rs: rs[1].update(stamp("page_data")), FOREIGN),
}


def _write(folder: Path, records) -> Path:
    path = folder / "377" / "report.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(records))
    return path


def _readers(path: Path, tmp: Path):
    from evalkit import page_data, plots
    from evalkit import summary as S
    from evalkit.export_long import export_long
    from evalkit.export_summary import summary_rows
    from evalkit.site import export_site
    from evalkit.tools import build_ib_page, build_metrics_page, export_gap_curves, plot_metrics
    from interactionbench.evaluation import engine

    folder = path.parent
    return {
        "summary.read_records": lambda: S.read_records([path]),
        "page_data": lambda: page_data.page_data([path]),
        "export-long": lambda: export_long(path, tmp / "long.csv", echo=lambda _l: None),
        "export-summary": lambda: summary_rows(folder.parent, ["377"], ["gmr"], None),
        "export-site": lambda: export_site([folder], tmp / "site", echo=lambda _l: None),
        "plots.records_from_json": lambda: plots.records_from_json(path),
        "plot_metrics header": lambda: plot_metrics.scenario_header(folder.parent, "377", "gmr"),
        "build_ib_page.physics_blocks": lambda: build_ib_page.physics_blocks(path),
        "build_metrics_page": lambda: build_metrics_page.build_page([path], tmp / "page"),
        "export_gap_curves": lambda: export_gap_curves.export(
            str(path),
            str(tmp / "npz"),
            str(tmp / "gaps" / "g"),
            site=tmp / "gaps",
            echo=lambda _l: None,
        ),
        "engine.physics_blocks": lambda: engine.physics_blocks(path),
    }


@pytest.mark.parametrize("damage", sorted(DAMAGE))
@pytest.mark.parametrize("reader", sorted(_readers(Path("r"), Path("t"))))
def test_every_reader_refuses_a_newer_or_foreign_report_before_writing(tmp_path, damage, reader):
    records = _records()
    edit, message = DAMAGE[damage]
    edit(records)
    path = _write(tmp_path / "reports", records)
    before = path.read_bytes()
    out = tmp_path / "out"
    out.mkdir()
    with pytest.raises(SchemaError) as error:
        _readers(path, out)[reader]()
    # named by its path, or (the engine, reading its own output) by its file name
    assert message in str(error.value) and "report.json: " in str(error.value)
    assert list(out.iterdir()) == [] and path.read_bytes() == before


def _cli(*args):
    from evalkit.cli import main

    err = io.StringIO()
    with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()) as out:
        try:
            code = main(list(map(str, args)))
        except SystemExit as stop:
            code = stop.code
    return code, out.getvalue(), err.getvalue()


@pytest.mark.parametrize("damage", sorted(DAMAGE))
def test_the_summary_command_names_the_versions_and_never_writes(tmp_path, damage):
    records = _records()
    DAMAGE[damage][0](records)
    path = _write(tmp_path, records)
    code, out, _ = _cli("summary", path, "--json")
    assert isinstance(code, str) and DAMAGE[damage][1] in code and "Traceback" not in code
    assert out == ""
    # every other evalkit command: its name and the message, no traceback (evalkit.cli.main)
    code, _, _ = _cli("export-long", "--report", path, "--out", tmp_path / "long.csv")
    assert isinstance(code, str) and code.startswith("evalkit export-long: ")
    assert DAMAGE[damage][1] in code and not (tmp_path / "long.csv").exists()


def test_a_tool_refuses_a_newer_document_without_a_traceback(tmp_path, monkeypatch, capsys):
    """evalkit-tool (and python -m evalkit.tools): a tool's version refusal is its message on
    stderr and exit status 2; any other error is not hidden."""
    from evalkit.tools import build_ib_page
    from evalkit.tools.__main__ import main as tool

    path = tmp_path / "report.json"
    path.write_text(json.dumps([{**_records()[0], "schema": "interaction-eval.report.v2",
                                 "schema_version": 2}]))  # fmt: skip
    monkeypatch.setattr(build_ib_page, "main", lambda _args: build_ib_page.physics_blocks(path))
    assert tool(["build-ib-page"]) == 2
    err = capsys.readouterr().err
    assert err == f"evalkit-tool build-ib-page: {path}: {NEWER}\n"

    def broken(_args):
        raise ValueError("not a version problem")

    monkeypatch.setattr(build_ib_page, "main", broken)
    with pytest.raises(ValueError, match="not a version problem"):
        tool(["build-ib-page"])


def test_a_newer_or_foreign_curves_file_is_refused_even_without_rules(tmp_path):
    path = _write(tmp_path, _records())
    for tag, message in (
        (
            {"schema": "interaction-eval.gap-curves.v3", "schema_version": 3},
            "gap_curves data is schema version 3",
        ),
        (stamp("report"), 'gap_curves data has schema "interaction-eval.report.v1"'),
    ):
        curves = tmp_path / f"curves{tag['schema_version']}{tag['schema'][17:21]}.json"
        curves.write_text(json.dumps({**tag, "clip_id": "377", "metric": "m", "candidates": {}}))
        code, out, _ = _cli("summary", path, "--curves", curves)
        assert isinstance(code, str) and message in code and str(curves) in code and out == ""
        from evalkit.tools.build_metrics_page import build_page

        with pytest.raises(SchemaError, match=message):
            build_page([path], tmp_path / "page", curves=[curves])
        assert not (tmp_path / "page").exists()


def _strip(value):
    """The same documents written before versions existed: every stamp removed."""
    if isinstance(value, dict):
        return {k: _strip(v) for k, v in value.items() if k not in ("schema", "schema_version")}
    if isinstance(value, list):
        return [_strip(v) for v in value]
    return value


def test_current_and_legacy_reports_read_identically(tmp_path):
    from evalkit import page_data
    from evalkit import summary as S
    from evalkit.export_long import export_long

    records = _records()
    current = [{**stamp("report"), **r} for r in json.loads(json.dumps(records))]
    for record in current:
        blocks = record["result"].get("physics_ib", {})
        for controller, block in blocks.items():
            blocks[controller] = {**stamp("physics_ib"), **block}
    stamped = _write(tmp_path / "current", current)
    legacy = _write(tmp_path / "legacy", records)
    assert _strip(current) == records and current != records
    assert S.summary_json(S.read_records([stamped])) == S.summary_json(S.read_records([legacy]))
    data = page_data.page_data([stamped])
    assert list(data)[:2] == ["schema", "schema_version"]
    assert _strip(data) == _strip(page_data.page_data([legacy]))
    export_long(stamped, tmp_path / "a.csv", echo=lambda _l: None)
    export_long(legacy, tmp_path / "b.csv", echo=lambda _l: None)
    assert (tmp_path / "a.csv").read_bytes() == (tmp_path / "b.csv").read_bytes()
    code_a, out_a, _ = _cli("summary", stamped, "--no-color")
    code_b, out_b, _ = _cli("summary", legacy, "--no-color")
    assert code_a == code_b == 0 and out_a.replace(str(stamped), "") == out_b.replace(
        str(legacy), ""
    )


def test_the_built_page_embeds_page_data_and_records_with_their_versions(tmp_path):
    from test_metrics_page import _data

    from evalkit.tools.build_metrics_page import build_page

    records = _records()
    records[0] = {**stamp("report"), **records[0]}  # one current record beside a legacy one
    index = build_page([_write(tmp_path, records)], tmp_path / "page")
    data, _ = _data(index)
    assert (
        list(data)[:2] == ["schema", "schema_version"]
        and data["schema"] == "interaction-eval.page-data.v1"
    )
    assert [list(r)[:2] for r in data["reports"]] == [
        ["schema", "schema_version"],
        ["clip_id", "variant"],
    ]
    html = index.read_text()
    assert (
        html.index('src="js/00_schemas.js"')
        < html.index('src="config.js"')
        < html.index('src="js/00_core.js"')
    )


# ---- the built page: data it does not read is refused, said on every route ---------------------

UNREAD = "These results cannot be shown: "
FOLLOW = (
    "Open them with the version of InteractionBench that wrote them, or evaluate the runs again "
    "with this one."
)
TAIL = "; this evaluator reads up to version 1"
PAGE_NEWER = {
    "page data": (
        lambda d: d.update(schema="interaction-eval.page-data.v2", schema_version=2),
        "page data: page_data data is schema version 2" + TAIL,
    ),
    "report record": (
        lambda d: d["reports"][1].update(schema="interaction-eval.report.v3", schema_version=3),
        "page data: report records: report data is schema version 3" + TAIL,
    ),
    "table curves": (
        lambda d: d["tables"][0].update(
            curves={"schema": "interaction-eval.report.v1", "schema_version": 1}
        ),
        'page data: curves of clip 377: gap_curves data has schema "interaction-eval.report.v1", '
        "not interaction-eval.gap-curves.vN",
    ),
}


@pytest.mark.parametrize("place", sorted(PAGE_NEWER))
@pytest.mark.parametrize("route", ["#results", "#viewer", "#rules", "#library"])
def test_the_page_says_why_it_cannot_show_newer_data_on_every_route(tmp_path, report, place, route):
    from test_metrics_page import _run_page, needs_node

    if needs_node.args[0]:
        pytest.skip("node not installed")
    edit, why = PAGE_NEWER[place]
    out = _run_page(tmp_path, report, hash_=route, mutate=edit)
    assert out["rootText"] == UNREAD + why + "." + FOLLOW
    assert out["headings"] == [] and out["panels"] == [] and out["buttons"] == []


def test_a_page_of_legacy_data_shows_what_the_current_page_shows(tmp_path, report):
    from test_metrics_page import _run_page, needs_node

    if needs_node.args[0]:
        pytest.skip("node not installed")

    def legacy(data):
        stripped = _strip(data)
        data.clear()
        data.update(stripped)

    for route in ("#results", "#viewer", "#rules"):
        current = _run_page(tmp_path, report, hash_=route)
        old = _run_page(tmp_path, report, hash_=route, mutate=legacy)
        assert UNREAD not in current["rootText"] and current == old, route
