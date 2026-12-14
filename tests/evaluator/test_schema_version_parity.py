"""Document versions: evalkit/schemas.py and the page's schema_core.js give the same verdict and
the same message on the same documents, and the page's walk reaches every document it reads.

Case list: generated stamps for every family (legacy, current, missing keys, another family's id,
unreadable ids, malformed, mismatched, newer and far newer versions), on objects and on
non-objects, and report records with physics blocks. JavaScript numbers do not keep `1.0` apart
from `1`, so a float version is a Python-only case (the page only reads data Python wrote).
"""

import json
import random
import shutil
import subprocess

import pytest

from evalkit.resources import WEB_DIR
from evalkit.schemas import (
    FAMILIES,
    SchemaError,
    check,
    check_records,
    check_report_record,
    schema_id,
    stamp,
)

CORE = WEB_DIR / "schema_core.js"
needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")


def _node(script, job):
    done = subprocess.run(
        ["node", "-e", script, str(CORE)],
        input=json.dumps(job),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def _python(call):
    try:
        call()
    except SchemaError as error:
        return ["schema", str(error)]
    except ValueError as error:
        return ["shape", str(error)]
    return None


def _stamps(family):
    name, current = FAMILIES[family]
    other = next(f for f in FAMILIES if f != family)
    yield {}
    yield stamp(family)
    yield {"schema_version": current}
    yield {"schema": schema_id(family)}
    yield {"schema": schema_id(other), "schema_version": FAMILIES[other][1]}
    yield {"schema": "x.v1", "schema_version": 1}
    yield {"schema": name, "schema_version": 1}
    for identifier in (
        None,
        1,
        True,
        [],
        {},
        "",
        "é" + name,
        name + ".v1\n",
        name + ".v" + "9" * 120,
    ):
        yield {"schema": identifier, "schema_version": 1}
    for version in (None, 0, -1, True, False, "1", 1.5, [], {}, 2, 9, 2**53 - 1):
        yield {"schema": f"{name}.v{version}", "schema_version": version}
        yield {"schema": schema_id(family), "schema_version": version}
    yield {"schema": f"{name}.v2", "schema_version": 1}
    yield {"schema": f"{name}.v1", "schema_version": 2}
    yield {"schema": f"{name}.v01", "schema_version": 1}


def _cases():
    cases = []
    for family in FAMILIES:
        for tag in _stamps(family):
            cases.append({"family": family, "doc": {**tag, "payload": 1}, "where": "a.json"})
        for doc in ([], None, "text", 3, [stamp(family)]):
            cases.append({"family": family, "doc": doc, "where": "b.json"})
    return cases


def _records():
    """Report records: each stamp on the record and on one of its physics blocks."""
    rng = random.Random(20261214)
    report, physics = list(_stamps("report")), list(_stamps("physics_ib"))
    records = []
    for _ in range(300):
        blocks = {
            c: {**rng.choice(physics), "fall": {}} for c in rng.sample(["pd", "xpd", "c2"], 2)
        }
        result = rng.choice([{"physics_ib": blocks}, {"meta": {}}, {"physics_ib": {}}])
        records.append({**rng.choice(report), "clip_id": "1", "result": result})
    records += [
        {"clip_id": "1"},
        {"result": None},
        {"result": []},
        {"result": {"physics_ib": None}},
        {"result": {"physics_ib": []}},
        {"result": {"physics_ib": {"pd": []}}},
        {"result": {"physics_ib": {"pd": None}}},
        [],
        None,
    ]
    return records


def test_the_page_lists_the_same_families_and_versions():
    if shutil.which("node") is None:
        pytest.skip("node not installed")
    got = _node(
        "const C=require(process.argv[1]);require('fs').readFileSync(0);"
        "console.log(JSON.stringify(C.FAMILIES));",
        {},
    )
    assert got == {f: list(v) for f, v in FAMILIES.items()}


@needs_node
def test_every_stamp_gets_the_same_verdict_and_message_in_python_and_the_page():
    cases = _cases()
    expected = [_python(lambda c=c: check(c["doc"], c["family"], c["where"])) for c in cases]
    got = _node(
        "const C=require(process.argv[1]);const cases=JSON.parse(require('fs').readFileSync(0));"
        "console.log(JSON.stringify(cases.map((c)=>C.check(c.doc,c.family,c.where))));",
        cases,
    )
    assert len(cases) > 150
    assert sum(e is None for e in expected) == 2 * len(FAMILIES)  # legacy and current only
    for case, want, have in zip(cases, expected, got, strict=True):
        assert have == (want[1] if want else None), case


@needs_node
def test_report_records_and_their_physics_blocks_get_the_same_verdict_and_message():
    records = _records()
    single = [_python(lambda r=r: check_report_record(r, "report.json")) for r in records]
    whole = [
        _python(lambda i=i: check_records(records[i : i + 3], "report.json"))
        for i in range(0, len(records), 3)
    ]
    whole.append(_python(lambda: check_records({"not": "a list"}, "report.json")))
    got = _node(
        "const C=require(process.argv[1]);const rs=JSON.parse(require('fs').readFileSync(0));"
        "const lists=[];for(let i=0;i<rs.length;i+=3)lists.push(rs.slice(i,i+3));"
        "lists.push({not:'a list'});"
        "console.log(JSON.stringify({single:rs.map((r)=>C.recordProblem(r,'report.json')),"
        "whole:lists.map((l)=>C.recordsProblem(l,'report.json'))}));",
        records,
    )
    assert any(s is None for s in single) and any(s and s[0] == "schema" for s in single)
    assert got["single"] == [s[1] if s else None for s in single]
    assert got["whole"] == [s[1] if s else None for s in whole]


def test_a_float_version_is_refused_in_python():
    for value in (1.0, 2.0):
        with pytest.raises(SchemaError, match="not a positive whole number"):
            check({"schema": "interaction-eval.report.v1", "schema_version": value}, "report", "r")


def test_far_newer_and_mismatched_versions_name_both_versions():
    with pytest.raises(SchemaError) as error:
        check(
            {"schema": "interaction-eval.gap-curves.v12", "schema_version": 12},
            "gap_curves",
            "gap_curves.json",
        )
    assert str(error.value) == (
        "gap_curves.json: gap_curves data is schema version 12; this evaluator reads up to "
        "version 1"
    )
    with pytest.raises(
        SchemaError, match='schema "interaction-eval.report.v2" but schema_version 1'
    ):
        check({"schema": "interaction-eval.report.v2", "schema_version": 1}, "report", "r")


# ---- the page's walk: every document the page reads -----------------------------------------

NEWER = {f: {"schema": f"{FAMILIES[f][0]}.v2", "schema_version": 2} for f in FAMILIES}
MSG = "{where}: {family} data is schema version 2; this evaluator reads up to version 1"


def _page(**newer):
    """Page data and physics as the results page holds them, with `newer` places at version 2."""

    def doc(place, family, body):
        return {**(NEWER[family] if place in newer else stamp(family)), **body}

    block = lambda place: doc(place, "physics_ib", {"fall": {}})  # noqa: E731
    record = lambda place, blk: doc(  # noqa: E731
        place, "report", {"clip_id": "1", "result": {"physics_ib": {"pd": block(blk)}}}
    )
    curves = lambda place: doc(place, "gap_curves", {"candidates": {}})  # noqa: E731
    data = doc(
        "page",
        "page_data",
        {
            "tables": [{"clip_id": "7", "curves": curves("table_curves")}, {"clip_id": "8"}],
            "reports": [record("report", "report_block")],
            "evaluations": [
                {"id": "e1", "records_in": "reports"},
                {
                    "id": "e2",
                    "records": [record("evaluation_report", "evaluation_block")],
                    "table": {"curves": curves("evaluation_curves")},
                },
            ],
        },
    )
    demo = {"physics": {"7": {"gmr": {"pd": block("demo_block"), "xpd": block("other")}}}}
    return data, demo


PLACES = {
    "page": MSG.format(where="page data", family="page_data"),
    "report": MSG.format(where="page data: report records", family="report"),
    "report_block": MSG.format(
        where="page data: report records: physics_ib pd", family="physics_ib"
    ),
    "table_curves": MSG.format(where="page data: curves of clip 7", family="gap_curves"),
    "evaluation_report": MSG.format(where="page data: records of evaluation e2", family="report"),
    "evaluation_block": MSG.format(
        where="page data: records of evaluation e2: physics_ib pd", family="physics_ib"
    ),
    "evaluation_curves": MSG.format(
        where="page data: curves of evaluation e2", family="gap_curves"
    ),
    "demo_block": MSG.format(where="page physics of clip 7: gmr pd", family="physics_ib"),
}


@needs_node
def test_the_page_checks_every_document_it_reads_and_names_where():
    jobs = [{"place": None, **dict(zip(("data", "demo"), _page(), strict=True))}]
    jobs += [
        {"place": p, **dict(zip(("data", "demo"), _page(**{p: 1}), strict=True))} for p in PLACES
    ]
    legacy = json.loads(json.dumps(_page()))
    for d in [legacy[0], *legacy[0]["reports"], legacy[0]["tables"][0]["curves"]]:
        d.pop("schema"), d.pop("schema_version")
    jobs.append({"place": "legacy", "data": legacy[0], "demo": legacy[1]})
    jobs.append({"place": "no data", "data": None, "demo": None})
    got = _node(
        "const C=require(process.argv[1]);const jobs=JSON.parse(require('fs').readFileSync(0));"
        "console.log(JSON.stringify(jobs.map((j)=>C.pageProblem(j.data,j.demo))));",
        jobs,
    )
    want = [None] + [PLACES[p] for p in PLACES] + [None, None]
    assert got == want


@needs_node
def test_an_apply_answer_is_checked_where_the_page_reads_it():
    def answer(**newer):
        data, demo = _page(**newer)
        return {
            "data": {k: v for k, v in data.items() if k != "evaluations"},
            "reports": data["reports"],
            "evaluations": data["evaluations"],
            "physics": demo["physics"]["7"],
        }

    places = {
        "page": MSG.format(where="Apply: page data", family="page_data"),
        "table_curves": MSG.format(where="Apply: page data: curves of clip 7", family="gap_curves"),
        "report": MSG.format(where="Apply: report records", family="report"),
        "evaluation_report": MSG.format(where="Apply: records of evaluation e2", family="report"),
        "evaluation_curves": MSG.format(
            where="Apply: curves of evaluation e2", family="gap_curves"
        ),
        "demo_block": MSG.format(where="Apply: physics: gmr pd", family="physics_ib"),
    }
    jobs = [answer()] + [answer(**{p: 1}) for p in places] + [{"data": {"tables": []}}, []]
    got = _node(
        "const C=require(process.argv[1]);const jobs=JSON.parse(require('fs').readFileSync(0));"
        "console.log(JSON.stringify(jobs.map((b)=>C.appliedProblem(b))));",
        jobs,
    )
    assert got == [None, *places.values(), None, "Apply: the answer is not an object"]
