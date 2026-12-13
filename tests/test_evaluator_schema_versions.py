"""Versioned evaluator input contracts, including legacy untagged files."""

import pytest


def test_supported_schema_tags_and_legacy_documents_are_readable():
    from evalkit.schemas import check, stamp

    for family in ("report", "physics_ib", "gap_curves", "page_data"):
        check({}, family, "test input")
        current = stamp(family)
        check(current, family, "test input")
        assert current["schema"].endswith(".v1")
        assert current["schema_version"] == 1


@pytest.mark.parametrize("version", [0, -1, True, "1", 1.5, 2])
def test_invalid_or_future_schema_versions_are_rejected(version):
    from evalkit.schemas import check

    with pytest.raises(ValueError):
        check(
            {"schema": f"interaction-eval.gap-curves.v{version}", "schema_version": version},
            "gap_curves",
            "test curves",
        )


@pytest.mark.parametrize(
    "tag",
    [
        {"schema": "interaction-eval.report.v1", "schema_version": 1},
        {"schema": "interaction-eval.gap-curves.v1"},
        {"schema_version": 1},
        {"schema": "interaction-eval.gap-curves.v2", "schema_version": 1},
    ],
)
def test_mismatched_and_incomplete_tags_are_rejected(tag):
    from evalkit.schemas import check

    with pytest.raises(ValueError):
        check(tag, "gap_curves", "test curves")


@pytest.mark.parametrize("result", [[], {"physics_ib": []}, {"physics_ib": {"pd": []}}])
def test_report_schema_reader_does_not_treat_malformed_empty_containers_as_legacy(result):
    from evalkit.schemas import check_report_record

    with pytest.raises(ValueError):
        check_report_record({"result": result})
