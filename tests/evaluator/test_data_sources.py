"""The Library's Data sources view: its data (configs/data_sources.yaml) and its page, read-only."""

import pytest
from test_apply import _page_run
from test_metrics_page import needs_node

from evalkit.data_sources import data_sources


def test_the_repo_lists_interhuman_with_its_frame_rate_and_refuses_a_bad_entry(tmp_path):
    s = data_sources()
    assert (
        [x["name"] for x in s] == ["InterHuman"]
        and s[0]["fps"] == 29.97
        and s[0]["skeleton"] == "22-joint body"
        and "REPORTED" in s[0]["basis"]
    )
    bad = tmp_path / "s.yaml"
    for text in (
        "sources: [{name: X, skeleton: S}]",
        "sources: [{name: X, skeleton: S, fps: 0}]",
        "sources: [{name: X, skeleton: S, fps: 30}, {name: X, skeleton: S, fps: 30}]",
    ):
        bad.write_text(text)
        with pytest.raises(ValueError):
            data_sources(bad)


@needs_node
def test_sources_view_lists_clips_filters_them_and_says_other_saves_nothing(tmp_path, page_report):
    acts = [
        {"button": "Data sources"},
        {"input": "Search clips", "value": "hug"},
        {"input": "Search clips", "value": "377"},
        {"input": "Search clips", "value": "zzz"},
        {"input": "Search clips", "value": ""},
        {"change": "Filter by type", "target": {"value": "dance"}},
        {"change": "Motion capture source", "target": {"value": "Other"}},
    ]
    s = [x["rootText"] for x in _page_run(tmp_path, page_report, {"actions": acts})["snaps"]]
    first = s[0]
    for w in (
        "Data sources",
        "Motion capture source",
        "Filled in for InterHuman",
        "22-joint body · 29.97 frames per second",
        "Read-only",
        'If you choose "Other"',
        "What is this source?",
        "Nothing is saved",
        "Clips from this source",
        "Add your own clip",
        "to do: design later",
        "377Handshake",
        "1137Hug",
        "2367Dance",
        "1000Reach",
    ):
        assert w in first, w
    assert "1137Hug" in s[1] and "377Handshake" not in s[1]  # search by type name
    assert "377Handshake" in s[2] and "1137Hug" not in s[2]  # search by clip number
    assert "No clips match." in s[3] and "1137Hug" in s[4]
    assert "2367Dance" in s[5] and "377Handshake" not in s[5]  # the type filter
    assert (
        "Not listed in the repo" in s[6]
        and "Filled in for" not in s[6]
        and "No clips match." in s[6]
    )


@needs_node
def test_add_your_own_clip_is_a_disabled_placeholder(tmp_path, page_report):
    res = _page_run(tmp_path, page_report, {"actions": [{"button": "Data sources"}]})
    assert ["Add your own clip", True] in res["snaps"][0]["buttons"]
