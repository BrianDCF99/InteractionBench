"""Snapshot-style tests of `evalkit summary` on a small synthetic report.json (no dataset or clip
files)."""

import io
import json
import re

import pytest

from evalkit import summary as S
from evalkit.cli import main


def _run(variant, hand_gap_m, overlap_cm, sole_cm, awd=0.19, success=True, ratio=0.73):
    foot = {"headline_true_sole": {"max_depth_cm": sole_cm}}
    return {
        "clip_id": "377",
        "variant": variant,
        "keypoint_profile": "anatomical",
        "result": {
            "meta": {
                "clip_id": "377",
                "method": variant,
                "robot": "g1",
                "source": "reference",
                "fps": 30.0,
                "n_frames": 140,
                "scenario": "handshake",
                "height_ratio_robot_over_human": ratio,
                "height_ratio_source": "estimated from this clip",
                "foot_height_primary": "true per-frame sole z",
            },
            "scenario": {
                "tuned": False,
                "windows": [[68, 140]],
                "phases": [{"hold": [82, 126]}],
                "warnings": [
                    "scenario 'handshake' is an untuned stub: thresholds are placeholders"
                ],
            },
            "whole_clip": {
                "foot_floor_penetration": {"robot1": foot, "robot2": foot},
                "inter_robot_penetration": {"inter_robot_penetration_max_depth_cm": overlap_cm},
                "awd": {"awd_cross_m": awd},
            },
            "in_window": {
                "hand_gap": {"in_window": {"robot_mean_m": hand_gap_m}},
                "success": {"box_surface": {"success": success}},
            },
            "hand_gap_definitions": {
                "wrist_link": {"in_window": {"robot_mean_m": hand_gap_m, "n_frames": 72}}
            },
            "warnings": ["scenario 'handshake' is an untuned stub: thresholds are placeholders"],
        },
        "tags": {},
        "origin": {},
        "verified": {},
    }


@pytest.fixture
def report(tmp_path):
    p = tmp_path / "report.json"
    p.write_text(
        json.dumps(
            [
                _run("gmr", 0.294, 10.2, 14.3, success=False),
                _run("omni", 0.154, 0.0, 0.0665, awd=0.0991),
            ],
            indent=2,
        )
    )
    return p


UNI, ASC = S.Style(False, True), S.Style(False, False)


def text(report, st=UNI):
    return S.summary_text(S.read_records([report]), st)


def test_header_and_success_rows(report):
    t = text(report)
    assert "scenario    handshake   untuned" in t and "gmr  omni" in t
    assert "robot / human height 0.73 (estimated from this clip)" in t
    assert "2.27 to 4.67 s (72 frames)   hold 2.73 to 4.20 s   cut off by clip end" in t
    assert t.count("untuned stub") == 1  # reused warning text, shown once
    lines = t.splitlines()
    row = next(
        line for line in lines if line.strip().startswith("built-in rule (basis not recorded)")
    )  # this fixture's report records no basis
    assert row.split()[-2:] == ["no", "yes"] and "success task" not in t
    assert lines.index(
        next(line for line in lines if line.startswith("Built-in rule"))
    ) > lines.index(
        next(line for line in lines if line.startswith("Motion quality"))
    )  # own heading, last, not the headline
    assert max(len(ln) for ln in t.splitlines()) <= S.WIDTH


def test_bar_scaling_is_within_a_row_and_zero_is_a_dot(report):
    rows = {
        ln.split("(")[0].strip(): ln
        for ln in text(report).splitlines()
        if "(cm" in ln or "(m" in ln
    }
    gap = next(v for k, v in rows.items() if k.startswith("hand gap"))
    assert (
        gap.count("█") == 12 + 6 and "29.4" in gap and "15.4" in gap
    )  # largest = 12 cells, half = 6
    over = next(v for k, v in rows.items() if k.startswith("robot overlap"))
    assert re.search(r"·\s+0$", over) and over.count("█") == 12


def test_na_is_never_zero_and_physical_rows_still_appear(report):
    t = text(report)
    phys = t.split("Physical")[1]
    assert "mpjpe" in phys and "n/a" in phys and "not implemented" in phys
    for ln in (ln for ln in phys.splitlines() if "tracking error" in ln):
        assert "n/a" in ln and not re.search(
            r"\d", ln.split("tracking error")[1]
        )  # a tracking-error row never shows a value here
    line = next(ln for ln in phys.splitlines() if ln.strip().startswith("mpjpe"))
    assert "n/a" in line and "0" not in line.split("mpjpe")[1].replace("n/a", "")


def test_unknown_key_lands_in_other(report):
    groups = {
        "titles": {},
        "key_group": {},
    }  # nothing mapped: every key must still appear, in "other"
    tables = S.build(S.read_records([report]), groups=groups)
    assert [g["group"] for g in tables[0]["groups"]] == ["other"]
    assert len({r["key"] for r in tables[0]["groups"][0]["rows"]}) >= 30
    assert "mpjpe" in {
        r["key"]
        for g in S.build(S.read_records([report]))[0]["groups"]
        if g["group"] == "physical"
        for r in g["rows"]
    }


def test_ascii_fallback(report):
    t = text(report, ASC)
    assert "#" in t and all(ord(c) < 128 for c in t)


def test_make_style_no_color_and_encoding(monkeypatch):
    class Tty(io.StringIO):
        encoding = "utf-8"

        def isatty(self):
            return True

    monkeypatch.delenv("NO_COLOR", raising=False)
    assert S.make_style(Tty()).color is True
    assert S.make_style(Tty(), no_color=True).color is False
    monkeypatch.setenv("NO_COLOR", "1")
    assert S.make_style(Tty()).color is False

    class Ascii(Tty):
        encoding = "ascii"

    assert S.make_style(Ascii()).unicode is False
    assert S.make_style(io.StringIO()).color is False  # not a TTY


def test_colour_only_when_enabled(report):
    assert "\x1b[" not in text(report)
    assert "\x1b[" in text(report, S.Style(True, True))


def test_summary_command_leaves_the_file_byte_identical_and_json_parses(report, capsys):
    before = report.read_bytes()
    assert main(["summary", str(report)]) == 0
    assert "Matches the human" in capsys.readouterr().out
    assert main(["summary", "--json", str(report)]) == 0
    assert json.loads(capsys.readouterr().out)[0]["columns"] == ["gmr", "omni"]
    assert report.read_bytes() == before


def test_summary_rejects_a_non_report(tmp_path):
    bad = tmp_path / "x.json"
    bad.write_text("{}")
    with pytest.raises(SystemExit):
        main(["summary", str(bad)])


def test_check_pretty_timeline_and_checks():
    r = {
        "clip": "377",
        "scenario": "handshake",
        "origin": "clips.yaml",
        "fps": 30.0,
        "n_frames": 140,
        "tuned": False,
        "params": {"hold_trim_frac": 0.2},
        "windows": [{"start": 40, "end_excl": 100}],
        "trigger": "ok: 1 window(s), 60/140 frames",
        "success": {"type": "handshake", "success": True, "longest_run_frames": 30},
    }
    out = S.format_pretty(r, UNI)
    line = next(ln for ln in out.splitlines() if ln.startswith("  |"))
    assert len(line) == 3 + 60 + 1 and set(line[3:-1]) <= set("·▒█ ")
    assert "█" in line and "▒" in line and "·" in line
    assert "ok    trigger" in out and "warn  untuned" in out and "todo  robot side" in out
    assert all(ord(c) < 128 for c in S.format_pretty(r, ASC))
