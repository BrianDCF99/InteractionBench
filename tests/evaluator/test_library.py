"""The Library tab: its data (configs/interaction_types.yaml + configs/clips.yaml) and its page,
run under node with the same DOM stand-ins as the other page tests."""

import hashlib
import json
import threading
import urllib.error
import urllib.request

import pytest
import yaml
from test_apply import _page_run
from test_metrics_page import _run_page, needs_node

import evalkit.library as L
from evalkit.library import add_user_type, copy_scenario, library_data, type_id, user_file_text
from evalkit.scenarios.scenario import BUILTIN_DIR
from evalkit.serve import HOST, make_server


@pytest.fixture(autouse=True)
def user_dir(tmp_path, monkeypatch):
    """Every test runs against an empty configs/user/ of its own, never the real one."""
    monkeypatch.setattr(L, "USER_DIR", tmp_path / "user")
    return tmp_path / "user"


def _by_id():
    return {t["id"]: t for t in library_data()["types"]}


def test_default_types_have_their_clips_and_high_five_is_the_only_stub():
    t = _by_id()
    assert list(t) == ["handshake", "hug", "high_five", "dance", "reach"]
    assert [c["clip"] for c in t["handshake"]["clips"]] == ["377"] and t["handshake"]["clips"][0][
        "source"
    ] == "InterHuman"
    assert [k for k, v in t.items() if v["stub"]] == ["high_five"] and t["high_five"]["clips"] == []


def test_a_type_without_a_scenario_file_or_a_clip_of_an_unknown_type_is_refused(tmp_path):
    cfg, clips = tmp_path / "types.yaml", tmp_path / "clips.yaml"
    cfg.write_text(
        "default_types: [{id: handshake, name: H}, {id: nope, name: N}]\nclip_source: X\n"
    )
    clips.write_text("clips: {'1': {scenario: handshake}}\n")
    with pytest.raises(ValueError, match="nope has no scenario file"):
        library_data(cfg, clips)
    cfg.write_text("default_types: [{id: handshake, name: H}]\nclip_source: X\n")
    clips.write_text("clips: {'1': {scenario: hug}}\n")
    with pytest.raises(ValueError, match="clip 1 uses scenario hug"):
        library_data(cfg, clips)


@needs_node
def test_library_is_the_landing_tab_and_lists_types_metrics_and_clips(tmp_path, report):
    res = _run_page(tmp_path, report, hash_="")
    txt = res["rootText"]
    assert [x[1] for x in res["tabs"]][:2] == ["true", "false"]
    for s in (
        "Default interaction types",
        "Your interaction types",
        "None yet.",
        "Handshake",
        "High-five",
        "Dance",
        "Reach",
        "No clips yet",
        "Metrics it measures (6)",
        "Average workspace distance",
        "Sole below floor",
        "Contact preserved",
        "Clip 377 · InterHuman",
        "Edit interactions",
    ):
        assert s in txt, s
    assert "Floor penetration" not in txt


@needs_node
def test_library_selection_changes_the_summary_and_edit_opens_rules(tmp_path, page_report):
    acts = [
        {"button": "Hug"},
        {"button": "High-five"},
        {"button": "Dance"},
        {"button": "Handshake"},
        {"button": "Edit interactions"},
    ]
    snaps = _page_run(tmp_path, page_report, {"actions": acts})["snaps"]
    assert (
        "Metrics it measures (9)" in snaps[0]["rootText"]
        and "Clip 1137 · InterHuman" in snaps[0]["rootText"]
    )
    assert (
        "Metrics it measures (0)" in snaps[1]["rootText"]
        and ["Edit interactions", True] in snaps[1]["buttons"]
    )  # stub: nothing to edit
    assert (
        "Metrics it measures (8)" in snaps[2]["rootText"]
        and ["Edit interactions", False] in snaps[2]["buttons"]
    )  # dance has a scenario, so Rules can open on it
    assert ["Edit interactions", False] in snaps[3]["buttons"] and snaps[4]["hash"] == "#rules"


# ---- Add interaction type
# --------------------------------------------------------------------------------------------------


def _shipped_hash():
    return {
        f.name: hashlib.sha256(f.read_bytes()).hexdigest()
        for f in [L.TYPES_CONFIG, *sorted(BUILTIN_DIR.glob("*.yaml"))]
    }


def test_type_id_is_lowercase_with_underscores():
    assert (
        type_id("Handshake, formal") == "handshake_formal"
        and type_id("  A--b  c ") == "a_b_c"
        and type_id("!!!") == ""
    )


def test_add_copies_the_scenario_lists_the_type_with_no_clips_and_leaves_the_shipped_files_alone(
    user_dir,
):
    before = _shipped_hash()
    entry = add_user_type("Handshake, formal", "handshake")
    assert entry == {"id": "handshake_formal", "name": "Handshake, formal", "based_on": "handshake"}
    text = (user_dir / "scenarios" / "handshake_formal.yaml").read_text()
    assert (
        text
        == copy_scenario(
            (BUILTIN_DIR / "handshake.yaml").read_text(), "handshake_formal", "handshake"
        )
        and "\nname: handshake_formal\n" in text
    )
    assert (
        yaml.safe_load(text)["contact_pairs"]
        == yaml.safe_load((BUILTIN_DIR / "handshake.yaml").read_text())["contact_pairs"]
    )
    new = next(t for t in library_data()["types"] if t["id"] == "handshake_formal")
    assert (
        new["based_on"] == "handshake"
        and new["clips"] == []
        and [t["id"] for t in library_data()["types"]][-1] == "handshake_formal"
    )
    assert (user_dir / "interaction_types.yaml").read_text() == user_file_text([entry])
    add_user_type("Hug, long", "hug")
    assert [
        u["id"]
        for u in yaml.safe_load((user_dir / "interaction_types.yaml").read_text())["user_types"]
    ] == ["handshake_formal", "hug_long"]
    assert _shipped_hash() == before


@pytest.mark.parametrize(
    "name, base, why",
    [
        ("", "hug", "enter a name"),
        ("!!!", "hug", "letter or a digit"),
        ("x" * 61, "hug", "too long"),
        ("Hug", "hug", "already an interaction type"),
        ("New", "high_five", "cannot copy"),
        ("New", "nope", "cannot copy"),
        ("New", None, "cannot copy"),
        (5, "hug", "enter a name"),
    ],
)
def test_add_refuses_bad_input_and_writes_nothing(user_dir, name, base, why):
    with pytest.raises(ValueError, match=why):
        add_user_type(name, base)
    assert not user_dir.exists()


def test_add_cannot_copy_from_your_own_type_or_overwrite_a_file(user_dir):
    add_user_type("Mine", "hug")
    with pytest.raises(ValueError, match="cannot copy"):
        add_user_type("Third", "mine")
    (user_dir / "scenarios" / "stray.yaml").write_text("x")
    with pytest.raises(FileExistsError):
        add_user_type("Stray", "hug")
    assert (user_dir / "scenarios" / "stray.yaml").read_text() == "x" and [
        u["id"] for u in library_data()["types"] if u["based_on"]
    ] == ["mine"]


def test_a_user_entry_without_its_scenario_file_is_refused(user_dir):
    user_dir.mkdir()
    (user_dir / "interaction_types.yaml").write_text(
        user_file_text([{"id": "ghost", "name": "Ghost", "based_on": "hug"}])
    )
    with pytest.raises(ValueError, match="scenarios/ghost.yaml"):
        library_data()


def _serve(user_dir):
    srv = make_server(BUILTIN_DIR, 0, user_dir=user_dir)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def _call(srv, path, body=None):
    req = urllib.request.Request(
        f"http://{HOST}:{srv.server_address[1]}{path}",
        method="POST" if body is not None else "GET",
        data=None if body is None else json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_server_lists_and_adds_types_and_refuses_bad_requests(user_dir):
    srv, before = _serve(user_dir), _shipped_hash()
    try:
        code, j = _call(srv, "/api/types")
        assert code == 200 and [t["id"] for t in j["types"]] == [
            "handshake",
            "hug",
            "high_five",
            "dance",
            "reach",
        ]
        code, j = _call(srv, "/api/types", {"name": "Handshake, formal", "based_on": "handshake"})
        assert (
            code == 200
            and j["added"] == "handshake_formal"
            and j["types"][-1]["based_on"] == "handshake"
            and j["types"][-1]["clips"] == []
        )
        assert (user_dir / "scenarios" / "handshake_formal.yaml").exists() and _call(
            srv, "/api/types"
        )[1]["types"][-1]["id"] == "handshake_formal"
        code, j = _call(srv, "/api/types", {"name": "Handshake, formal", "based_on": "handshake"})
        assert code == 400 and "already an interaction type" in j["error"]
        assert (
            _call(srv, "/api/types", {"name": "x", "based_on": "../hug"})[0] == 400
            and _call(srv, "/api/types", [1])[0] == 400
        )
        assert (
            sorted(p.name for p in (user_dir / "scenarios").iterdir()) == ["handshake_formal.yaml"]
            and _shipped_hash() == before
        )
    finally:
        srv.shutdown()


SERVED_PAGE = {"protocol": "http:", "hostname": "127.0.0.1"}
ADD = [
    {"button": "Add interaction type"},
    {"input": "Name", "value": "Handshake, formal"},
    {"change": "Copy from", "target": {"value": "handshake"}},
]


@needs_node
def test_page_form_saves_through_the_server_and_lists_the_new_type(tmp_path, page_report, user_dir):
    add_user_type(
        "Handshake, formal", "handshake", tmp_path / "srv"
    )  # what the server would answer with
    answer = {
        "added": "handshake_formal",
        "types": library_data(user_dir=tmp_path / "srv")["types"],
    }
    res = _page_run(
        tmp_path,
        page_report,
        {**SERVED_PAGE, "types": answer, "actions": [*ADD, {"button": "Save"}]},
    )
    assert [c["method"] for c in res["typeCalls"]] == ["POST"] and res["typeCalls"][0]["body"] == {
        "name": "Handshake, formal",
        "based_on": "handshake",
    }
    form, done = res["snaps"][2]["rootText"], res["snaps"][-1]["rootText"]
    assert "Copy from" in form and "handshake_formal" in form and "Save" in form
    assert (
        "Handshake, formalBased on Handshake · No clips yet" in done
        and "Identifier" in done
        and "handshake_formal" in done
        and "Copy from" not in done
    )


@needs_node
def test_page_refreshes_the_types_from_the_server_on_load_and_shows_its_errors(
    tmp_path, page_report, user_dir
):
    add_user_type("Kept", "hug", tmp_path / "srv")
    types = library_data(user_dir=tmp_path / "srv")["types"]
    res = _page_run(
        tmp_path,
        page_report,
        {**SERVED_PAGE, "types": {"types": types}, "actions": [{"hash": "#library"}] * 12},
    )  # idle actions: let the startup fetch finish
    assert [
        c["method"] for c in res["typeCalls"]
    ] == [] and "KeptBased on Hug · No clips yet" in res["snaps"][-1][
        "rootText"
    ]  # a built page lists what the server saved after the build
    bad = _page_run(
        tmp_path,
        page_report,
        {
            **SERVED_PAGE,
            "types": {"error": "stub says no"},
            "typesOk": False,
            "actions": [*ADD, {"button": "Save"}],
        },
    )
    assert (
        "Not saved: stub says no" in bad["snaps"][-1]["rootText"]
        and "Copy from" in bad["snaps"][-1]["rootText"]
    )  # the form stays open


@needs_node
def test_page_checks_the_name_before_saving_and_from_file_it_downloads_the_same_two_files(
    tmp_path, page_report, user_dir
):
    res = _page_run(
        tmp_path,
        page_report,
        {
            "actions": [
                {"button": "Add interaction type"},
                {"button": "Save"},
                {"input": "Name", "value": "Hug"},
                {"button": "Save"},
                {"input": "Name", "value": "Handshake, formal"},
                {"change": "Copy from", "target": {"value": "handshake"}},
                {"button": "Save"},
            ]
        },
    )
    s = [x["rootText"] for x in res["snaps"]]
    assert (
        "Enter a name." in s[1]
        and "hug is already an interaction type." in s[3]
        and res["typeCalls"] == []
    )
    assert (
        res["downloads"] == ["handshake_formal.yaml", "interaction_types.yaml"]
        and "Nothing was saved" in s[-1]
    )
    entry = add_user_type("Handshake, formal", "handshake")  # the server's own files, byte for byte
    assert res["blobs"] == [
        (user_dir / "scenarios" / "handshake_formal.yaml").read_text(),
        user_file_text([entry]),
    ]
