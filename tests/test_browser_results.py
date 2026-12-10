"""The results page in headless Chrome (`CHROME`), driven through its own controls, with the files
it really downloads.

Full results (report.json): the synthetic runs of tests/test_report_export.py (pd-a, pd-b, pd-c of
one reference and method). Set `handshake-mini`: the physics viewer of the older run pd-a exports
pd-a's own report, never the column's newest (pd-b). Set `repeats`: the physics viewers of two
repeats of the controller (pd-a, pd-b; neither the column's newest), a physics viewer alone, and a
kinematic viewer with a physics viewer each export exactly their own evaluations' records, each
once, before Apply, after an Apply of the scenario as the Rules tab shows it, after an edited
Apply and after Reset.

Charts (PNG): one chart of one viewer (one bar) and, after Apply, of a run whose identity names the
applied scenario. The downloaded PNG holds the whole title with its unit and every run's whole
identity inside its bounds, at its stated size, with its bars.

Coverage: the set `boundary` of tests/test_timeline_coverage.py (a: 91 frames at 60 fps, b: 16
frames at 15 fps). Rendered-frame panes on the 60 fps timeline: b's pane ends at its last sample
(timeline frame 60, 1.0 s); from frame 61 it holds its last picture, says it ended, draws no hand
gap, and the readout says "no data".

The browser tests run where Godot, its web template and Chrome are installed (marker `godot`, as
every browser test of the suite); these need Chrome only.
"""

import io
import json
import os
import time
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("yaml")
pytest.importorskip("matplotlib")
pytest.importorskip("mujoco")
pytest.importorskip("websockets")
pytest.importorskip("PIL")

import test_report_export  # noqa: E402
import test_timeline_coverage  # noqa: E402
from test_evaluation_sets import fmt  # noqa: E402
from test_report_export import _by_run, _keys, _modes, _run_id, _stored  # noqa: E402
from test_report_export import _without_new_keys as plain  # noqa: E402
from test_results_server import Client, _viewer_build  # noqa: E402

from interactionbench.evaluation.server import ResultsApp  # noqa: E402

# the synthetic runs pd-a, pd-b and pd-c and their evaluations (test_report_export's fixture)
runs = test_report_export.runs
SOURCE = "InteractionBench outcomes"


def _chrome() -> str:
    chrome = os.environ.get("CHROME")
    if not chrome:
        pytest.skip("set CHROME to a Chrome or Chromium executable for the browser tests")
    return chrome


# Helpers the tests install in the page: find a viewer's card, a button by its text, a control by
# its label, and change a control the way a person does (its value, then its events: a slider
# sends input while it moves and change when it is let go).
HELPERS = """(() => {
  window.__card = (n) => [...document.querySelectorAll('.wcard')].find((c) => { const b = c.querySelector(':scope > .thead > b'); return b && b.textContent === 'Viewer ' + n; });
  window.__button = (root, text) => [...(root || document).querySelectorAll('button')].find((b) => b.textContent.trim().startsWith(text) && !b.disabled);
  window.__control = (label) => document.querySelector('[aria-label="' + label + '"]');
  window.__set = (label, value) => { const e = __control(label); e.value = value; if (e.type === 'range') e.dispatchEvent(new Event('input')); e.dispatchEvent(new Event('change')); return e.value; };
  window.__tick = (label, on) => { const e = __control(label); if (!e) return 'absent'; if (e.disabled) return 'disabled'; if (e.checked !== on) e.click(); return __control(label).checked; };
  return true;
})()"""  # noqa: E501 (embedded JavaScript kept on long lines)


COUNT = "(() => {{ [...__control('How many viewers').querySelectorAll('button')].find((b) => b.textContent === '{n}').click(); return vw().count; }})()"  # noqa: E501
TILES = "JSON.stringify(vw().tiles.slice(0, vw().count).map((t) => [t.kind, t.method, t.mode]))"
OPEN = "[...document.querySelectorAll('button')].find((b) => b.textContent === 'Export' && b.hasAttribute('aria-expanded')).click()"  # noqa: E501
ITEMS = "JSON.stringify([...document.querySelectorAll('[aria-label=Export] input[type=checkbox]')].map((e) => e.getAttribute('aria-label')).filter((l) => !/^Viewer \\d|^Human/.test(l)))"  # noqa: E501
STATUS = "(document.querySelector('[aria-label=Export] [role=status]') || {}).textContent || ''"
APPLIED = "JSON.stringify({ folder: st.applied.folder, evaluations: st.applied.evaluations, reports: st.applied.reports, tau: st.applied.scenarioDoc.trigger.tau_m })"  # noqa: E501


class Page:
    """One results page in a fresh headless Chrome, with a download folder per download."""

    def __init__(self, url: str, downloads: Path):
        from browser_cdp import Browser

        self.browser = Browser(_chrome())
        self.downloads, self.count = downloads, 0
        self.browser.call("Page.navigate", url=url)
        self.wait("typeof vw === 'function' && !!document.getElementById('root').textContent")
        self.js(HELPERS)

    def js(self, expression: str) -> Any:
        return self.browser.eval(expression)

    def wait(self, expression: str, timeout: float = 60) -> Any:
        return self.browser.wait(expression, timeout)

    def click(self, text: str, card: int | None = None) -> None:
        within = f"__card({card})" if card else "document"
        found = self.js(f"(() => {{ const b = __button({within}, {json.dumps(text)});"
                        " if (b) b.click(); return !!b; })()")  # fmt: skip
        assert found, (text, card)

    def go(self, tab: str) -> None:
        self.js(f"location.hash = {json.dumps(tab)}")
        self.wait(f"location.hash === {json.dumps(tab)} && !!document.querySelector('h1')")
        self.js(HELPERS)

    def viewers(self, tiles: list[Any]) -> None:
        """Viewers 1, 2, ... show `tiles`: "human" (the page's human reference, as it is), or
        (method, mode), each chosen with the viewer's own Edit (or "Retargeted robot"),
        Retargeting and Physics run controls."""
        self.go("#viewer")
        assert self.js(COUNT.format(n=len(tiles))) == len(tiles)
        for n, tile in enumerate(tiles, start=1):
            if tile == "human":
                continue
            method, mode = tile
            if self.js(f"vw().tiles[{n - 1}].kind") == "human":  # a robot instead: Change type
                self.click("Edit", card=n)
                self.click("Change type", card=n)
            new = self.js(f"!!__button(__card({n}), 'Retargeted robot')")
            self.click("Retargeted robot" if new else "Edit", card=n)
            assert self.js(f"__set('Retargeting of viewer {n}', {json.dumps(method)})") == method
            assert self.js(f"__set('Physics run of viewer {n}', {json.dumps(mode)})") == mode
            self.click("Done", card=n)
        want = [["human"] if t == "human" else ["robot", *t] for t in tiles]
        shown = [t[:1] if t[0] == "human" else t for t in json.loads(self.js(TILES))]
        assert shown == want, shown

    def export(self, items: dict[str, bool]) -> tuple[str, bytes, str]:
        """Results, Export, the ticks in `items` (others off), Download: (name, bytes, message)."""
        self.go("#results")
        if self.js("!__control('Export') || __control('Export').getAttribute('role') !== 'dialog'"):
            self.js(OPEN)
        self.wait("!!document.querySelector('[role=dialog][aria-label=Export]')")
        labels = self.js(ITEMS)
        for label in json.loads(labels):
            got = self.js(f"__tick({json.dumps(label)}, {json.dumps(items.get(label, False))})")
            assert got in (items.get(label, False), "disabled"), (label, got)
        self.count += 1
        folder = self.downloads / f"download {self.count}"
        folder.mkdir(parents=True)
        self.browser.call("Browser.setDownloadBehavior", behavior="allow", downloadPath=str(folder))
        self.click("Download")
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            done = [p for p in folder.iterdir() if not p.name.endswith(".crdownload")]
            if done:
                break
            time.sleep(0.1)
        (path,) = done
        message = self.js(STATUS)
        return path.name, path.read_bytes(), message

    def full(self) -> tuple[list[dict[str, Any]], str]:
        name, data, message = self.export({"Full results (report.json)": True})
        assert name.endswith("_report.json") and message == f"Downloaded {name}.", (name, message)
        return json.loads(data), message

    def apply(self, edit: bool) -> dict[str, Any]:
        """Rules: Apply to clip, as the tab shows the scenario (edit: trigger 28 cm for 3 frames);
        the page's applied state (the server's answer)."""
        self.go("#rules")
        self.wait("document.body.innerText.includes('Apply to the evaluations')")
        if edit:
            self.click("Next: When it happens")
            self.js("__set('How close', '28')")
            self.js("__set('How long', '3')")
        before = self.js("st.applied ? st.applied.folder : null")
        self.click("Apply to clip")
        self.wait(
            f"!st.applying && ((st.applied && st.applied.folder !== {json.dumps(before)}) || "
            "document.body.innerText.includes('Apply failed'))",
            300,
        )
        assert "Apply failed" not in self.js("document.body.innerText")
        assert "Scenario applied to clip" in self.js("document.body.innerText")
        return dict(json.loads(self.js(APPLIED)))

    def exceptions(self) -> list[str]:
        return [line for line in self.browser.console() if line.startswith("exception")]

    def close(self) -> None:
        self.browser.close()


# ---- Full results -------------------------------------------------------------------------------


def _served(runs: dict[str, Any], tmp_path: Path) -> Client:
    """The results server of the runs, with a stand-in browser viewer build (no Godot needed):
    the page then offers every physics run in its Physics run menu, as it does with a real build
    (without one a physics run has no view and its choice is disabled)."""
    build = _viewer_build(tmp_path / "viewer build")
    return Client(ResultsApp([runs["runs"]], state=tmp_path / "state", web_viewer=build))


@pytest.mark.godot
def test_full_results_of_an_older_run_in_chrome(runs: dict[str, Any], tmp_path: Path):
    """Set handshake-mini (pd-a, then pd-b, of one method): the physics viewer of the older run
    pd-a, chosen with the page's controls, downloads pd-a's own records exactly as stored (its own
    physics section and source), never pd-b's; pd-b's physics viewer downloads pd-b's."""
    served = _served(runs, tmp_path)
    roots = served.app.redact_roots
    page = None
    try:
        clip, column, modes = _modes(served, "handshake-mini")
        keys = _keys(served, "handshake-mini")
        page = Page(f"{served.base}/sets/handshake-mini/#viewer", tmp_path / "downloads")
        exported = {}
        for run_id in ("pd-a", "pd-b"):
            page.viewers([(column, modes[run_id])])
            exported[run_id], _ = page.full()
        assert page.exceptions() == []
    finally:
        if page is not None:
            page.close()
        served.close()
    for run_id, records in exported.items():
        result = runs["fixture"][run_id]
        assert {_run_id(r) for r in records} == {run_id}
        assert [plain(r) for r in records] == _stored(result, roots)
        assert {json.dumps(r["exported_from"], sort_keys=True) for r in records} == {
            json.dumps(
                {
                    "evaluation": keys[run_id],
                    "evaluation_id": result.record["evaluation_id"],
                    "run": run_id,
                    "column": column,
                    "viewers": [{"viewer": 1, "shown_as": "physics run", "mode": modes[run_id]}],
                    "applied": None,
                },
                sort_keys=True,
            )
        }
    assert "pd-b" not in json.dumps(exported["pd-a"])


@pytest.mark.godot
def test_full_results_of_repeats_and_mixed_viewers_before_and_after_apply_in_chrome(
    runs: dict[str, Any], tmp_path: Path
):
    """Set repeats, in Chrome with the page's own controls. Before Apply: the physics viewers of
    two repeats of the controller (pd-a, pd-b) download both runs' own records (both keypoint
    profiles) and nothing of pd-c; pd-a alone downloads pd-a's; a kinematic viewer with pd-a's
    physics viewer downloads the column's records (pd-c's evaluation) and pd-a's. After the Rules
    tab's Apply of its scenario as shown, and after an edited Apply (28 cm for 3 frames): the same
    selections download each run's own applied records (the applied units of the answer, their
    own run in the physics section, the applied scenario), never another run's. Reset downloads
    the stored records again."""
    served = _served(runs, tmp_path)
    roots = served.app.redact_roots
    stored = {r: _stored(runs["repeats"][r], roots) for r in ("pd-a", "pd-b", "pd-c")}
    sources = [
        runs["repeats"][r].directory / name
        for r in ("pd-a", "pd-b", "pd-c")
        for name in ("report.json", "evaluation.json", "gap_curves.json")
    ]
    before = {path: path.read_bytes() for path in sources}
    page = None
    selections = {"repeats": ("pd-a", "pd-b"), "alone": ("pd-a",), "mixed": ("kinematic", "pd-a")}
    exported: dict[str, dict[str, list[dict[str, Any]]]] = {}
    applied: dict[str, dict[str, Any]] = {}
    try:
        clip, column, modes = _modes(served, "repeats")
        keys = _keys(served, "repeats")
        page = Page(f"{served.base}/sets/repeats/#viewer", tmp_path / "downloads")

        def export_all(state: str) -> None:
            for name, chosen in selections.items():
                page.viewers([(column, modes.get(r, r)) for r in chosen])
                exported.setdefault(state, {})[name], _ = page.full()

        export_all("stored")
        applied["same"] = page.apply(edit=False)
        export_all("same")
        applied["edited"] = page.apply(edit=True)
        export_all("edited")
        page.go("#rules")
        page.click("Reset to the evaluated results")
        assert page.js("st.applied") is None
        export_all("reset")
        assert page.exceptions() == []
    finally:
        if page is not None:
            page.close()
        served.close()
    # Apply and the exports never write an evaluation's own files
    assert {path: path.read_bytes() for path in sources} == before
    for state in ("stored", "reset"):
        files = exported[state]
        assert sorted(_by_run(files["repeats"])) == ["pd-a", "pd-b"]
        for run_id, records in _by_run(files["repeats"]).items():
            assert [plain(r) for r in records] == stored[run_id]
            assert {r["keypoint_profile"] for r in records} == {"anatomical", "elbows"}
            assert {r["exported_from"]["evaluation"] for r in records} == {keys[run_id]}
            assert all(r["exported_from"]["applied"] is None for r in records)
        assert [plain(r) for r in files["alone"]] == stored["pd-a"]
        mixed = _by_run(files["mixed"])
        assert sorted(mixed) == ["pd-a", "pd-c"]
        assert [plain(r) for r in mixed["pd-c"]] == stored["pd-c"]
        assert [plain(r) for r in mixed["pd-a"]] == stored["pd-a"]
        assert mixed["pd-c"][0]["exported_from"]["viewers"] == [
            {"viewer": 1, "shown_as": "kinematic reference", "mode": "kinematic"}
        ]
        assert mixed["pd-a"][0]["exported_from"]["viewers"] == [
            {"viewer": 2, "shown_as": "physics run", "mode": modes["pd-a"]}
        ]
    assert applied["same"]["folder"] != applied["edited"]["folder"]
    assert applied["edited"]["tau"] == 0.28
    for state in ("same", "edited"):
        answer, files = applied[state], exported[state]
        units = {u["run"]: u for u in answer["evaluations"]}
        assert sorted(units) == ["pd-a", "pd-b", "pd-c"]
        assert all(units[r]["id"] == keys[r] for r in units)
        for run_id in ("pd-a", "pd-b"):
            assert {_run_id(r) for r in units[run_id]["records"]} == {run_id}
        repeats = _by_run(files["repeats"])
        assert sorted(repeats) == ["pd-a", "pd-b"] and "pd-c" not in json.dumps(files["repeats"])
        for run_id, records in repeats.items():
            assert [plain(r) for r in records] == units[run_id]["records"]
            assert {r["exported_from"]["applied"] for r in records} == {answer["folder"]}
            assert {r["exported_from"]["evaluation"] for r in records} == {keys[run_id]}
            assert {r["result"]["scenario"]["tau_m"] for r in records} == {answer["tau"]}
        assert [plain(r) for r in files["alone"]] == units["pd-a"]["records"]
        mixed = _by_run(files["mixed"])
        assert sorted(mixed) == ["pd-a", "pd-c"]
        assert [plain(r) for r in mixed["pd-c"]] == answer["reports"]
        assert [plain(r) for r in mixed["pd-a"]] == units["pd-a"]["records"]
        # the applied units on disk, as the server wrote them (local folders redacted)
        from interactionbench.evaluation.redact import redact

        on_disk = json.loads((tmp_path / "state" / answer["folder"] / "units.json").read_text())
        for unit in redact(on_disk, roots):
            if unit["run"] in ("pd-a", "pd-b"):
                own = [{"clip_id": clip, **r} for r in unit["records"]]
                assert [plain(r) for r in repeats[unit["run"]]] == own
    # the scenario as the Rules tab shows it is the evaluated one: every applied physics number
    # is the stored one; the edited trigger changes pd-a's interaction numbers
    same = _by_run(exported["same"]["repeats"])
    for run_id in ("pd-a", "pd-b"):
        assert [r["result"]["physics_ib"] for r in same[run_id]] == [
            r["result"]["physics_ib"] for r in stored[run_id]
        ]
    edited = _by_run(exported["edited"]["repeats"])["pd-a"]
    assert [r["result"]["physics_ib"]["pd"]["interaction"] for r in edited] != [
        r["result"]["physics_ib"]["pd"]["interaction"] for r in stored["pd-a"]
    ]


# ---- Charts (PNG) -------------------------------------------------------------------------------

# The chart pictures of the Results tab's export as the page draws them (chartPicture), each laid
# out in the document so every text of it (title, run identities, bar values and names, the label
# of your pass/fail line) can be measured in the browser's own fonts, in the picture's own units.
PICTURES = """(() => {
  const robots = robotRuns(), first = robots.find((x) => x.run), ty = typeById(first.tl.type), ex = exportRuns();
  const m = { robots, ty, on: rs().on || tickedFor(ty), ex, ety: ty }, em = exportModel(m);
  return JSON.stringify(resultPanels(em.kin, ty, em.s.groups.flatMap((g) => g.rows)).map((p) => {
    const pic = chartPicture(p, em.runs); document.body.append(pic.svg);
    const outer = pic.svg.getBoundingClientRect(), S = pic.S;
    const texts = [...pic.svg.querySelectorAll('text')].map((t) => { const b = t.getBoundingClientRect(); return { text: t.textContent, x: (b.left - outer.left) / S, y: (b.top - outer.top) / S, w: b.width / S, h: b.height / S }; });
    const line = !!pic.svg.querySelector('line.thr');
    pic.svg.remove();
    return { key: p.key, name: p.name, unit: p.unit, bars: p.bars.length, line, W: pic.W, H: pic.H, S: pic.S, title: pic.title, ids: pic.ids, texts };
  }));
})()"""  # noqa: E501 (embedded JavaScript kept on long lines)
# A passing target on the metric (as the Rules tab stores it) far above its value: the chart draws
# your pass/fail line, labelled "your line 1.23e+5", wider than the one bar.
TARGET = """(() => {
  const ty = typeById(vw().tiles[0].type), doc = linesDoc(ty), row = allRows(shown()[0]).find((y) => displayName(y.r) === %s);
  const cand = { ...doc, rules: [{ id: 'r1', metric: row.r.key, must_be: 'at_most', value: { value: 123456, unit: unitText(row.r), source: 'guess' } }] };
  const ok = RulesCore.validate(cand, rlTagged(ty)).ok; if (ok) st.rules[ty.id] = cand; return ok;
})()"""  # noqa: E501 (embedded JavaScript kept on long lines)
# the width of text in the browser's own fonts, measured here, independently of the page
MEASURE = (
    "(() => {{ const c = document.createElement('canvas').getContext('2d');"
    " c.font = {font}; return c.measureText({text}).width; }})()"
)


def _only_metric(page: Page, label: str) -> None:
    """Results: tick the metric `label` only (the Metrics card of the tab)."""
    page.go("#results")
    boxes = page.js(
        "JSON.stringify([...document.querySelectorAll('.rlayout input[type=checkbox]')]"
        ".map((e) => e.getAttribute('aria-label')))"
    )
    assert label in json.loads(boxes), boxes
    for other in json.loads(boxes):
        page.js(f"__tick({json.dumps(other)}, {json.dumps(other == label)})")
        page.js(HELPERS)


def _png(page: Page, title: str, identity: str) -> dict[str, Any]:
    """Download the Charts (PNG) export of the one ticked metric and check the picture: its size
    is the page's own (S times its CSS size), it has its bars and captions, the whole title and
    every whole identity line is inside it, and nothing is cut at its right or bottom edge."""
    from PIL import Image

    name, data, message = page.export({"Charts (PNG)": True})
    assert name.endswith(".png") and message == f"Downloaded {name}.", (name, message)
    image = Image.open(io.BytesIO(data)).convert("RGB")
    w, h = image.size
    s = 2  # the page draws its PNGs at twice their CSS size
    # measured here, in the browser's fonts: wide enough for the title (13 px bold) and for every
    # part of the identity (10 px), with their margins
    font = {"title": "'700 13px sans-serif'", "line": "'400 10px sans-serif'"}
    need = page.js(MEASURE.format(font=font["title"], text=json.dumps(title)))
    parts = [page.js(MEASURE.format(font=font["line"], text=json.dumps(p))) for p in identity.split(" · ")]  # fmt: skip # noqa: E501
    assert w / s >= need + 16 and w / s >= max(parts) + 16, (w, s, need, parts)
    pixels = image.load()
    dark = sum(1 for x in range(w) for y in range(h) if sum(pixels[x, y]) < 600)
    assert dark > 200  # bars, axis and captions are drawn
    white = (255, 255, 255)
    edge = [(x, y) for x in range(w - 2 * s, w) for y in range(h) if pixels[x, y] != white]
    edge += [(x, y) for y in range(h - 2 * s, h) for x in range(w) if pixels[x, y] != white]
    assert edge == [], edge[:10]  # nothing reaches the right or bottom edge: nothing is cut off
    (picture,) = json.loads(page.js(PICTURES))
    assert picture["S"] == s and (w, h) == (picture["W"] * s, picture["H"] * s), (w, h, picture)
    # every text of the picture is inside it, in the browser's own measure
    texts = {t["text"] for t in picture["texts"]}
    assert set(picture["title"]) | set(picture["ids"]) <= texts, (texts, picture)
    for text in picture["texts"]:
        assert text["x"] >= 0 and text["y"] >= 0, text
        assert text["x"] + text["w"] <= picture["W"] and text["y"] + text["h"] <= picture["H"], text
    # the whole texts, wrapped at their separators or spaces (a line broken after " ·" goes on
    # with the next part): nothing is dropped or shortened
    assert " ".join(picture["title"]) == title, picture["title"]
    assert " ".join(picture["ids"]) == identity, (picture["ids"], identity)
    return picture


@pytest.mark.godot
def test_chart_pngs_keep_their_whole_title_and_identity_in_chrome(
    runs: dict[str, Any], tmp_path: Path
):
    """One kinematic viewer, one ticked metric (Average workspace distance) and a passing target
    on it: the Charts (PNG) export downloads one picture of one bar whose title, unit, the run's
    whole identity (source, type, clip, method, mode, policy), the bar's value and name and the
    label of the dashed pass/fail line ("your line 1.23e+5", wider than the bar) are inside it at
    a legible size. After Apply the identity also names the applied scenario and wraps onto more
    lines, still inside."""
    served = _served(runs, tmp_path)
    page = None
    try:
        clip, column, _ = _modes(served, "repeats")
        page = Page(f"{served.base}/sets/repeats/#viewer", tmp_path / "downloads")
        page.viewers([(column, "kinematic")])
        assert page.js(TARGET % json.dumps("Average workspace distance")) is True
        _only_metric(page, "Average workspace distance")
        unit = page.js("(() => { const r = allRows(shown()[0]).find((y) => y.r.key.startsWith('awd')); return unitText(r.r); })()")  # fmt: skip # noqa: E501
        title = "Average workspace distance" + (f" ({unit})" if unit else "")
        kind = page.js("vw().tiles[0].type")
        identity = f"Viewer 1: {SOURCE} · {kind} · clip {clip} · {column} · kinematic · no policy"
        one = _png(page, title, identity)
        assert one["bars"] == 1 and len(one["title"]) == 1 and one["ids"] == [identity]
        assert one["line"] is True and "your line 1.23e+5" in {t["text"] for t in one["texts"]}
        assert one["W"] > 24 + 56  # wider than the one bar: the captions set the width
        answer = page.apply(edit=False)
        page.viewers([(column, "kinematic")])
        _only_metric(page, "Average workspace distance")
        after = _png(page, title, f"{identity} · applied scenario {answer['folder']}")
        assert len(after["ids"]) >= 2  # the long identity wraps, nothing is cut
        assert page.exceptions() == []
    finally:
        if page is not None:
            page.close()
        served.close()


# ---- a shorter pane beside a longer one ---------------------------------------------------------


# b's pane has loaded its frame file %s; what every rendered-frame pane and readout shows
LOADED = "(() => { const x = ui.imgs.find((y) => y.c.run === 'b'); return x.img.complete && x.img.naturalWidth > 0 && x.img.src.split('?')[0].endsWith(%s); })()"  # noqa: E501
SEEN = """JSON.stringify({ text: document.body.innerText, now: ui.gapNow.textContent,
  panes: ui.imgs.map((x) => ({ run: x.c.run, src: x.img.getAttribute('src'), cap: x.cap.innerText, line: x.svg ? getComputedStyle(x.svg).display : null, label: x.label ? x.label.textContent : null })) })"""  # noqa: E501 (embedded JavaScript kept on long lines)


@pytest.fixture(scope="module")
def boundary(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    return test_timeline_coverage.boundary_set(tmp_path_factory.mktemp("browser coverage") / "set")


@pytest.mark.godot
def test_a_shorter_pane_ends_at_its_last_sample_in_chrome(boundary: dict[str, Any], tmp_path: Path):
    """Rendered-frame panes of a (60 fps, 1.5 s) and b (15 fps, 1.0 s), chosen with the page's
    controls, b's flags driving the readout: scrubbing to timeline frame 60 shows b's frame 15
    with its hand gap drawn and read; at frame 61 (1.0167 s, where b's nearest frame still rounds
    to 15) and at frame 90 b's pane holds its frame 15 picture, says the run ended, draws no hand
    gap and the readout says "no data", while a plays on with its own frame and value."""
    from test_timeline_coverage import _rate, _values, nearest

    a, b = boundary["a"], boundary["b"]
    fa, fb = _rate(a), _rate(b)
    va, vb = _values(a), _values(b)
    served = Client(ResultsApp(boundary["roots"], state=tmp_path / "state"))
    page = None
    seen = {}
    try:
        page = Page(f"{served.base}/sets/boundary/#viewer", tmp_path / "downloads")
        page.browser.call("Emulation.setDeviceMetricsOverride", width=1600, height=2600,
                          deviceScaleFactor=1, mobile=False)  # fmt: skip
        page.viewers(["human", ("a", "kinematic"), ("b", "kinematic")])
        page.js("__set('Jump using the flags of', '3')")
        page.js(HELPERS)
        assert page.js("ui.v.g.n") == 91 and page.js("ui.v.g.mixed") is True
        for f in (60, 61, 90):
            page.js(f"__set('Pause at a frame', '{f}')")
            k = min(nearest(f, fa, fb), 15)
            want = f"/b/{k:04d}.jpg"
            page.wait(LOADED % json.dumps(want))
            seen[f] = json.loads(page.js(SEEN))
        assert page.exceptions() == []
    finally:
        if page is not None:
            page.close()
        served.close()
    for f, state in seen.items():
        k = nearest(f, fa, fb)
        panes = {p["run"]: p for p in state["panes"]}
        text = state["text"]
        assert panes["a"]["src"].split("?")[0].endswith(f"/a/{f:04d}.jpg")
        assert panes["a"]["line"] != "none" and panes["a"]["label"].startswith(f"{fmt(va[f])} cm")
        assert panes["b"]["src"].split("?")[0].endswith(f"/b/{min(k, 15):04d}.jpg")
        if f == 60:
            assert f"frame 15 ({15 / fb:.2f} s)" in panes["b"]["cap"] and "run ended" not in text
            assert panes["b"]["line"] != "none" and panes["b"]["label"].startswith(fmt(vb[15]))
            assert f"Hand gap now (Viewer 3: its frame 15, 1.00 s): {fmt(vb[15])} cm" in text
            assert state["now"] == f"{fmt(vb[15])} cm"
        else:
            assert panes["b"]["cap"].endswith("run ended at frame 15"), panes["b"]
            assert panes["b"]["line"] == "none"
            assert (
                f"Hand gap now (Viewer 3: its frame {k}, {k / fb:.2f} s): no data, past its last"
                " value at frame 15 (1.00 s)" in text
            ), text
            assert state["now"] == "no data"
