"""Rules -> Viewer the way a reader goes, in a real browser, on a page built from the local runs
(needs a built page being served, Playwright and a Chrome; skipped otherwise).

    IB_LINES_PAGE=http://127.0.0.1:<port>/index.html [IB_CHROME=<Chrome program>] IB_RUNS=<folder
    with manifest.json> pytest tests/test_rules_to_viewer_browser.py

Every test starts on the Rules page, walks to the last step and presses "Next: open in Viewer" (it
never loads the Viewer URL directly). Checks: the button opens the Viewer
without a page error; both 3D panes are ready, the frame counter in the captions, the slider and
the status line is not negative and agrees, the "Show hand gap on the clip"
toggle is on and the distance line is on and visible at the first frame, at the first frame of the
interaction window and at the worst frame; Play moves the frame, the chart
cursor and the line, and a stale animation timestamp (the Play click is stamped inside a frame
that started earlier) never steps the frame below 0."""

import asyncio
import os
import re
from pathlib import Path

import pytest

PAGE = os.environ.get("IB_LINES_PAGE")
CHROME = os.environ.get("IB_CHROME", "/usr/bin/google-chrome")
IB_RUNS = Path(os.environ.get("IB_RUNS", "IB_RUNS-is-not-set")).expanduser()
pytestmark = [
    pytest.mark.external_assets,
    pytest.mark.skipif(
        not PAGE or not Path(CHROME).is_file() or not (IB_RUNS / "manifest.json").is_file(),
        reason="needs IB_LINES_PAGE (a served page), Chrome and the local runs",
    ),
]
ARGS = [
    "--use-gl=angle",
    "--use-angle=swiftshader",
    "--enable-unsafe-swiftshader",
    "--ignore-gpu-blocklist",
]
READY = "(ui.v3||[]).length===2 && ui.v3.every((x)=>x.ready)"
STATE = """() => ({ hash: location.hash, h1: document.querySelector('h1').textContent, frame: vw().frame, play: vw().play, showGap: vw().showGap,
   status: (document.body.innerText.match(/^Frame (-?\\d+) of \\d+ frames.*$/m) || [''])[0], slider: Number(document.querySelector('input[type=range]').value),
   toggle: [...document.querySelectorAll('label')].filter((l) => l.textContent.includes('Show hand gap on the clip')).map((l) => l.querySelector('input').checked),
   head: ui.chartHead ? ui.chartHead.getAttribute('x1') : null,
   panes: ui.v3.map((x) => { const i = JSON.parse(x.frame.contentWindow.ibViewer.measureInfo());
     return { cap: x.cap.textContent, capFrame: Number((/ frame (-?\\d+)/.exec(x.cap.textContent) || [])[1]), canLine: x.canLine, on: i.on, visible: i.visible, label: i.label, at: i.frame, worst: x.stats.worst, from: x.s.from }; }) })"""  # noqa: E501 (retained literal/expectation)


async def arrive(p):
    """A new page on the Rules tab, the last step, then the button the way a reader presses it."""
    b = await p.chromium.launch(executable_path=CHROME, args=ARGS)
    pg = await b.new_page(viewport={"width": 1400, "height": 1000})
    logs = []
    pg.on("pageerror", lambda e: logs.append("PAGEERROR " + str(e)))
    await pg.goto(PAGE.split("#")[0] + "#rules")
    await pg.wait_for_selector("h1:has-text('Rules')")
    for _ in range(8):
        if await pg.evaluate("rl().step") == 6:
            break
        await pg.locator(".nav button", has_text="Next:").first.click()
    button = pg.get_by_role("button", name="Next: open in Viewer")
    assert await button.count() == 1, "the last Rules step has no 'Next: open in Viewer' button"
    await button.click()
    await pg.wait_for_function(
        "location.hash === '#viewer' && document.querySelector('h1').textContent === 'Viewer'",
        timeout=15000,
    )
    await pg.wait_for_function(READY, timeout=180000)
    await asyncio.sleep(1.5)
    return b, pg, logs


def run(coro):
    from playwright.async_api import async_playwright

    async def main():
        async with async_playwright() as p:
            return await coro(p)

    return asyncio.run(main())


def consistent(s):
    f = round(s["frame"])
    problems = []
    if f < 0:
        problems.append(("negative frame", s["frame"]))
    if s["slider"] != f or not re.match(rf"Frame {f} of ", s["status"]):
        problems.append(("slider/status disagree with the frame", f, s["slider"], s["status"]))
    for x in s["panes"]:
        if x["capFrame"] != f or x["at"] != f:
            problems.append(
                ("caption or viewer frame differs", f, x["capFrame"], x["at"], x["cap"])
            )
        if not (x["canLine"] and x["on"] and x["visible"] and x["label"]):
            problems.append(("distance line not drawn", f, x["canLine"], x["on"], x["visible"]))
    return problems


def test_the_rules_button_opens_the_viewer_with_the_line_on():
    async def go(p):
        b, pg, logs = await arrive(p)
        out = {}
        s = await pg.evaluate(STATE)
        problems = consistent(s)
        if not (s["showGap"] and s["toggle"] == [True]):
            problems.append(
                ("the hand-gap toggle is off after arriving from Rules", s["showGap"], s["toggle"])
            )
        for name, f in (("window start", s["panes"][0]["from"]), ("worst", s["panes"][0]["worst"])):
            await pg.evaluate(f"() => {{ vw().frame = {f}; vsync(); }}")
            await asyncio.sleep(0.8)
            problems += [(name, *q) for q in consistent(await pg.evaluate(STATE))]
        await b.close()
        out["problems"], out["logs"] = problems, logs
        return out

    r = run(go)
    assert not r["problems"], r["problems"][:5]
    assert not r["logs"], r["logs"][:3]


def test_play_after_arriving_from_rules_moves_the_robots_the_cursor_and_the_line():
    async def go(p):
        b, pg, logs = await arrive(p)
        before = await pg.evaluate(STATE)
        await pg.get_by_role("button", name="Play").click()
        await asyncio.sleep(2.5)
        await pg.get_by_role("button", name="Pause").click()
        await asyncio.sleep(1.0)
        mid = await pg.evaluate(STATE)
        await b.close()
        return before, mid, logs

    before, mid, logs = run(go)
    assert mid["frame"] > before["frame"] + 5, (before["frame"], mid["frame"])
    assert not consistent(mid), consistent(mid)
    assert mid["head"] != before["head"]  # the chart cursor moved
    assert [x["label"] for x in mid["panes"]] != [
        x["label"] for x in before["panes"]
    ]  # the line's length followed the frame
    assert not logs, logs[:3]


def test_a_stale_animation_timestamp_never_gives_a_negative_frame():
    """Play stamps `last` with performance.now() inside a frame that started earlier, so the first
    animation timestamp can be older than `last`
    (a busy main thread: the Godot panes load for seconds): the old code stepped the frame back by
    that gap (1.1 s = about 33 frames), so the captions read 'frame -33'."""

    async def go(p):
        b, pg, logs = await arrive(p)
        await pg.get_by_role("button", name="Play").click()
        await pg.evaluate(
            "() => { vw().frame = 0; vtick(last - 1100); }"
        )  # an animation timestamp 1.1 s older than the Play click
        await asyncio.sleep(0.4)
        await pg.get_by_role("button", name="Pause").click()
        await asyncio.sleep(1.0)
        s = await pg.evaluate(STATE)
        await b.close()
        return s, logs

    s, logs = run(go)
    assert s["frame"] >= 0 and not consistent(s), (s["frame"], consistent(s))
    assert not logs, logs[:3]
