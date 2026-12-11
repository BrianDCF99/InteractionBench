"""The distance line in a real browser, on a page built from the local runs (needs a built page
being served, Playwright and a Chrome; skipped otherwise).

    IB_LINES_PAGE=http://127.0.0.1:<port>/index.html [IB_CHROME=<Chrome program>] IB_RUNS=<folder
    with manifest.json> pytest tests/test_viewer_lines_browser.py

Checks, for clips 377 and 1137 and for the kinematic and the physics pane: both panes start with
the line on; at the first frame, the window's first and last frames, the
clip's worst frame, the last frame and the frames around the first fall, the label equals the
chart value and the number under the pane; the endpoints equal the wrist
poses of the replay (computed here with numpy from the same reference and outcome files); the
physics label says "(after the fall)" from the first fall on; the toggle hides
and shows the line; the palm point and a target reach the viewer through the bridge."""

import asyncio
import json
import math
import os
import re
import sys
from pathlib import Path

import numpy as np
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
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "third_party" / "ib_viewer"))
STATE = """() => (ui.v3 || []).map((x) => ({ mode: x.tl.mode, method: x.tl.method, ready: x.ready, canLine: x.canLine, fall: x.fallFrame, worst: x.stats ? x.stats.worst : null,
   from: x.s ? x.s.from : null, to: x.s ? x.s.to : null, gapText: x.gap.textContent, cap: x.cap.textContent, n: x.c.n_frames, src: x.frame.getAttribute("src"),
   info: x.ready ? JSON.parse(x.frame.contentWindow.ibViewer.measureInfo()) : null })) """  # noqa: E501 (retained literal/expectation)


def replays(tmp):
    import mujoco

    from evalkit.tools import build_ib_viewer3d as B
    from evalkit.tools import ib_manifest as M

    man = M.load(IB_RUNS / "manifest.json")
    model = mujoco.MjModel.from_xml_path(str(man["runs"][0]["model"]))
    ids, names = B.mesh_bodies(model, 2)
    out = {}
    for r in man["runs"]:
        ref, idx, t_keep, fps, stride = B.kept_times(r["reference"])
        actors = sorted(ref["actors"])
        modes = {
            "kinematic": B.reference_frames(ref, idx, fps, model, ids, names),
            **{
                c: B.outcome_frames(d, t_keep, fps, actors, names, "x")[0]
                for c, d in r["outcomes"].items()
            },
        }
        for mode, frames in modes.items():
            out[f"{r['clip']}_{r['method']}_{mode}"] = frames
    return out


def wrist(frames, k, actor, side, palm=False):
    p = frames[k]["actors"][actor]["body_poses"][f"{side}_wrist_yaw_link"]
    o = np.array(p[:3])
    if not palm:
        return o
    w, x, y, z = p[3:7]
    n = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    v, q = np.array([0.08, 0, 0]), np.array([x, y, z])
    t = np.cross(q, v)
    return o + v + 2 * (w * t + np.cross(q, t))


def test_the_distance_line_in_a_real_browser(tmp_path):
    from playwright.async_api import async_playwright

    data = replays(tmp_path)

    async def main():
        problems = []
        async with async_playwright() as p:
            b = await p.chromium.launch(
                executable_path=CHROME,
                args=[
                    "--use-gl=angle",
                    "--use-angle=swiftshader",
                    "--enable-unsafe-swiftshader",
                    "--ignore-gpu-blocklist",
                ],
            )
            pg = await b.new_page(viewport={"width": 1400, "height": 2300})
            logs = []
            pg.on("console", lambda m: logs.append(m.text))
            pg.on("pageerror", lambda e: logs.append("PAGEERROR " + str(e)))
            ready = "(ui.v3||[]).length===2 && ui.v3.every((x)=>x.ready)"
            await pg.goto(PAGE)
            await asyncio.sleep(1)
            await pg.get_by_role("tab", name="Viewer").click()
            await pg.wait_for_function(ready, timeout=180000)
            await asyncio.sleep(2)
            for clip, tag in (("377", "handshake"), ("1137", "hug")):
                if clip == "1137":
                    await pg.select_option("select[aria-label='Switch clip']", index=1)
                    await asyncio.sleep(1)
                    await pg.wait_for_function(ready, timeout=180000)
                    await asyncio.sleep(2)
                st = await pg.evaluate(STATE)
                if not all(
                    x["ready"] and x["canLine"] and x["info"]["on"] and x["info"]["visible"]
                    for x in st
                ):
                    problems.append(
                        (clip, "line not available/on", [(x["mode"], x["canLine"]) for x in st])
                    )
                for i, x in enumerate(st):
                    frames = data[re.search(r"replay=([^&]+)", x["src"]).group(1)]
                    n, fall, worst = len(frames), x["fall"], x["worst"]
                    for f in sorted(
                        {
                            0,
                            x["from"] or 0,
                            (x["to"] or n) - 1,
                            worst or 0,
                            n - 1,
                            *([fall - 1, fall, fall + 1] if fall is not None else []),
                        }
                    ):
                        await pg.evaluate(f"() => {{ vw().frame = {f}; vsync(); }}")
                        await asyncio.sleep(0.7)
                        s = (await pg.evaluate(STATE))[i]
                        info = s["info"]
                        chart = await pg.evaluate(
                            f"() => fmt(ui.v3[{i}].s.vals[Math.min({f}, ui.v3[{i}].c.n_frames - 1)])"  # noqa: E501 (retained literal/expectation)
                        )
                        under = re.search(r"Hand gap now: ([\d.]+) cm", s["gapText"]).group(1)
                        sides = (
                            [(a, c) for a in ("left", "right") for c in ("left", "right")]
                            if tag == "hug"
                            else [("right", "right")]
                        )
                        d = [
                            np.linalg.norm(wrist(frames, f, "r1", a) - wrist(frames, f, "r2", c))
                            * 100
                            for a, c in sides
                        ]
                        k = int(np.argmin(d))
                        ends = np.allclose(
                            info["a"], wrist(frames, f, "r1", sides[k][0]), atol=1e-9
                        ) and np.allclose(info["b"], wrist(frames, f, "r2", sides[k][1]), atol=1e-9)
                        want_after = x["mode"] != "kinematic" and fall is not None and f >= fall
                        ok = (
                            info["label"].split(" cm")[0] == chart == under
                            and ends
                            and info["label"].endswith("(after the fall)") == want_after
                            and info["frame"] == f
                            and info["pair"] == k
                        )
                        if not ok:
                            problems.append((clip, x["mode"], f, info["label"], chart, under, ends))
            await pg.evaluate("() => { vw().showGap = false; vsync(); }")
            await asyncio.sleep(0.7)
            st = await pg.evaluate(STATE)
            if not all(
                not x["info"]["on"]
                and not x["info"]["visible"]
                and "distance line:" not in x["cap"]
                for x in st
            ):
                problems.append(("toggle off did not hide the line", [x["info"] for x in st]))
            await pg.evaluate("() => { vw().showGap = true; vsync(); }")
            await asyncio.sleep(0.7)
            if not all(x["info"]["on"] and x["info"]["visible"] for x in await pg.evaluate(STATE)):
                problems.append(("toggle on did not show the line",))
            x0 = (await pg.evaluate(STATE))[0]
            frames = data[re.search(r"replay=([^&]+)", x0["src"]).group(1)]
            f = 75
            await pg.evaluate(f"() => {{ vw().frame = {f}; vsync(); }}")
            await asyncio.sleep(0.7)
            await pg.evaluate(
                "(c) => ui.v3[0].frame.contentWindow.ibViewer.setMeasure(c)",
                json.dumps({"show": True, "scenario": "hug", "point": "palm", "round_decimals": 6}),
            )
            await asyncio.sleep(0.5)
            info = (await pg.evaluate(STATE))[0]["info"]
            pal = [
                (
                    i,
                    j,
                    np.linalg.norm(
                        wrist(frames, f, "r1", ("left", "right")[i], True)
                        - wrist(frames, f, "r2", ("left", "right")[j], True)
                    )
                    * 100,
                )
                for i in (0, 1)
                for j in (0, 1)
            ]
            best = min(pal, key=lambda t: t[2])
            if not (
                abs(info["value_cm"] - best[2]) < 1e-9 and info["pair"] == 2 * best[0] + best[1]
            ):
                problems.append(("palm point differs", info["value_cm"], best))
            await pg.evaluate(
                "(c) => ui.v3[0].frame.contentWindow.ibViewer.setMeasure(c)",
                json.dumps(
                    {
                        "show": True,
                        "scenario": "handshake",
                        "point": "wrist",
                        "threshold_cm": 25,
                        "round_decimals": 3,
                    }
                ),
            )
            await asyncio.sleep(0.4)
            if (await pg.evaluate(STATE))[0]["info"]["threshold_cm"] != 25:
                problems.append(("the target did not reach the viewer",))
            errors = [line for line in logs if "rror" in line]
            await b.close()
        return problems, errors

    problems, errors = asyncio.run(main())
    assert not problems, problems[:5]
    assert not errors, errors[:3]
