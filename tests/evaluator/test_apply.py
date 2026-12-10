"""POST /api/apply and the page's Apply rule flow, on synthetic clips only (no dataset files)."""

import importlib.util
import json
import shutil
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest
from evaluator_paths import PKG as ROOT

from evalkit import serve as SV
from evalkit.io import save_npz
from evalkit.serve import HOST, apply_request, make_server
from evalkit.synthetic import make_clip

SYN = ("--robot-config", str(ROOT / "configs" / "robots" / "synthetic.yaml"))
CH = {
    "name": "applied_rule",
    "interaction": "handshake",
    "trigger_cm": 35,
    "trigger_min_frames": 5,
    "success": {"cm": 30, "min_frames": 10},
}
needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")


def _snapshot(*dirs):
    return {
        str(p): (p.stat().st_size, p.stat().st_mtime_ns)
        for d in dirs
        if Path(d).exists()
        for p in sorted(Path(d).rglob("*"))
        if p.is_file()
    }


@pytest.fixture()
def env(tmp_path):
    npz = tmp_path / "npz"
    npz.mkdir()
    for m in ("gmr", "omni"):
        save_npz(
            make_clip(clip_id="377", method=m, T=120, contact_frames=(40, 80)), npz / f"377_{m}.npz"
        )
    return npz, tmp_path / "site" / "applied", tmp_path


def serve(npz, root, **kw):
    srv = make_server(npz.parent, 0, str(npz), None, root, kw.pop("apply_timeout", 120), SYN)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def post(srv, body, path="/api/apply", host=None):
    req = urllib.request.Request(
        f"http://{HOST}:{srv.server_address[1]}{path}",
        data=json.dumps(body).encode(),
        method="POST",
        headers={"Content-Type": "application/json", **({"Host": host} if host else {})},
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_apply_runs_the_report_into_a_new_folder_and_returns_the_page_data(env):
    npz, root, tmp = env
    before = _snapshot(ROOT / "results", ROOT / "data")
    srv = serve(npz, root)
    try:
        code, j = post(srv, {"choices": CH, "clip": "377"})
    finally:
        srv.shutdown()
        srv.server_close()
    assert (
        code == 200
        and j["folder"].startswith("site/applied/")
        and "name: applied_rule" in j["scenario_yaml"]
        and j["sentence"]
    )
    assert set(j["check"]) == {"windows", "trigger", "success", "flags", "n_frames", "fps"}
    t = j["data"]["tables"][0]
    assert (
        t["clip_id"] == "377"
        and t["columns"] == ["gmr", "omni"]
        and t["trigger"]["success"]["dist_m"] == 0.3
        and "labels" in j["data"]
    )
    folder = next(root.iterdir())
    assert (folder / "report.json").is_file() and (folder / "scenario.yaml").read_text() == j[
        "scenario_yaml"
    ]
    assert (
        _snapshot(ROOT / "results", ROOT / "data") == before
    )  # nothing under results/ or data/ was touched or created


def test_apply_refuses_a_non_localhost_host_and_a_bad_request(env):
    npz, root, tmp = env
    srv = serve(npz, root)
    try:
        assert post(srv, {"choices": CH, "clip": "377"}, host="evil.example")[0] == 403
        assert post(srv, {"choices": {**CH, "trigger_cm": -1}, "clip": "377"})[0] == 400
        assert post(srv, {"choices": CH, "clip": "../../etc"})[0] == 400
        assert post(srv, {"choices": CH, "clip": "1137"})[0] == 400
    finally:
        srv.shutdown()
        srv.server_close()
    assert not root.exists()  # nothing was created by any refused request


def test_apply_refuses_to_write_outside_site_applied(env):
    npz, root, tmp = env
    for bad in (tmp / "elsewhere", tmp / "site" / "other", tmp / "applied", ROOT / "results"):
        with pytest.raises(ValueError, match="site/applied"):
            apply_request({"choices": CH, "clip": "377"}, str(npz), None, bad, 5, SYN)
    assert not (tmp / "elsewhere").exists() and not (tmp / "applied").exists()


def test_apply_deletes_its_folder_when_the_report_fails_or_times_out(env, monkeypatch):
    npz, root, tmp = env
    monkeypatch.setattr(
        SV,
        "_report_command",
        lambda *a, **k: [sys.executable, "-c", "import sys; sys.stderr.write('boom'); sys.exit(3)"],
    )
    with pytest.raises(SV.ApplyError, match="failed.*boom"):
        apply_request({"choices": CH, "clip": "377"}, str(npz), None, root, 30)
    assert list(root.iterdir()) == []
    monkeypatch.setattr(
        SV, "_report_command", lambda *a, **k: [sys.executable, "-c", "import time; time.sleep(30)"]
    )
    with pytest.raises(SV.ApplyError, match="longer than 1 s"):
        apply_request({"choices": CH, "clip": "377"}, str(npz), None, root, 1)
    assert list(root.iterdir()) == []


def test_apply_error_reaches_the_client_and_the_server_keeps_serving(env, monkeypatch):
    npz, root, tmp = env
    monkeypatch.setattr(
        SV, "_report_command", lambda *a, **k: [sys.executable, "-c", "import sys; sys.exit(2)"]
    )
    srv = serve(npz, root)
    try:
        code, j = post(srv, {"choices": CH, "clip": "377"})
        assert code == 400 and "the report failed" in j["error"]
        assert post(srv, {"choices": CH, "clip": "377"}, path="/api/validate")[0] == 200
    finally:
        srv.shutdown()
        srv.server_close()
    assert list(root.iterdir()) == []


# ---- the page: Apply rule (served) and the file:// path, run under node with a small DOM stand-in
# --------------------------------------------------------------------------------------------------

STUB2 = r"""
const fs = require('fs'), vm = require('vm');
class El {
  constructor(tag) { this.tagName = tag; this.children = []; this.attrs = {}; this.className = ''; this._text = ''; this.style = { setProperty() {} }; this.listeners = {}; this.disabled = false; this.hidden = false; this.value = ''; }
  setAttribute(k, v) { this.attrs[k] = String(v); } getAttribute(k) { return this.attrs[k]; }
  addEventListener(k, f) { this.listeners[k] = f; }
  append(...c) { for (const x of c) this.children.push(typeof x === 'string' ? Object.assign(new El('#text'), { _text: x }) : x); }
  replaceChildren(...c) { this.children = []; this.append(...c); }
  set textContent(v) { this.children = []; this._text = String(v); } get textContent() { return this._text + this.children.map((c) => c.textContent).join(''); }
  all(f, out = []) { for (const c of this.children) { if (f(c)) out.push(c); c.all(f, out); } return out; }
  click() { if (this.tagName === 'a') downloads.push(this.attrs.download); } remove() {} focus() {}
}
const spec = JSON.parse(fs.readFileSync(process.argv[3], 'utf8'));
const byId = { top: new El('header'), tabs: new El('nav'), root: new El('main') }, docL = {}, winL = {}, downloads = [], blobs = [], calls = [], typeCalls = [];
let release = null;
const document = { body: new El('body'), createElement: (t) => new El(t), createElementNS: (n, t) => new El(t), getElementById: (i) => byId[i], addEventListener: (k, f) => { docL[k] = f; } };
const sb = { document, location: { hash: spec.hash || '', protocol: spec.protocol || 'file:', hostname: spec.hostname || '' }, addEventListener: (k, f) => { winL[k] = f; },
  performance: { now: () => 0 }, requestAnimationFrame: () => 0, cancelAnimationFrame() {}, setTimeout() {}, console,
  TextEncoder, Blob: class { constructor(parts) { this.text = parts.join(''); } }, URL: { createObjectURL: (b) => { blobs.push(b.text); return 'blob:x'; }, revokeObjectURL() {} },
  fetch: (url, opts) => { if (url === '/api/types') { if (opts) typeCalls.push({ method: opts.method, body: JSON.parse(opts.body) });
      return Promise.resolve({ ok: !!spec.types && spec.typesOk !== false, json: async () => spec.types }); }
    calls.push({ url, method: opts.method, body: JSON.parse(opts.body) });
    const r = { ok: spec.ok !== false, json: async () => spec.response };
    return spec.pending ? new Promise((res) => { release = () => res(r); }) : Promise.resolve(r); } };
sb.window = sb;                      // like a browser: window is the global object, so BuilderCore lands where the page looks for it
vm.createContext(sb);
vm.runInContext(fs.readFileSync(process.argv[2], 'utf8'), sb);
const root = byId.root, lab = (e) => e.attrs['aria-label'];
const snap = () => ({ hash: sb.location.hash, rootText: root.textContent, buttons: root.all((e) => e.tagName === 'button').map((e) => [e.textContent, !!e.disabled || 'disabled' in e.attrs]) });
(async () => {
  const snaps = [];
  for (const a of spec.actions) {
    if (a.hash !== undefined) { sb.location.hash = a.hash; await winL.hashchange(); }
    if (a.button !== undefined) {
      const el = root.all((e) => e.tagName === 'button' && e.textContent.startsWith(a.button))[0];
      if (!el) throw new Error('no button ' + a.button);
      const p = el.listeners.click && el.listeners.click();
      if (a.nowait) { snaps.push(snap()); if (release) release(); }
      await p;
    }
    if (a.change !== undefined) {
      const el = root.all((e) => (e.tagName === 'input' || e.tagName === 'select') && lab(e) === a.change)[0];
      if (!el) throw new Error('no control ' + a.change);
      await el.listeners.change({ target: a.target });
    }
    if (a.input !== undefined) {
      const el = root.all((e) => e.tagName === 'input' && lab(e) === a.input)[0];
      if (!el) throw new Error('no input ' + a.input);
      await el.listeners.input({ target: { value: a.value } });
    }
    snaps.push(snap());
  }
  console.log(JSON.stringify({ calls, typeCalls, downloads, blobs, snaps }));
})().catch((e) => { console.error(String(e && e.stack || e)); process.exit(1); });
"""  # noqa: E501 (embedded fixture source kept verbatim)


def _page_run(tmp_path, report_path, spec, mutate=None, curves=()):
    B = importlib.import_module("evalkit.tools.build_metrics_page")
    out = tmp_path / f"page{len(list(tmp_path.glob('page*')))}"
    from test_metrics_page import page_js

    (tmp_path / "p.js").write_text(page_js(B.build_page([report_path], out, curves=curves), mutate))
    (tmp_path / "stub2.js").write_text(STUB2)
    (tmp_path / "spec.json").write_text(json.dumps(spec))
    o = subprocess.run(
        ["node", str(tmp_path / "stub2.js"), str(tmp_path / "p.js"), str(tmp_path / "spec.json")],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert o.returncode == 0, o.stderr
    return json.loads(o.stdout)


TRIG = {
    "tau_m": 0.35,
    "k_frames": 5,
    "contact_pairs": [["right_wrist", "right_wrist", False]],
    "success": {"type": "handshake", "dist_m": 0.3, "min_frames": 10},
}


def _with_trigger(d):
    d["tables"][0]["trigger"] = TRIG


@pytest.fixture()
def page_report(tmp_path):
    import test_summary

    p = tmp_path / "rep" / "report.json"
    p.parent.mkdir()
    p.write_text(
        json.dumps(
            [
                test_summary._run("gmr", 0.294, 10.2, 14.3),
                test_summary._run("omni", 0.154, 0.0, 0.0665),
            ]
        )
    )
    return p


LIMIT = [{"button": "Stay within a fixed limit"}, {"input": "Limit in cm", "value": "25"}]
SERVED = {"hash": "#define", "protocol": "http:", "hostname": "127.0.0.1"}


@needs_node
def test_page_sends_only_the_live_fields(tmp_path, page_report):
    res = _page_run(
        tmp_path,
        page_report,
        {
            **SERVED,
            "response": {"error": "stub"},
            "ok": False,
            "actions": [
                {"input": "Frames in a row", "value": "99"},
                *LIMIT,
                {"button": "Apply rule"},
            ],
        },
        _with_trigger,
    )
    assert (
        len(res["calls"]) == 1
        and res["calls"][0]["url"] == "/api/apply"
        and res["calls"][0]["method"] == "POST"
    )
    body = res["calls"][0]["body"]
    assert set(body) == {"clip", "choices"} and body["clip"] == "377"
    assert body["choices"] == {
        "name": "applied_rule",
        "interaction": "handshake",
        "contact_pair": "right_wrist_to_right_wrist",
        "trigger_cm": 35,
        "trigger_min_frames": 5,
        "success": {"cm": 25, "min_frames": 10},
    }  # the frames-in-a-row field (99) is not sent
    txt = res["snaps"][-1]["rootText"]
    assert "Apply failed: stub" in txt and txt.count("preview only: not applied yet") >= 3


@needs_node
def test_page_apply_shows_the_running_state_banner_and_reset(tmp_path, page_report, env):
    npz, root, _ = env
    data = apply_request({"choices": CH, "clip": "377"}, str(npz), None, root, 120, SYN)
    res = _page_run(
        tmp_path,
        page_report,
        {
            **SERVED,
            "response": data,
            "pending": True,
            "actions": [
                *LIMIT,
                {"button": "Apply rule", "nowait": True},
                {"hash": "#viewer"},
                {"button": "Reset to default"},
            ],
        },
        _with_trigger,
    )
    running = next(
        s
        for s in res["snaps"]
        if any("Running report, this can take a minute" in b[0] for b in s["buttons"])
    )
    assert all(
        b[1] for b in running["buttons"] if b[0].startswith("Running report")
    )  # disabled while running
    banner = res["snaps"][-2]["rootText"]
    for s in (
        "Rule applied: ",
        "Results use the current rule format; do not compare with the default run",
        "Applied: body parts",
        "Not applied (preview only): tolerance (strict, standard, "
        "lenient); share of the window; frames-in-a-row field",
        "per-frame view not refreshed for this rule",
    ):
        assert s in banner, s
    assert (
        "Rule applied" not in res["snaps"][-1]["rootText"]
    )  # Reset to default restores the embedded data


@needs_node
def test_page_keeps_the_exported_curves_when_only_the_success_rule_changes(
    tmp_path, page_report, env
):
    import test_metrics_page as TM

    npz, root, _ = env
    data = apply_request({"choices": CH, "clip": "377"}, str(npz), None, root, 120, SYN)
    p, clips = TM._syn_report(tmp_path)
    curves = TM.X.export(
        p,
        out=tmp_path / "site" / "gaps",
        load=TM._loader(clips),
        site=tmp_path / "site",
        echo=lambda s: None,
    )
    res = _page_run(
        tmp_path,
        page_report,
        {
            **SERVED,
            "response": data,
            "actions": [*LIMIT, {"button": "Apply rule"}, {"hash": "#viewer"}],
        },
        _with_trigger,
        curves=[curves],
    )
    txt = res["snaps"][-1]["rootText"]
    assert "Rule applied: " in txt and "per-frame view not refreshed" not in txt
    # body parts changed: the old curves no longer fit, so the note appears
    res = _page_run(
        tmp_path,
        page_report,
        {
            **SERVED,
            "response": data,
            "actions": [
                *LIMIT,
                {"change": "Same body parts on both people", "target": {"checked": False}},
                {"change": "Person B part", "target": {"value": "torso surface"}},
                {"button": "Apply rule"},
                {"hash": "#viewer"},
            ],
        },
        _with_trigger,
        curves=[curves],
    )
    assert (
        res["calls"][0]["body"]["choices"]["contact_pair"] == "wrist_to_partner_torso"
    )  # the body part change IS sent
    assert (
        "Rule applied: " in res["snaps"][-1]["rootText"]
        and "per-frame view not refreshed for this rule" in res["snaps"][-1]["rootText"]
    )


@needs_node
def test_file_mode_downloads_scenario_yaml_and_makes_no_request(tmp_path, page_report):
    res = _page_run(
        tmp_path,
        page_report,
        {
            "hash": "#define",
            "protocol": "file:",
            "actions": [*LIMIT, {"button": "Download scenario.yaml"}],
        },
        _with_trigger,
    )
    assert res["calls"] == [] and res["downloads"] == ["scenario.yaml"] and len(res["blobs"]) == 1
    assert "name: applied_rule" in res["blobs"][0] and "tuned: false" in res["blobs"][0]
    txt = res["snaps"][-1]["rootText"]
    assert "python -m evalkit check-scenarios --scenario scenario.yaml --clips 377" in txt
    assert (
        "python -m evalkit report --clips data/common/377_gmr.npz "
        "data/common/377_omni.npz --scenario scenario.yaml --out "
        "site/applied/<a new folder>" in txt
    )
    assert (
        "scenario.yaml downloaded" in txt
        and "Apply rule" not in txt
        and "Running report" not in txt
    )
