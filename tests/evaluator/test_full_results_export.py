"""Full results (report.json) on the evaluator's own pages, which have no per-evaluation identities
(no DATA.evaluations): the page exports the embedded records of each chosen viewer's clip and
method, exactly as embedded and each once, through its own Export panel and Download button.

Covered: a page of Brian's build (demo.js with physics runs) where only physics viewers are
chosen, and a page with one method on two clips (handshake clip 377, hug clip 1137) chosen on two
viewers. A chosen viewer whose clip and method have no records is named in the export's message,
never left out silently. Records are the made-up ones of test_summary; physics blocks are real
ones computed by evalkit.ib_physics (test_physics_export_page)."""

import base64
import copy
import json
import subprocess

import test_physics_export_page
import test_summary
from test_metrics_page import needs_node, page_js
from test_physics_export_page import demo

from evalkit.tools import build_demo as BD
from evalkit.tools import build_metrics_page as B

# The page under node with the same DOM stand-in as test_apply.STUB2, plus `eval` actions and
# downloads kept with their names and bytes (base64).
STUB = r"""
const fs = require('fs'), vm = require('vm');
class El {
  constructor(tag) { this.tagName = tag; this.children = []; this.attrs = {}; this.className = ''; this._text = ''; this.style = { setProperty() {} }; this.listeners = {}; this.disabled = false; this.hidden = false; this.value = ''; }
  setAttribute(k, v) { this.attrs[k] = String(v); } getAttribute(k) { return this.attrs[k]; }
  addEventListener(k, f) { this.listeners[k] = f; }
  append(...c) { for (const x of c) this.children.push(typeof x === 'string' ? Object.assign(new El('#text'), { _text: x }) : x); }
  prepend(...c) { this.append(...c); } replaceWith() {}
  replaceChildren(...c) { this.children = []; this.append(...c); }
  set textContent(v) { this.children = []; this._text = String(v); } get textContent() { return this._text + this.children.map((c) => c.textContent).join(''); }
  all(f, out = []) { for (const c of this.children) { if (f(c)) out.push(c); c.all(f, out); } return out; }
  click() { if (this.tagName === 'a') downloads.push({ name: this.attrs.download, data: blobs[this.attrs.href] }); } remove() {} focus() {}
}
const spec = JSON.parse(fs.readFileSync(process.argv[3], 'utf8'));
const byId = { top: new El('header'), tabs: new El('nav'), root: new El('main') }, winL = {}, downloads = [], blobs = {};
let blobId = 0;
const document = { body: new El('body'), createElement: (t) => new El(t), createElementNS: (n, t) => new El(t), getElementById: (i) => byId[i], addEventListener() {} };
const sb = { document, location: { hash: '', protocol: 'file:', hostname: '' }, addEventListener: (k, f) => { winL[k] = f; },
  performance: { now: () => 0 }, requestAnimationFrame: () => 0, cancelAnimationFrame() {}, setTimeout() {}, clearTimeout() {}, console, TextEncoder, URLSearchParams,
  Image: class { set src(v) { this._src = v; } get src() { return this._src; } },
  Blob: class { constructor(parts) { this.parts = parts; } },
  URL: { createObjectURL: (b) => { const k = 'blob:' + (blobId++); blobs[k] = Buffer.concat(b.parts.map((p) => Buffer.from(p))).toString('base64'); return k; }, revokeObjectURL() {} },
  fetch: () => Promise.reject(new Error('no server')) };
sb.window = sb;
vm.createContext(sb);
vm.runInContext(fs.readFileSync(process.argv[2], 'utf8'), sb);
const root = byId.root, lab = (e) => e.attrs['aria-label'];
(async () => {
  const snaps = [];
  for (const a of spec.actions) {
    if (a.hash !== undefined) { sb.location.hash = a.hash; await winL.hashchange(); }
    if (a.eval !== undefined) { snaps.push({ eval: vm.runInContext(a.eval, sb) }); continue; }
    if (a.button !== undefined) { const el = root.all((e) => e.tagName === 'button' && e.textContent.startsWith(a.button))[0]; if (!el) throw new Error('no button ' + a.button); await el.listeners.click(); }
    if (a.change !== undefined) { const el = root.all((e) => (e.tagName === 'input' || e.tagName === 'select') && lab(e) === a.change)[0]; if (!el) throw new Error('no control ' + a.change); await el.listeners.change({ target: a.target }); }
    snaps.push({ text: root.textContent });
  }
  console.log(JSON.stringify({ snaps, downloads }));
})().catch((e) => { console.error(String(e && e.stack || e)); process.exit(1); });
"""  # noqa: E501 (embedded JavaScript kept on long lines)

# the real physics blocks of test_physics_export_page (its module fixture, used here too)
blocks = test_physics_export_page.blocks

# Results tab, Export, Full results (report.json) only, Download.
FULL_ONLY = [
    {"hash": "#results"},
    {"button": "Export"},
    {"change": "Metrics summary (CSV)", "target": {"checked": False}},
    {"change": "Full results (report.json)", "target": {"checked": True}},
    {"button": "Download"},
]
STATUS = "(() => (document.getElementById('root').all((e) => e.attrs.role === 'status')[0] || { textContent: '' }).textContent)()"  # noqa: E501
NO_PHYSICS_CSV = [{"change": "Physics results (CSV)", "target": {"checked": False}}]
GMR, OMNI = ("gmr", 0.294, 10.2, 14.3), ("omni", 0.154, 0.0, 0.0665)
# viewer 2: GMR on handshake clip 377; viewer 3: GMR on hug clip 1137 (and %s: more viewers)
TILES = """(() => { const r = vw(), base = r.tiles[1], hug = DATA.library.types.find((t) => t.id === 'hug');
  r.tiles = [r.tiles[0], { ...base, method: 'gmr' }, { ...base, type: hug.id, clip: '1137', method: 'gmr' }%s];
  r.count = r.tiles.length; render(); return JSON.stringify(r.tiles.map((t) => [t.kind, t.clip, t.method])); })()"""  # noqa: E501


def _page(tmp_path, records, dem=None):
    out = tmp_path / f"page{len(list(tmp_path.glob('page*')))}"
    report = tmp_path / f"reports of {out.name}" / "report.json"
    report.parent.mkdir()
    report.write_text(json.dumps(records))
    index = B.build_page([report], out)
    if dem is not None:
        BD.finish(out, dem)
    (tmp_path / "p.js").write_text(page_js(index))
    assert "evaluations" not in (out / "data.js").read_text()  # the evaluator's own page
    return tmp_path / "p.js"


def _run(tmp_path, page, actions):
    (tmp_path / "stub.js").write_text(STUB)
    (tmp_path / "spec.json").write_text(json.dumps({"actions": actions}))
    done = subprocess.run(
        ["node", str(tmp_path / "stub.js"), str(page), str(tmp_path / "spec.json")],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def _full(run):
    (download,) = run["downloads"]
    assert download["name"].endswith("_report.json"), download["name"]
    return json.loads(base64.b64decode(download["data"]))


def _clip(records, clip, scenario):
    out = copy.deepcopy(records)
    for record in out:
        record["clip_id"] = clip
        record["result"]["meta"].update(clip_id=clip, scenario=scenario)
    return out


@needs_node
def test_physics_viewers_only_export_their_clip_and_methods_records(tmp_path, blocks):
    """Brian's build, only the physics viewers PD and YAHMP of GMR (one column): the file holds
    the GMR records of clip 377 exactly as embedded, once for both viewers, and nothing of
    OmniRetarget; no record gains the results page's exported_from."""
    records = [test_summary._run(*GMR), test_summary._run(*OMNI)]
    page = _page(tmp_path, records, demo(blocks, ["gmr:pd", "gmr:yahmp"]))
    run = _run(tmp_path, page, FULL_ONLY[:3] + NO_PHYSICS_CSV + FULL_ONLY[3:] + [{"eval": STATUS}])
    exported = _full(run)
    assert exported == [records[0]]
    assert run["snaps"][-1]["eval"] == "Downloaded interactionbench_handshake_377_report.json."


@needs_node
def test_one_method_on_two_clips_exports_both_clips_records(tmp_path):
    """The evaluator's page (no demo build) with GMR on handshake clip 377 (viewer 2) and on hug
    clip 1137 (viewer 3): the file holds both clips' GMR records exactly as embedded, and nothing
    of OmniRetarget. A viewer on a method the clip has no records of is named in the message."""
    runs = [test_summary._run(*GMR), test_summary._run(*OMNI)]
    records = runs + _clip(runs, "1137", "hug")
    page = _page(tmp_path, records)
    one = _run(tmp_path, page, [{"eval": TILES % ""}, *FULL_ONLY, {"eval": STATUS}])
    chosen = json.loads(one["snaps"][0]["eval"])[1:]
    assert chosen == [["robot", "377", "gmr"], ["robot", "1137", "gmr"]]
    assert _full(one) == [records[0], records[2]]
    assert one["snaps"][-1]["eval"] == "Downloaded interactionbench_handshake_377_report.json."
    # a fourth viewer on a method with no records of clip 1137: named, the rest still exported
    extra = ", { ...base, type: hug.id, clip: '1137', method: 'nobody' }"
    two = _run(tmp_path, page, [{"eval": TILES % extra}, *FULL_ONLY, {"eval": STATUS}])
    assert _full(two) == [records[0], records[2]]
    message = two["snaps"][-1]["eval"]
    assert message.startswith("Downloaded interactionbench_handshake_377_report.json. Viewer 4 (")
    assert "clip 1137" in message and "no report records are on this page" in message
    assert "Viewer 2" not in message and "Viewer 3" not in message
