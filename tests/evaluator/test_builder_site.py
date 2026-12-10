import json

from evaluator_paths import PKG as ROOT_PKG

from evalkit.builder_site import WEB_FILES, write_builder_files
from evalkit.io import save_npz
from evalkit.synthetic import make_clip


def test_builder_files_are_written_with_spec_and_human_presets(tmp_path):
    save_npz(
        make_clip(clip_id="377", method="omni", T=120, contact_frames=(40, 80)),
        tmp_path / "377_omni.npz",
    )
    msgs, out = [], tmp_path / "site"
    names = write_builder_files(out, str(tmp_path), echo=msgs.append)
    assert set(names) == {*WEB_FILES, "builder_spec.js", "builder_presets.js"} and all(
        (out / n).is_file() for n in names
    )
    spec = json.loads(
        (out / "builder_spec.js").read_text().removeprefix("window.BUILDER_SPEC = ").rstrip(";\n")
    )
    assert set(spec["interactions"]) == {"hug", "handshake", "reach", "dance", "custom"}
    pre = json.loads(
        (out / "builder_presets.js")
        .read_text()
        .removeprefix("window.BUILDER_PRESETS = ")
        .rstrip(";\n")
    )
    assert (
        set(pre) == {"handshake"}
        and pre["handshake"]["windows"][0]["start"] == 40
        and pre["handshake"]["success"]["success"] is True
    )
    assert any(
        "1137_omni.npz not found" in m for m in msgs
    )  # missing clips are reported, not invented
    assert "HUMAN reference" in pre["handshake"]["source"]


def test_page_reads_only_the_shared_files():
    html = (ROOT_PKG / "web" / "builder.html").read_text()
    for f in ("builder_spec.js", "builder_presets.js", "builder_core.js"):
        assert f'src="{f}"' in html
    assert (
        "NOT CONNECTED" in html
        and "PLUG-IN POINT" in html
        and "fetch(" in html
        and "http://" not in html.replace("http://127.0.0.1", "")
    )
