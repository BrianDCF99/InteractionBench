"""Join the unified renders into one labelled composite per example.

Reads  : $RU/<clip>/<name>/video.mp4   with name in gmr_kin, omni_kin, gmr_pd, omni_pd
Writes : $OUT/<example>.mp4 (2x2 for hug and handshake, side by side for dance)
Labels : drawn as PNGs with PIL and overlaid, so ffmpeg needs no font or drawtext.
Run:  python -m evalkit.tools.make_composites2 --renders RU --out OUT [--composite
NAME=CLIP:COLUMNS:panel,panel...]
       (RU / OUT may also come from the environment variables of the same names; nothing is assumed
       about a home folder;
       without --composite the three examples of the demo dataset below are made)
Reads videos only. Never touches npz or pkl.
A composite asked for with --composite must be made: a missing panel video, an impossible layout or
an ffmpeg failure is an error (exit status 1), and a composite counts as made only when its file
exists and is an MP4 file. The demo batch (no --composite) keeps its behaviour: missing examples
are skipped with a note.
"""

import datetime
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

RU = (
    Path(os.environ["RU"]) if os.environ.get("RU") else None
)  # --renders overrides; one of the two is required
OUT = (
    Path(os.environ["OUT"]) if os.environ.get("OUT") else None
)  # --out overrides; one of the two is required
try:
    import imageio_ffmpeg

    _DEFAULT_FF = imageio_ffmpeg.get_ffmpeg_exe()
except Exception:
    _DEFAULT_FF = "ffmpeg"
FF = os.environ.get("FFMPEG", _DEFAULT_FF)
W, H = 640, 360
ORANGE, BLUE = (224, 123, 84), (91, 141, 184)

LABELS = {
    "gmr_kin": ("GMR  |  kinematic", ORANGE),
    "omni_kin": ("OmniRetarget  |  kinematic", BLUE),
    "gmr_pd": ("GMR  |  PD (root pinned)", ORANGE),
    "omni_pd": ("OmniRetarget  |  PD (root pinned)", BLUE),
}


def load_font(size):
    cands = []
    try:
        import matplotlib

        cands.append(Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans-Bold.ttf")
    except Exception:
        pass
    cands += [
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
        Path("/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf"),
    ]
    for p in cands:
        if p.exists():
            return ImageFont.truetype(str(p), size)
    try:
        return ImageFont.load_default(size)  # Pillow >= 10.1
    except TypeError:
        return ImageFont.load_default()


def label_png(path, text, color):
    font = load_font(22)
    probe = ImageDraw.Draw(Image.new("RGB", (10, 10)))
    box = probe.textbbox((0, 0), text, font=font)
    tw, th = box[2] - box[0], box[3] - box[1]
    img = Image.new("RGBA", (tw + 24, th + 18), color + (235,))
    ImageDraw.Draw(img).text((12, 7 - box[1]), text, font=font, fill=(255, 255, 255, 255))
    img.save(path)


def write_sidecar(out, clip, names, paths, cols):
    """<name>.panels.json: which panels the composite holds, so page captions are derived from
    data, not typed."""
    panels = []
    for n, p in zip(names, paths, strict=False):
        method, _, stage = n.rpartition("_")
        panels.append(
            {
                "name": n,
                "method": method,
                "stage": "pd_pinned_root" if stage == "pd" else "kinematic",
                "label": LABELS.get(n, (n,))[0],
                "source": str(p),
                "source_mtime": datetime.datetime.fromtimestamp(p.stat().st_mtime).isoformat(
                    timespec="seconds"
                ),
            }
        )
    side = {
        "clip": clip,
        "file": out.name,
        "columns": cols,
        "n_panels": len(panels),
        "panels": panels,
    }
    out.with_suffix(".panels.json").write_text(json.dumps(side, indent=1))


def layout_for(n_in, cols):
    """The xstack layout of `n_in` panels in `cols` columns (row by row), and whether empty cells
    need a fill. The demo's layouts are kept exactly: 2x2 and two side by side."""
    if cols == 2 and n_in == 4:
        return "0_0|w0_0|0_h0|w0_h0", False
    if n_in == 2 and cols >= 2:
        return "0_0|w0_0", False
    rows = math.ceil(n_in / cols)
    cells = "|".join(f"{(i % cols) * W}_{(i // cols) * H}" for i in range(n_in))
    return cells, rows * cols != n_in


def is_mp4(path) -> bool:
    """`path` is a non-empty file that starts with an MP4 `ftyp` box."""
    try:
        with open(path, "rb") as f:
            head = f.read(12)
    except OSError:
        return False
    return len(head) == 12 and head[4:8] == b"ftyp"


def composite(out, clip, names, cols, renders=None, strict=False):
    """Make one composite; True when its MP4 file was written. With `strict` (a composite the user
    asked for) every reason it was not made goes to stderr; otherwise a missing panel is a SKIP."""
    renders = Path(renders) if renders is not None else RU
    paths = [renders / clip / n / "video.mp4" for n in names]
    missing = [p for p in paths if not p.is_file()]
    if missing:
        if strict:
            print(f"ERROR {out.name}: missing {', '.join(map(str, missing))}", file=sys.stderr)
        else:
            print(f"SKIP {out.name}: missing {missing[0]}")
        return False
    n_in = len(names)
    with tempfile.TemporaryDirectory(prefix="composite-labels-") as folder:
        tmp = Path(folder)
        pngs = []
        for n in names:
            p = tmp / f"{n}.png"
            label_png(p, *LABELS.get(n, (n.replace("_", "  |  "), (110, 110, 110))))
            pngs.append(p)
        # Python callers may provide a launcher prefix, e.g. [python, wrapper.py].
        # Executable paths from FFMPEG retain their existing single-argument meaning.
        prefix = list(FF) if isinstance(FF, (list, tuple)) else [FF]
        cmd = [*prefix, "-y", "-loglevel", "error"]
        for p in paths:
            cmd += ["-i", str(p)]
        for p in pngs:
            cmd += ["-i", str(p)]
        parts, tags = [], []
        for i in range(n_in):
            parts.append(f"[{i}:v]fps=30,scale={W}:{H},setsar=1[s{i}]")
            parts.append(f"[s{i}][{n_in + i}:v]overlay=10:10[v{i}]")
            tags.append(f"[v{i}]")
        if n_in == 1:
            stacked = "[v0]"
        else:
            layout, fill = layout_for(n_in, cols)
            parts.append(
                f"{''.join(tags)}xstack=inputs={n_in}:layout={layout}:shortest=1"
                + (":fill=black" if fill else "")
                + "[v]"
            )
            stacked = "[v]"
        out.unlink(missing_ok=True)
        cmd += [
            "-filter_complex",
            ";".join(parts),
            "-map",
            stacked,
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "23",
            "-movflags",
            "+faststart",
            str(out),
        ]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True)
        except OSError as error:
            r = subprocess.CompletedProcess(cmd, 127, "", f"cannot run ffmpeg {FF}: {error}")
    if r.returncode != 0 or not is_mp4(out):
        why = r.stderr[-600:] if r.returncode != 0 else "ffmpeg wrote no MP4 file"
        print(f"FAILED {out.name}\n{why}", file=sys.stderr if strict else sys.stdout)
        return False
    print(f"wrote {out}")
    write_sidecar(out, clip, names, paths, cols)
    return True


# The demo dataset's composites (its declared clip ids); --composite replaces the list for other
# data.
EXAMPLES = (
    ("hug_1137_all4.mp4", "1137", ("gmr_kin", "omni_kin", "gmr_pd", "omni_pd"), 2),
    ("handshake_377_all4.mp4", "377", ("gmr_kin", "omni_kin", "gmr_pd", "omni_pd"), 2),
    ("dance_2367_kinematic.mp4", "2367", ("gmr_kin", "omni_kin"), 2),
)


# A file or folder name: the output name, the clip and each panel name become path parts.
_PART = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
MAX_PANELS = 16


def parse_composite(item):
    """NAME=CLIP:COLUMNS:panel,panel -> (file name, clip, panels, columns). Every name must be one
    plain path part, COLUMNS between 1 and the panel count, at most 16 panels."""
    name, sep, rest = item.partition("=")
    parts = rest.split(":")
    usage = f"--composite needs NAME=CLIP:COLUMNS:panel,panel..., got {item!r}"
    if not sep or not name or len(parts) != 3 or not parts[1].isdigit() or not parts[2]:
        raise SystemExit(usage)
    panels = tuple(parts[2].split(","))
    names = [name, parts[0], *panels]
    if not all(_PART.fullmatch(n) and ".." not in n for n in names):
        raise SystemExit(f"{usage}: names must be plain file names (letters, digits, _ . -)")
    cols = int(parts[1])
    if len(panels) > MAX_PANELS or not 1 <= cols <= len(panels):
        raise SystemExit(
            f"{usage}: COLUMNS must be 1..{len(panels)} and panels at most {MAX_PANELS}"
        )
    if len(set(panels)) != len(panels):
        raise SystemExit(f"{usage}: a panel is listed twice")
    return (name if name.endswith(".mp4") else name + ".mp4", parts[0], panels, cols)


def main(argv=None):
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--renders", help="folder with <clip>/<name>/video.mp4 (default: $RU)")
    ap.add_argument("--out", help="output folder (default: $OUT)")
    ap.add_argument(
        "--composite",
        action="append",
        default=[],
        metavar="NAME=CLIP:COLUMNS:panel,panel",
        help="repeatable; default: the demo examples",
    )
    a = ap.parse_args(argv)
    renders = Path(a.renders) if a.renders else RU
    out_dir = Path(a.out) if a.out else OUT
    if renders is None or out_dir is None:
        raise SystemExit("give --renders and --out (or the RU and OUT environment variables)")
    requested = [parse_composite(c) for c in a.composite]
    out_dir.mkdir(parents=True, exist_ok=True)
    failed = []
    for name, clip, names, cols in requested or EXAMPLES:
        made = composite(out_dir / name, clip, list(names), cols, renders, strict=bool(requested))
        if not made:
            failed.append(name)
    for f in sorted(out_dir.glob("*.mp4")):
        print(f"{f.name}  {f.stat().st_size} bytes")
    if requested and failed:
        print(f"not made: {', '.join(failed)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
