"""Synthetic speed-limit crops for the reader (runs in Docker: numpy, OpenCV, Pillow).

The real set has only a handful of physical signs for most values (70, 90, 100, 110: 4-5 videos each), so the
reader learns those signs rather than the digits. These renders add digit variety: Vietnamese P.127 (white disk,
red ring, black condensed digits) for every value in labels.LIMITS, and DP.134 end-of-limit (white disk, thin dark
ring, grey number, black diagonal bands). Each is warped (scale, rotation, perspective), lit, pasted on a random
background patch of the training frames, and often shrunk to 10-30 px and back (far signs). Same 56x56 format and
1.35 x box scale as prepare.py, written to <prepared>/crops_synth.npz.

  python -m edge.signs.synth --prepared /data/signs/prepared --data /data/signs/vn/dataset --per-class 500
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from edge.signs.labels import LIMITS, prepared_index

# prohibition signs rendered by default: only the two with too few real training crops (VN set: odd 4, even 45 in
# the training blocks). P.130 / P.131a have 657 / 412 real training crops and need no renders.
SYNTH_PROHIBITIONS = ("no_park_odd", "no_park_even")
from edge.signs.prepare import CROP, SCALE


def font_paths() -> list[str]:
    import matplotlib

    d = Path(matplotlib.__file__).parent / "mpl-data/fonts/ttf"
    return [str(d / f) for f in ("DejaVuSans-Bold.ttf", "DejaVuSansMono-Bold.ttf", "DejaVuSans.ttf")]


def render(value: int, end: bool, rng: np.random.Generator, fonts: list[str]) -> np.ndarray:
    """RGBA 200x200 sign."""
    s = 200
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    white = tuple(int(v) for v in rng.integers(215, 256, 3))
    if end:
        d.ellipse([2, 2, s - 3, s - 3], fill=(*white, 255), outline=(60, 60, 60, 255), width=int(rng.integers(3, 8)))
    else:
        red = (int(rng.integers(170, 235)), int(rng.integers(0, 50)), int(rng.integers(0, 60)), 255)
        d.ellipse([2, 2, s - 3, s - 3], fill=red)
        ring = int(s * rng.uniform(0.09, 0.14))
        d.ellipse([2 + ring, 2 + ring, s - 3 - ring, s - 3 - ring], fill=(*white, 255))
    text = str(value)
    f = ImageFont.truetype(fonts[int(rng.integers(len(fonts)))], int(s * rng.uniform(0.42, 0.52)))
    box = d.textbbox((0, 0), text, font=f)
    tw, th = box[2] - box[0], box[3] - box[1]
    timg = Image.new("L", (tw + 4, th + 4), 0)
    ImageDraw.Draw(timg).text((2 - box[0], 2 - box[1]), text, font=f, fill=255)
    squeeze = rng.uniform(0.55, 0.8) if len(text) == 3 else rng.uniform(0.7, 0.95)  # condensed digits
    max_w = s * (0.62 if not end else 0.6)
    nw = int(min(tw * squeeze, max_w))
    nh = int(th * rng.uniform(0.95, 1.1))
    timg = timg.resize((max(nw, 4), max(nh, 4)))
    ink = (int(rng.integers(0, 50)),) * 3 if not end else (int(rng.integers(90, 150)),) * 3
    layer = Image.new("RGBA", timg.size, (*ink, 255))
    img.paste(layer, ((s - timg.width) // 2, (s - timg.height) // 2), timg)
    if end:
        dd = ImageDraw.Draw(img)
        for k in range(int(rng.integers(3, 6))):
            o = (k - 2) * 12
            dd.line([(s * 0.82 + o, s * 0.18 + o), (s * 0.18 + o, s * 0.82 + o)], fill=(20, 20, 20, 255), width=5)
        mask = Image.new("L", (s, s), 0)
        ImageDraw.Draw(mask).ellipse([2, 2, s - 3, s - 3], fill=255)
        img.putalpha(mask)
    return np.asarray(img)


def render_prohibition(name: str, rng: np.random.Generator) -> np.ndarray:
    """RGBA 200x200 blue disc with red ring (P.130 red cross, P.131a one red diagonal, P.131b one white bar + diagonal,
    P.131c two white bars + diagonal). Shapes follow the real crops of the VN set; nothing is invented about labels."""
    s = 200
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    red = (int(rng.integers(180, 240)), int(rng.integers(0, 50)), int(rng.integers(0, 60)), 255)
    blue = (int(rng.integers(0, 45)), int(rng.integers(60, 130)), int(rng.integers(180, 245)), 255)
    d.ellipse([2, 2, s - 3, s - 3], fill=red)
    ring = int(s * rng.uniform(0.09, 0.15))
    d.ellipse([2 + ring, 2 + ring, s - 3 - ring, s - 3 - ring], fill=blue)
    lo, hi = s * 0.2, s * 0.8
    w = int(s * rng.uniform(0.07, 0.11))
    if name in ("no_park_odd", "no_park_even"):
        white = tuple(int(v) for v in rng.integers(215, 256, 3))
        bw = int(s * rng.uniform(0.07, 0.1))
        xs = [s / 2] if name == "no_park_odd" else [s / 2 - s * 0.1, s / 2 + s * 0.1]
        for x in xs:
            d.rectangle([x - bw / 2, s * 0.27, x + bw / 2, s * 0.73], fill=(*white, 255))
    if name == "no_stop_no_park":
        d.line([(lo, lo), (hi, hi)], fill=red, width=w)
        d.line([(hi, lo), (lo, hi)], fill=red, width=w)
    else:
        d.line([(lo + 8, lo + 8), (hi - 8, hi - 8)], fill=red, width=w)
    mask = Image.new("L", (s, s), 0)
    ImageDraw.Draw(mask).ellipse([2, 2, s - 3, s - 3], fill=255)
    img.putalpha(mask)
    return np.asarray(img)


def compose(sign: np.ndarray, bg: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Sign (RGBA) warped onto a CROP x CROP background so its diameter is CROP / SCALE."""
    diam = CROP / SCALE * rng.uniform(0.92, 1.05)
    src = np.float32([[0, 0], [199, 0], [199, 199], [0, 199]])
    c = CROP / 2 + rng.uniform(-2, 2, 2)
    half = diam / 2
    ang = np.radians(rng.uniform(-8, 8))
    squash = rng.uniform(0.8, 1.0)  # seen from the side
    pts = np.array([[-half * squash, -half], [half * squash, -half], [half * squash, half], [-half * squash, half]])
    pts = pts + rng.uniform(-0.06, 0.06, pts.shape) * diam
    rot = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    dst = np.float32(pts @ rot.T + c)
    m = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(sign, m, (CROP, CROP), flags=cv2.INTER_AREA)
    alpha = warped[..., 3:4].astype(np.float32) / 255
    rgb = warped[..., :3].astype(np.float32) * rng.uniform(0.45, 1.1) + rng.uniform(-25, 25)
    out = bg.astype(np.float32) * (1 - alpha) + rgb * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def backgrounds(data: Path, images: list[str], n: int, rng: np.random.Generator) -> list[np.ndarray]:
    out = []
    for rel in rng.choice(images, size=min(n, len(images)), replace=False):
        img = cv2.cvtColor(cv2.imread(str(data / rel)), cv2.COLOR_BGR2RGB)
        rows = np.flatnonzero(img.mean(axis=(1, 2)) > 8)
        if len(rows) < 60:
            continue
        for _ in range(4):
            side = int(rng.integers(20, 80))
            y = int(rng.integers(rows[0], max(rows[0] + 1, rows[-1] - side)))
            x = int(rng.integers(0, img.shape[1] - side))
            out.append(cv2.resize(img[y : y + side, x : x + side], (CROP, CROP)))
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepared", type=Path, default=Path("/data/signs/prepared"))
    ap.add_argument("--data", type=Path, default=Path("/data/signs/vn/dataset"))
    ap.add_argument("--per-class", type=int, default=500)
    a = ap.parse_args(argv)
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")
    rng = np.random.default_rng(1)
    fonts = font_paths()
    train_images = json.loads((a.prepared / "split.json").read_text())["images"]["train"]
    bgs = backgrounds(a.data, train_images, 600, rng)
    xs, ys = [], []
    for name, value, end in [(str(v), v, False) for v in LIMITS] + [("end", 0, True)]:
        for _ in range(a.per_class):
            v = value if not end else int(rng.choice([40, 50, 60, 70, 80]))
            crop = compose(render(v, end, rng, fonts), bgs[int(rng.integers(len(bgs)))], rng)
            xs.append(crop)
            ys.append(prepared_index(name))
    for name in SYNTH_PROHIBITIONS:  # appended after the speed renders, whose random stream is unchanged
        for _ in range(a.per_class):
            xs.append(compose(render_prohibition(name, rng), bgs[int(rng.integers(len(bgs)))], rng))
            ys.append(prepared_index(name))
    np.savez_compressed(a.prepared / "crops_synth.npz", x=np.stack(xs), y=np.array(ys, np.int64))
    sheet = np.concatenate([np.concatenate(xs[i * a.per_class : i * a.per_class + 8], 1)
                            for i in range(len(ys) // a.per_class)], 0)
    cv2.imwrite(str(a.prepared / "synth_sheet.jpg"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
    print(json.dumps({"synthetic_crops": len(ys)}))


if __name__ == "__main__":
    main()
