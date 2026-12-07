"""Occlusion augmentation for the sign detector: hide part of each sign behind something, keep its full box.

Real signs in Vietnam are often half hidden by trees, poles, wires, trucks or other signs. What hides them does not
matter for the detector, so each occluder here is generic: a piece of the same picture (so its colours, light and blur
match the scene) or a flat colour, in one of four shapes, covering a random 20-60 % of the sign:

  slab    a block coming in from one side of the sign (a truck, a wall, the edge of a tree)
  bar     a long thin band across the sign, upright or tilted (a pole, a trunk, a branch, a wire bundle)
  blob    a cluster of ellipses around one corner or edge (leaves)
  cutout  a rectangle inside the sign (anything; the classic Cutout augmentation)

The label stays the sign's FULL box: the detector should learn to find the whole sign from the part it can see.
Signs smaller than --min-px are left alone (hiding half of an 8-pixel sign leaves nothing to learn from), and no
sign is covered more than --max-cover. Only the train split is augmented by default; val and test stay as they are so
scores remain honest, and --eval-split also writes an occluded copy of val (val_occluded) to measure robustness.

  python -m edge.signs.occlude build   --data DATASET --out OUT [--copies 1] [--p-image 0.6] [--eval-split]
  python -m edge.signs.occlude preview --images DIR --labels DIR --out MEDIA_DIR --js DATA.js [--variants 3]

DATASET has {train,val,test}/{images,labels} in YOLO format (as the Vietnamese sign set, or edge.signs.train_detector's
work folder). OUT gets the same layout: originals linked, occluded copies added as <name>_occ<k>.jpg with the same
label file, plus occlusion.json (per copy: which signs, shape, fill, coverage).
"""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import cv2
import numpy as np

SHAPES = ("slab", "bar", "blob", "cutout")


def read_boxes(label_file: Path, w: int, h: int) -> list[tuple[int, int, int, int, int]]:
    """YOLO label file -> [(class, x0, y0, x1, y1)] in pixels."""
    out = []
    if not label_file.exists():
        return out
    for line in label_file.read_text().split("\n"):
        p = line.split()
        if len(p) != 5:
            continue
        c, cx, cy, bw, bh = int(p[0]), *map(float, p[1:])
        x0, y0 = int(round((cx - bw / 2) * w)), int(round((cy - bh / 2) * h))
        x1, y1 = int(round((cx + bw / 2) * w)), int(round((cy + bh / 2) * h))
        out.append((c, max(0, x0), max(0, y0), min(w, x1), min(h, y1)))
    return out


def _shape_mask(shape: str, box, target: float, size, rng: random.Random) -> np.ndarray:
    """A 0/1 mask (image size) that covers about `target` of the box and may reach outside it."""
    h, w = size
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    m = np.zeros((h, w), np.uint8)
    if shape == "slab":
        side = rng.choice("lrtb")
        out = rng.uniform(0.2, 1.5)  # how far the occluding object reaches beyond the sign
        if side in "lr":
            d = int(round(target * bw))
            ya, yb = int(y0 - rng.uniform(0, out) * bh), int(y1 + rng.uniform(0, out) * bh)
            xa, xb = (int(x0 - out * bw), x0 + d) if side == "l" else (x1 - d, int(x1 + out * bw))
        else:
            d = int(round(target * bh))
            xa, xb = int(x0 - rng.uniform(0, out) * bw), int(x1 + rng.uniform(0, out) * bw)
            ya, yb = (int(y0 - out * bh), y0 + d) if side == "t" else (y1 - d, int(y1 + out * bh))
        cv2.rectangle(m, (xa, ya), (xb, yb), 1, -1)
    elif shape == "bar":
        thick = max(2, int(round(target * bw)))
        cx = rng.uniform(x0 + thick / 2, x1 - thick / 2) if bw > thick else (x0 + x1) / 2
        cy = (y0 + y1) / 2
        ang = np.deg2rad(rng.uniform(-30, 30) if rng.random() < 0.8 else rng.uniform(60, 120))
        L = max(bw, bh) * rng.uniform(3, 8)
        dx, dy = np.sin(ang) * L / 2, np.cos(ang) * L / 2
        cv2.line(m, (int(cx - dx), int(cy - dy)), (int(cx + dx), int(cy + dy)), 1, thick)
    elif shape == "blob":
        corner = (rng.choice((x0, x1, (x0 + x1) / 2)), rng.choice((y0, y1, (y0 + y1) / 2)))
        for _ in range(14):
            r = max(bw, bh) * rng.uniform(0.15, 0.45)
            c = (int(corner[0] + rng.gauss(0, bw * 0.3)), int(corner[1] + rng.gauss(0, bh * 0.3)))
            cv2.ellipse(m, c, (max(1, int(r)), max(1, int(r * rng.uniform(0.5, 1.0)))), rng.uniform(0, 180), 0, 360, 1, -1)
            if m[y0:y1, x0:x1].mean() >= target:
                break
    else:  # cutout
        area = target * bw * bh
        ar = rng.uniform(0.5, 2.0)
        cw, ch = min(bw, int(round((area * ar) ** 0.5))), min(bh, int(round((area / ar) ** 0.5)))
        xa, ya = rng.randint(x0, max(x0, x1 - cw)), rng.randint(y0, max(y0, y1 - ch))
        cv2.rectangle(m, (xa, ya), (xa + cw, ya + ch), 1, -1)
    return m


def _fill(img: np.ndarray, mask: np.ndarray, boxes, rng: random.Random) -> tuple[np.ndarray, str]:
    """What the occluder looks like: a piece of the same picture away from every sign (70 %), else a flat colour."""
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    ya, yb, xa, xb = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    ph, pw = yb - ya, xb - xa
    # the set's pictures are letterboxed to 640x640: take scene pieces only from the real picture, not the black bars
    rows = np.nonzero(img.mean(axis=(1, 2)) > 12)[0]
    cols = np.nonzero(img.mean(axis=(0, 2)) > 12)[0]
    top, bot = (rows.min(), rows.max() + 1) if len(rows) else (0, h)
    left, right = (cols.min(), cols.max() + 1) if len(cols) else (0, w)
    if rng.random() < 0.7 and ph < bot - top and pw < right - left:
        for _ in range(30):
            sy, sx = rng.randint(top, bot - ph), rng.randint(left, right - pw)
            if all(sx + pw <= b[1] or sx >= b[3] or sy + ph <= b[2] or sy >= b[4] for b in boxes):
                src = np.zeros_like(img)
                src[ya:yb, xa:xb] = img[sy:sy + ph, sx:sx + pw]
                return src, "scene"
    colour = rng.choice([(rng.randint(20, 90), rng.randint(60, 140), rng.randint(20, 80)),   # foliage green (BGR)
                         (rng.randint(30, 80), rng.randint(50, 90), rng.randint(70, 120)),   # bark / mud
                         tuple([rng.randint(40, 200)] * 3)])                                 # grey: pole, wall, truck
    src = np.empty_like(img)
    src[:] = colour
    noise = np.random.default_rng(rng.randint(0, 2**31)).normal(0, 5, img.shape)
    return np.clip(src + noise, 0, 255).astype(np.uint8), "colour"


def occlude(img: np.ndarray, boxes, rng: random.Random, cover=(0.2, 0.6), max_cover=0.7, min_px=10, p_box=0.8,
            shapes=SHAPES) -> tuple[np.ndarray, list[dict]]:
    """Hide part of each large-enough sign. Returns the new picture and one record per sign touched."""
    h, w = img.shape[:2]
    out, info = img.copy(), []
    for i, (c, x0, y0, x1, y1) in enumerate(boxes):
        if min(x1 - x0, y1 - y0) < min_px or rng.random() > p_box:
            continue
        for _ in range(6):
            shape, target = rng.choice(shapes), rng.uniform(*cover)
            m = _shape_mask(shape, (x0, y0, x1, y1), target, (h, w), rng)
            got = float(m[y0:y1, x0:x1].mean())
            if 0.08 <= got <= max_cover:
                break
        else:
            continue
        src, kind = _fill(out, m, boxes, rng)
        soft = cv2.GaussianBlur(m.astype(np.float32), (0, 0), max(0.6, min(x1 - x0, y1 - y0) / 40))[..., None]
        out = (out * (1 - soft) + src * soft).astype(np.uint8)
        info.append(dict(sign=i, cls=c, shape=shape, fill=kind, cover=round(got, 3), box=[x0, y0, x1, y1]))
    return out, info


def build(a) -> None:
    data, out = Path(a.data), Path(a.out)
    rng, report = random.Random(a.seed), {"settings": vars(a) | {"data": str(a.data), "out": str(a.out)}, "copies": []}
    splits = ["train", "val", "test"] + (["val_occluded"] if a.eval_split else [])
    for s in splits:
        src_split = "val" if s == "val_occluded" else s
        (out / s / "images").mkdir(parents=True, exist_ok=True)
        (out / s / "labels").mkdir(parents=True, exist_ok=True)
        imgs = sorted((data / src_split / "images").glob("*.jpg"))
        made = 0
        for p in imgs:
            lab = data / src_split / "labels" / f"{p.stem}.txt"
            if s != "val_occluded":  # originals stay, linked
                for src, dst in ((p, out / s / "images" / p.name), (lab, out / s / "labels" / lab.name)):
                    if src.exists() and not dst.exists():
                        os.symlink(src.resolve(), dst)
            if s not in ("train", "val_occluded") or not lab.exists():
                continue
            n = 1 if s == "val_occluded" else a.copies
            img = None
            for k in range(n):
                if s == "train" and rng.random() > a.p_image:
                    continue
                if img is None:
                    img = cv2.imread(str(p))
                    boxes = read_boxes(lab, img.shape[1], img.shape[0])
                new, info = occlude(img, boxes, rng, (a.cover_min, a.cover_max), a.max_cover, a.min_px, a.p_box)
                if not info:
                    continue
                name = f"{p.stem}_occ{k}" if s == "train" else p.stem
                cv2.imwrite(str(out / s / "images" / f"{name}.jpg"), new, [cv2.IMWRITE_JPEG_QUALITY, 92])
                (out / s / "labels" / f"{name}.txt").write_text(lab.read_text())
                report["copies"].append(dict(split=s, image=name, signs=info))
                made += 1
        print(f"{s}: {len(imgs)} pictures, {made} occluded copies", flush=True)
    (out / "occlusion.json").write_text(json.dumps(report))
    names = data / "data.yaml"
    yaml = (f"path: {out.resolve()}\ntrain: train/images\nval: val/images\ntest: test/images\n"
            + ("" if not names.exists() else "".join(l + "\n" for l in names.read_text().split("\n") if l.startswith(("nc:", "names:")))))
    (out / "data.yaml").write_text(yaml)
    print(f"done: {out}/data.yaml", flush=True)


def preview(a) -> None:
    """Small pictures for the web page: each sample frame, and per variant the occluded frame and a zoom on its signs."""
    rng = random.Random(a.seed)
    media, items = Path(a.out), []
    media.mkdir(parents=True, exist_ok=True)
    classes = {}
    if a.classes and Path(a.classes).exists():
        for line in Path(a.classes).read_text(encoding="utf-8-sig").split("\n")[1:]:
            p = line.split(",")
            if len(p) >= 3:
                classes[int(p[0])] = [p[1], p[2]]
    for p in sorted(Path(a.images).glob("*.jpg")):
        img = cv2.imread(str(p))
        boxes = read_boxes(Path(a.labels) / f"{p.stem}.txt", img.shape[1], img.shape[0])
        big = [b for b in boxes if min(b[3] - b[1], b[4] - b[2]) >= a.min_px]
        if not big:
            continue
        _, x0, y0, x1, y1 = max(big, key=lambda b: (b[3] - b[1]) * (b[4] - b[2]))  # zoom on the largest sign
        s = max(x1 - x0, y1 - y0) * 2.6 + 16
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        zx0, zy0 = int(max(0, cx - s / 2)), int(max(0, cy - s / 2))
        zx1, zy1 = int(min(img.shape[1], cx + s / 2)), int(min(img.shape[0], cy + s / 2))

        def save(pic, tag, draw_boxes):
            full = pic.copy()
            if draw_boxes:
                for b in boxes:
                    cv2.rectangle(full, (b[1], b[2]), (b[3], b[4]), (80, 220, 80), 1)
            cv2.imwrite(str(media / f"{p.stem}_{tag}_full.jpg"), cv2.resize(full, (360, int(360 * pic.shape[0] / pic.shape[1]))), [cv2.IMWRITE_JPEG_QUALITY, 80])
            zoom = cv2.resize(pic[zy0:zy1, zx0:zx1], (192, int(192 * (zy1 - zy0) / max(1, zx1 - zx0))), interpolation=cv2.INTER_CUBIC)
            cv2.imwrite(str(media / f"{p.stem}_{tag}_zoom.jpg"), zoom, [cv2.IMWRITE_JPEG_QUALITY, 85])

        save(img, "orig", True)
        variants = []
        for k in range(a.variants):
            new, info = occlude(img, boxes, rng, (a.cover_min, a.cover_max), a.max_cover, a.min_px, 1.0)
            save(new, f"v{k}", False)
            variants.append([dict(shape=i["shape"], fill=i["fill"], cover=i["cover"]) for i in info])
        items.append(dict(name=p.stem, signs=[dict(cls=b[0], name=classes.get(b[0], [str(b[0])] * 2), px=[b[3] - b[1], b[4] - b[2]],
                                                   small=min(b[3] - b[1], b[4] - b[2]) < a.min_px) for b in boxes],
                          variants=variants))
    Path(a.js).write_text("// Sign occlusion previews (edge/signs/occlude.py preview). Generated.\nwindow.SIGN_OCCLUSION = "
                          + json.dumps(dict(min_px=a.min_px, cover=[a.cover_min, a.cover_max], max_cover=a.max_cover, items=items),
                                       ensure_ascii=False, separators=(",", ":")) + ";\n")
    print(len(items), "pictures with a sign of at least", a.min_px, "px")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("build", "preview"):
        p = sub.add_parser(name)
        p.add_argument("--cover-min", type=float, default=0.2); p.add_argument("--cover-max", type=float, default=0.6)
        p.add_argument("--max-cover", type=float, default=0.7); p.add_argument("--min-px", type=int, default=10)
        p.add_argument("--seed", type=int, default=0)
    b = sub.choices["build"]
    b.add_argument("--data", required=True); b.add_argument("--out", required=True)
    b.add_argument("--copies", type=int, default=1, help="occluded copies per training picture")
    b.add_argument("--p-image", type=float, default=0.6, help="chance that a training picture gets each copy")
    b.add_argument("--p-box", type=float, default=0.8, help="chance that each large-enough sign is occluded")
    b.add_argument("--eval-split", action="store_true", help="also write val_occluded: every val picture occluded once")
    v = sub.choices["preview"]
    v.add_argument("--images", required=True); v.add_argument("--labels", required=True)
    v.add_argument("--out", required=True); v.add_argument("--js", required=True)
    v.add_argument("--variants", type=int, default=3); v.add_argument("--classes", default="")
    a = ap.parse_args()
    {"build": build, "preview": preview}[a.cmd](a)


if __name__ == "__main__":
    main()
