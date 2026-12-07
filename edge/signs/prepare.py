"""Reader training crops from the Vietnamese sign set, with a split by source video (runs in Docker: numpy, OpenCV).

Data: star092304/Traffic-sign-detection-VietNam on Hugging Face (10,157 dashcam frames letterboxed to 640x640,
82 sign classes, YOLO boxes). Its own train/val/test split is random over consecutive frames of the same videos
(image 0010 is train, 0011 test, 0012 train: nearly the same picture), so scores on it would be inflated. Images are
numbered in recording order, so here they are pooled and split by blocks of 50 consecutive numbers, stratified by
the block's rarest speed sign (the rare limits sit in only 4-5 blocks): per class, its blocks in order go
train, test, train, val, ...; blocks with no speed sign follow the same pattern. Train and val images within
`GUARD` numbers of a test block are dropped, so the frames just before and after a test block are not trained on.

Crops: every speed-limit and end-of-limit box; other signs sampled (about 2 per speed crop); one background box per
image (no overlap with any sign). Square, 1.35 x the box's longer side, resized to 56x56 (training takes a random
48x48 inside, evaluation the centre). Written to <out>/crops_{train,val,test}.npz and <out>/split.json.

  python -m edge.signs.prepare --data /data/signs/vn/dataset --out /data/signs/prepared
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np

from edge.signs.labels import PREPARED_CLASSES as CLASSES, VN_NOT_SIGNS, VN_SPEED_CLASS_IDS, prepared_index, vn_reader_class

CROP = 56
SCALE = 1.35


BLOCK = 50
GUARD = 10


def assign_blocks(block_classes: dict[int, set[str]], counts: dict[str, int]) -> dict[int, str]:
    """block -> train/val/test/guard. block_classes: the speed classes seen in each block."""
    key = {b: min(cs, key=lambda c: counts[c]) if cs else "" for b, cs in block_classes.items()}
    out: dict[int, str] = {}
    for cls in sorted(set(key.values())):
        for i, b in enumerate(sorted(b for b in key if key[b] == cls)):
            out[b] = ("train", "test", "train", "val")[i % 4]
    return out


def split_of(number: int, blocks: dict[int, str]) -> str:
    s = blocks[number // BLOCK]
    if s != "test" and any(blocks.get((number + d) // BLOCK) == "test" for d in (-GUARD, GUARD)):
        return "guard"
    return s


def square_crop(img: np.ndarray, x1: float, y1: float, x2: float, y2: float, size: int = CROP,
                scale: float = SCALE) -> np.ndarray:
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    side = max(x2 - x1, y2 - y1, 4) * scale
    m = np.float32([[size / side, 0, size / 2 - cx * size / side], [0, size / side, size / 2 - cy * size / side]])
    return cv2.warpAffine(img, m, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def read_labels(path: Path, w: int, h: int) -> list[tuple[int, float, float, float, float]]:
    out = []
    if not path.exists():
        return out
    for line in path.read_text().split("\n"):
        p = line.split()
        if len(p) != 5:
            continue
        c, cx, cy, bw, bh = int(p[0]), *map(float, p[1:])
        out.append((c, (cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h))
    return out


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("/data/signs/vn/dataset"))
    ap.add_argument("--out", type=Path, default=Path("/data/signs/prepared"))
    ap.add_argument("--other-per-speed", type=float, default=2.0)
    ap.add_argument("--split-from", type=Path, default=None,
                    help="reuse the image -> train/val/test/guard assignment of this split.json (keeps the speed-sign "
                         "test set of an earlier run unchanged when classes are added)")
    a = ap.parse_args(argv)
    rng = random.Random(0)
    images = sorted(a.data.glob("*/images/*.jpg"), key=lambda p: int(p.stem))
    # first pass: label statistics (the "other" sampling rate) and the speed classes in each block
    n_speed = n_other = 0
    labels = {}
    block_classes: dict[int, set[str]] = {}
    class_counts: dict[str, int] = {}
    for p in images:
        lab = read_labels(p.parent.parent / "labels" / f"{p.stem}.txt", 640, 640)
        labels[p] = lab
        bc = block_classes.setdefault(int(p.stem) // BLOCK, set())
        for c, *_ in lab:
            if c in VN_SPEED_CLASS_IDS:
                n_speed += 1
                bc.add(vn_reader_class(c))
                class_counts[vn_reader_class(c)] = class_counts.get(vn_reader_class(c), 0) + 1
            elif c not in VN_NOT_SIGNS:
                n_other += 1  # prohibition signs count here too, so the "other" sampling rate matches the 14-class run
    blocks = assign_blocks(block_classes, class_counts)
    reuse = None
    if a.split_from:
        reuse = {rel: s for s, rels in json.loads(a.split_from.read_text())["images"].items() for rel in rels}
    keep_other = min(1.0, a.other_per_speed * n_speed / max(n_other, 1))
    data = {s: {"x": [], "y": [], "meta": []} for s in ("train", "val", "test")}
    split = {s: [] for s in (*data, "guard")}
    for p in images:
        s = reuse[str(p.relative_to(a.data))] if reuse else split_of(int(p.stem), blocks)
        split[s].append(str(p.relative_to(a.data)))
        if s == "guard":
            continue
        img = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
        lab = labels[p]
        for c, x1, y1, x2, y2 in lab:
            name = vn_reader_class(c)
            if c in VN_NOT_SIGNS or name == "other" and rng.random() > keep_other:
                continue
            data[s]["x"].append(square_crop(img, x1, y1, x2, y2))
            data[s]["y"].append(prepared_index(name))
            data[s]["meta"].append([p.stem, c, round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)])
        # one background box of a typical sign size inside the picture, away from every labelled object
        g = img.mean(axis=2)
        rows = np.flatnonzero(g.mean(axis=1) > 8)
        if len(rows) > 40 and lab:
            side = float(np.median([max(b[3] - b[1], b[4] - b[2]) for b in lab]))
            for _ in range(10):
                x1 = rng.uniform(0, 640 - side)
                y1 = rng.uniform(rows[0], max(rows[0] + 1, rows[-1] - side))
                box = (x1, y1, x1 + side, y1 + side)
                if all(iou(box, b[1:]) < 0.05 for b in lab):
                    data[s]["x"].append(square_crop(img, *box))
                    data[s]["y"].append(prepared_index("other"))
                    data[s]["meta"].append([p.stem, -1, *[round(v, 1) for v in box]])
                    break
    a.out.mkdir(parents=True, exist_ok=True)
    counts = {}
    for s, d in data.items():
        np.savez_compressed(a.out / f"crops_{s}.npz", x=np.stack(d["x"]), y=np.array(d["y"], np.int64),
                            meta=np.array(d["meta"], dtype=object))
        counts[s] = {"images": len(split[s]), "crops": len(d["y"]), "per_class": np.bincount(d["y"], minlength=len(CLASSES)).tolist()}
    counts["guard_images"] = len(split["guard"])
    (a.out / "split.json").write_text(json.dumps({"rule": "blocks of 50 image numbers, stratified by rarest speed sign; "
                                                          "train/test/train/val per class; 10 images either side of a test block dropped",
                                                  "counts": counts, "images": split}, indent=0))
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
