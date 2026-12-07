"""End-to-end score of detector + reader on the held-out blocks of the Vietnamese sign set (runs in Docker).

  python -m edge.signs.evaluate --data /data/signs/vn/dataset --prepared /data/signs/prepared \
      --models /data/signs/models --out /data/signs/eval [--examples-dir /data/signs/examples]

"Speed sign" = a maximum-speed sign of any value or an end-of-limit sign (the VN classes in labels.VN_SPEED_CLASS_IDS).
Close-up photos (a sign box wider than --max-box-frac of the 640-px frame; the set has 207 such boxes among the
rare values in the test blocks, e.g. every 100 and 120) are not dashcam views: they are ignored, i.e. neither a
miss nor, when detected, a true or false positive. --max-box-frac 1 scores every box.
  detection AP@0.5   detector boxes scored det_score x (1 - p_other) against every speed-sign box (VOC all-point)
  detector recall    share of speed-sign boxes with a detector box at IoU >= 0.5 (any class read), the ceiling
  correct read rate  share of speed-sign boxes matched by a box above the operating score whose read value is right
  false reads        boxes above the operating score read as a limit where there is no speed sign, per image
  latency            detector per frame and reader per crop, p50/p95 ms, inside this container
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from edge.signs.detector import SignDetector
from edge.signs.labels import CLASSES, VN_SPEED_CLASS_IDS, class_index
from edge.signs.prepare import iou, read_labels
from edge.signs.reader import SIZE, Reader, crop


def ap_voc(scores: list[float], tp: list[int], n_gt: int) -> float:
    if not n_gt:
        return float("nan")
    order = np.argsort(-np.array(scores))
    tps = np.array(tp)[order]
    ctp, cfp = np.cumsum(tps), np.cumsum(1 - tps)
    rec = ctp / n_gt
    prec = ctp / np.maximum(ctp + cfp, 1e-9)
    mrec = np.concatenate([[0], rec, [1]])
    mpre = np.concatenate([[0], prec, [0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.flatnonzero(mrec[1:] != mrec[:-1])
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def latency(a, det, reader) -> None:
    """Detector per frame and reader per crop, after 5 warm-up frames; written to <out>/latency.json."""
    images = json.loads((a.prepared / "split.json").read_text())["images"][a.split][: a.latency_only + 5]
    det_ms, read_ms = [], []
    for k, rel in enumerate(images):
        rgb = cv2.cvtColor(cv2.imread(str(a.data / rel)), cv2.COLOR_BGR2RGB)
        t0 = time.perf_counter()
        boxes = det(rgb, cv2, conf=0.25, crop_black=True)
        t1 = time.perf_counter()
        crops = np.stack([crop(rgb, b) for b in boxes]) if len(boxes) else np.zeros((1, SIZE, SIZE, 3), np.uint8)
        t2 = time.perf_counter()
        reader(crops)
        t3 = time.perf_counter()
        if k >= 5:
            det_ms.append(1000 * (t1 - t0))
            read_ms.append(1000 * (t3 - t2) / len(crops))
    pct = lambda v, q: round(float(np.percentile(v, q)), 2)  # noqa: E731
    res = {"frames": len(det_ms), "detector_ms_p50": pct(det_ms, 50), "detector_ms_p95": pct(det_ms, 95),
           "reader_ms_per_crop_p50": pct(read_ms, 50), "reader_ms_per_crop_p95": pct(read_ms, 95),
           "container": "docker --cpus 4 --memory 8g, linux/arm64 on Apple Silicon, onnxruntime CPU"}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "latency.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("/data/signs/vn/dataset"))
    ap.add_argument("--prepared", type=Path, default=Path("/data/signs/prepared"))
    ap.add_argument("--models", type=Path, default=Path("/data/signs/models"))
    ap.add_argument("--out", type=Path, default=Path("/data/signs/eval"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--operating-score", type=float, default=0.25)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-box-frac", type=float, default=0.25)
    ap.add_argument("--latency-only", type=int, default=0, help="time N frames only (run with no other container up)")
    a = ap.parse_args(argv)
    det = SignDetector(a.models / "bdd100k_yolo26n_960x544.onnx", threads=4)
    reader = Reader(a.models / "reader.onnx", threads=2)
    if a.latency_only:
        latency(a, det, reader)
        return
    images = json.loads((a.prepared / "split.json").read_text())["images"][a.split]
    if a.limit:
        images = images[: a.limit]
    det_ms, read_ms = [], []
    scores, tps = [], []
    n_gt = 0
    det_hit = 0
    correct = 0
    per_value = {}
    false_reads = 0
    matched_reads = []  # (gt class, read class) for detector-matched boxes
    records = []
    n_ignored = 0
    for rel in images:
        p = a.data / rel
        bgr = cv2.imread(str(p))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        all_gts = [(VN_SPEED_CLASS_IDS[c], b) for c, *b in read_labels(p.parent.parent / "labels" / f"{p.stem}.txt", 640, 640)
                   if c in VN_SPEED_CLASS_IDS]
        gts = [g for g in all_gts if g[1][2] - g[1][0] <= a.max_box_frac * 640]
        ignored = [g[1] for g in all_gts if g[1][2] - g[1][0] > a.max_box_frac * 640]
        n_ignored += len(ignored)
        t0 = time.perf_counter()
        boxes = det(rgb, cv2, conf=0.05, crop_black=True)
        det_ms.append(1000 * (time.perf_counter() - t0))
        crops = np.stack([crop(rgb, b) for b in boxes]) if len(boxes) else np.zeros((0, SIZE, SIZE, 3), np.uint8)
        t0 = time.perf_counter()
        probs = reader(crops)
        if len(boxes):
            read_ms.append(1000 * (time.perf_counter() - t0) / len(boxes))
        reads = [CLASSES[int(i)] for i in probs.argmax(1)] if len(boxes) else []
        speed_score = [float(b[4]) * (1 - float(pr[0])) for b, pr in zip(boxes, probs, strict=True)]
        n_gt += len(gts)
        used = set()
        # AP matching: predictions sorted by score, greedy to unmatched GT at IoU >= 0.5
        order = np.argsort(-np.array(speed_score)) if speed_score else []
        for k in order:
            if any(iou(boxes[k][:4], g) >= 0.5 for g in ignored):
                continue
            best, bi = 0.5, None
            for gi, (_, g) in enumerate(gts):
                if gi in used:
                    continue
                v = iou(boxes[k][:4], g)
                if v >= best:
                    best, bi = v, gi
            scores.append(speed_score[k])
            tps.append(1 if bi is not None else 0)
            if bi is not None:
                used.add(bi)
        for gi, (gname, g) in enumerate(gts):
            ious = [iou(b[:4], g) for b in boxes]
            pv = per_value.setdefault(gname, {"n": 0, "detected": 0, "correct": 0})
            pv["n"] += 1
            if ious and max(ious) >= 0.5:
                k = int(np.argmax(ious))
                det_hit += 1
                pv["detected"] += 1
                matched_reads.append((gname, reads[k]))
                ok = reads[k] == gname and boxes[k][4] >= a.operating_score
                pv["correct"] += int(ok)
                correct += int(ok)
                records.append({"image": rel, "box": [round(float(v), 1) for v in boxes[k][:4]], "det": round(float(boxes[k][4]), 3),
                                "true": gname, "read": reads[k], "p": round(float(probs[k].max()), 3)})
        for k, b in enumerate(boxes):
            if b[4] >= a.operating_score and reads[k] != "other" and all(iou(b[:4], g) < 0.5 for _, g in all_gts):
                false_reads += 1
                records.append({"image": rel, "box": [round(float(v), 1) for v in b[:4]], "det": round(float(b[4]), 3),
                                "true": "none", "read": reads[k], "p": round(float(probs[k].max()), 3)})
    n = len(CLASSES)
    cm = np.zeros((n, n), int)
    for g, r in matched_reads:
        cm[class_index(g), class_index(r)] += 1
    res = {
        "split": a.split, "images": len(images), "speed_sign_boxes": n_gt, "max_box_frac": a.max_box_frac,
        "ignored_closeup_boxes": n_ignored,
        "detection_ap50_speed_sign": round(ap_voc(scores, tps, n_gt), 4),
        "detector_recall_iou50": round(det_hit / n_gt, 4) if n_gt else None,
        "operating_score": a.operating_score,
        "correct_read_rate": round(correct / n_gt, 4) if n_gt else None,
        "read_accuracy_on_detected": round(sum(g == r for g, r in matched_reads) / len(matched_reads), 4) if matched_reads else None,
        "false_reads": false_reads, "false_reads_per_image": round(false_reads / len(images), 4),
        "per_value": per_value, "confusion_detected": cm.tolist(), "labels": list(CLASSES),
        "latency_ms": {"detector_p50": round(float(np.percentile(det_ms, 50)), 1),
                       "detector_p95": round(float(np.percentile(det_ms, 95)), 1),
                       "reader_per_crop_p50": round(float(np.percentile(read_ms, 50)), 2) if read_ms else None,
                       "reader_per_crop_p95": round(float(np.percentile(read_ms, 95)), 2) if read_ms else None},
        "model_bytes": {"detector_onnx": (a.models / "bdd100k_yolo26n_960x544.onnx").stat().st_size,
                        "reader_onnx": (a.models / "reader.onnx").stat().st_size},
    }
    a.out.mkdir(parents=True, exist_ok=True)
    tag = a.split if a.max_box_frac < 1 else f"{a.split}_allboxes"
    (a.out / f"pipeline_{tag}.json").write_text(json.dumps(res, indent=1))
    (a.out / f"records_{tag}.json").write_text(json.dumps(records))
    print(json.dumps({k: v for k, v in res.items() if k not in ("confusion_detected", "labels")}, indent=1))


if __name__ == "__main__":
    main()
