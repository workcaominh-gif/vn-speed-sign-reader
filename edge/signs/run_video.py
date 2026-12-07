"""Detector + reader + temporal rule over a video (runs in Docker). For the Vietnamese drives (no ground truth):
every confirmed limit is saved with its crops and the frame so it can be checked by eye.

  python -m edge.signs.run_video VIDEO --out-dir /data/signs/runs/vn [--fps 4] [--models /data/signs/models]
                                [--start S] [--duration D]

Writes <name>.reads.jsonl (per processed frame: sign boxes with read and probability), <name>.announce.json
(confirmed limits and end signs), and <name>/ JPEGs (the crop of each read that confirmed a limit, and the frame).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from edge.signs.detector import SignDetector
from edge.signs.labels import CLASSES
from edge.signs.reader import SIZE, Reader, crop
from edge.signs.temporal import LimitTracker


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--models", type=Path, default=Path("/data/signs/models"))
    ap.add_argument("--fps", type=float, default=4.0)
    ap.add_argument("--det-conf", type=float, default=0.25)
    ap.add_argument("--duration", type=float, default=0.0, help="seconds from the start of the video (0 = all)")
    ap.add_argument("--start", type=float, default=0.0,
                    help="first second to read; frames stay on the same 1-in-N grid as a run from the start")
    a = ap.parse_args(argv)
    det = SignDetector(a.models / "bdd100k_yolo26n_960x544.onnx", threads=4)
    reader = Reader(a.models / "reader.onnx", threads=2)
    cap = cv2.VideoCapture(str(a.video))
    vfps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, round(vfps / a.fps))
    name = a.video.stem
    a.out_dir.mkdir(parents=True, exist_ok=True)
    shots = a.out_dir / name
    shots.mkdir(exist_ok=True)
    tracker = LimitTracker()
    recent: list[tuple[float, str, float, np.ndarray, np.ndarray]] = []
    ann = []
    i, n, ms = 0, 0, []
    if a.start:
        i = int(a.start * vfps) // step * step
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
    with (a.out_dir / f"{name}.reads.jsonl").open("w") as fh:
        while True:
            if a.duration and i / vfps > a.duration or not cap.grab():
                break
            if i % step == 0:
                ok, bgr = cap.retrieve()
                if not ok:
                    break
                t = i / vfps
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                t0 = time.perf_counter()
                boxes = det(rgb, cv2, conf=a.det_conf)
                crops = np.stack([crop(rgb, b) for b in boxes]) if len(boxes) else np.zeros((0, SIZE, SIZE, 3), np.uint8)
                probs = reader(crops)
                ms.append(1000 * (time.perf_counter() - t0))
                reads = []
                for b, pr, cr in zip(boxes, probs, crops, strict=True):
                    k = int(pr.argmax())
                    reads.append((CLASSES[k], float(pr[k])))
                    if k != 0:
                        recent.append((t, CLASSES[k], float(pr[k]), cr, b))
                recent = [r for r in recent if t - r[0] <= 3.0]
                d = tracker.update(t, reads)
                fh.write(json.dumps({"t": round(t, 2), "signs": [[*[round(float(v), 1) for v in b[:4]], round(float(b[4]), 3), r, round(p, 3)]
                                                                  for b, (r, p) in zip(boxes, reads, strict=True)]}) + "\n")
                if d.announced or d.ended:
                    what = str(d.announced) if d.announced else "end"
                    tag = f"{t:07.1f}_{what}"
                    support = [r for r in recent if r[1] == what]
                    for j, r in enumerate(support[-4:]):
                        cv2.imwrite(str(shots / f"{tag}_crop{j}.jpg"), cv2.cvtColor(cv2.resize(r[3], (96, 96)), cv2.COLOR_RGB2BGR))
                    frame = bgr.copy()
                    if support:
                        x1, y1, x2, y2 = (int(v) for v in support[-1][4][:4])
                        cv2.rectangle(frame, (x1 - 4, y1 - 4), (x2 + 4, y2 + 4), (0, 0, 255), 3)
                    cv2.imwrite(str(shots / f"{tag}_frame.jpg"), cv2.resize(frame, (960, int(960 * frame.shape[0] / frame.shape[1]))),
                                [cv2.IMWRITE_JPEG_QUALITY, 70])
                    ann.append({"t": round(t, 2), "read": what, "votes": d.votes, "files": tag})
                n += 1
            i += 1
    summary = {"video": name, "frames": n, "fps": vfps / step, "minutes": round(i / vfps / 60, 2),
               "announcements": ann, "ms_per_frame_p50": round(float(np.percentile(ms, 50)), 1) if ms else None}
    (a.out_dir / f"{name}.announce.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "announcements"} | {"n_announcements": len(ann)}))


if __name__ == "__main__":
    main()
