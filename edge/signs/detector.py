"""Sign boxes from the phones' own detector: BDD100K YOLO26n, class 9 "traffic sign" (runs in Docker).

The apps already run this network every frame for vehicles (ios/export/BDD100K-yolo26n.pt, 960x544 input); its
"traffic sign" class was ignored. Reusing it costs no extra detector on the phone: only the small reader runs, on
the sign crops. Exported once to ONNX (`export`), run with onnxruntime.

  python -m edge.signs.detector export --weights /lane/export/BDD100K-yolo26n.pt --out /data/signs/models
  python -m edge.signs.detector params      # parameter count of the exported ONNX, as JSON (for the site)
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np

SIGN_CLASS = 9
IN_W, IN_H = 960, 544


def content_box(img: np.ndarray, thr: float = 8.0) -> tuple[int, int, int, int]:
    """Bounding box of the non-black part (the Vietnamese sign set letterboxes 16:9 frames into 640x640)."""
    g = img.mean(axis=2)
    rows = np.flatnonzero(g.mean(axis=1) > thr)
    cols = np.flatnonzero(g.mean(axis=0) > thr)
    if len(rows) < 10 or len(cols) < 10:
        return 0, 0, img.shape[1], img.shape[0]
    return int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1


def letterbox(img: np.ndarray, cv2) -> tuple[np.ndarray, float, float, float]:
    h, w = img.shape[:2]
    s = min(IN_W / w, IN_H / h)
    nw, nh = int(round(w * s)), int(round(h * s))
    out = np.full((IN_H, IN_W, 3), 114, np.uint8)
    px, py = (IN_W - nw) // 2, (IN_H - nh) // 2
    out[py : py + nh, px : px + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return out, s, px, py


def _nms(boxes: np.ndarray, scores: np.ndarray, iou: float) -> list[int]:
    order = scores.argsort()[::-1]
    keep = []
    while len(order):
        i = order[0]
        keep.append(int(i))
        xx1 = np.maximum(boxes[i, 0], boxes[order[1:], 0])
        yy1 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
        xx2 = np.minimum(boxes[i, 2], boxes[order[1:], 2])
        yy2 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        ious = inter / (area[i] + area[order[1:]] - inter + 1e-9)
        order = order[1:][ious < iou]
    return keep


class SignDetector:
    def __init__(self, onnx_path: Path, threads: int = 4):
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])
        self.name = self.sess.get_inputs()[0].name

    def __call__(self, rgb: np.ndarray, cv2, conf: float = 0.05, crop_black: bool = False) -> np.ndarray:
        """RGB frame -> N x 5 [x1, y1, x2, y2, score] of traffic signs, in frame pixels."""
        ox, oy = 0, 0
        if crop_black:
            x1, y1, x2, y2 = content_box(rgb)
            rgb, ox, oy = rgb[y1:y2, x1:x2], x1, y1
        lb, s, px, py = letterbox(rgb, cv2)
        x = lb.transpose(2, 0, 1)[None].astype(np.float32) / 255
        out = self.sess.run(None, {self.name: x})[0][0]
        if out.shape[-1] == 6:  # end-to-end head: [x1, y1, x2, y2, score, class]
            det = out[(out[:, 5] == SIGN_CLASS) & (out[:, 4] >= conf)][:, :5].copy()
        else:  # raw head: 4 + classes rows, boxes as cx, cy, w, h
            p = out.T
            sc = p[:, 4 + SIGN_CLASS]
            p, sc = p[sc >= conf], sc[sc >= conf]
            b = np.stack([p[:, 0] - p[:, 2] / 2, p[:, 1] - p[:, 3] / 2, p[:, 0] + p[:, 2] / 2, p[:, 1] + p[:, 3] / 2], 1)
            k = _nms(b, sc, 0.6)
            det = np.concatenate([b[k], sc[k, None]], 1) if k else np.zeros((0, 5), np.float32)
        det[:, [0, 2]] = (det[:, [0, 2]] - px) / s + ox
        det[:, [1, 3]] = (det[:, [1, 3]] - py) / s + oy
        return det


def export(weights: Path, out_dir: Path) -> Path:
    from ultralytics import YOLO

    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = Path("/tmp/yolo") / weights.name
    tmp.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(weights, tmp)
    f = YOLO(str(tmp)).export(format="onnx", imgsz=(IN_H, IN_W), opset=17, simplify=True, dynamic=False)
    dest = out_dir / "bdd100k_yolo26n_960x544.onnx"
    shutil.copy(f, dest)
    return dest


def parameters(onnx_path: Path) -> int:
    """Number of weights in the ONNX graph (its initializers)."""
    import onnx

    m = onnx.load(str(onnx_path))
    n = 0
    for t in m.graph.initializer:
        k = 1
        for d in t.dims:
            k *= d
        n += k
    return n


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["export", "params"])
    ap.add_argument("--weights", type=Path, default=Path("/lane/export/BDD100K-yolo26n.pt"))
    ap.add_argument("--out", type=Path, default=Path("/data/signs/models"))
    a = ap.parse_args()
    if a.cmd == "params":
        import json

        f = a.out / "bdd100k_yolo26n_960x544.onnx"
        print(json.dumps({"model": f.name, "parameters": parameters(f), "bytes": f.stat().st_size}))
    else:
        print(export(a.weights, a.out))
