"""Optional dedicated sign detector: YOLO26n fine-tuned on the Vietnamese sign set with two classes
(0 speed_limit: any maximum-speed sign, 1 speed_end), using the same leakage-safe split as the reader.

Not needed for the pipeline (the phones' BDD100K detector already finds signs); it is the upgrade if its recall on
small far signs is the bottleneck. On CPU it is too slow (`--probe` measures it); run it on a GPU (Colab cell in
edge/signs/README.md).

  python -m edge.signs.train_detector --data DATASET --prepared PREPARED --work WORK [--epochs 80] [--device 0]
  python -m edge.signs.train_detector ... --probe        # 1 epoch on 200 images, prints seconds per image
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from edge.signs.labels import VN_SPEED_CLASS_IDS


def build(data: Path, prepared: Path, work: Path, limit: int = 0) -> Path:
    split = json.loads((prepared / "split.json").read_text())["images"]
    for s in ("train", "val", "test"):
        (work / s / "images").mkdir(parents=True, exist_ok=True)
        (work / s / "labels").mkdir(parents=True, exist_ok=True)
        rels = split[s][:limit] if limit else split[s]
        for rel in rels:
            src = data / rel
            dst = work / s / "images" / src.name
            if not dst.exists():
                os.symlink(src.resolve(), dst)
            lines = []
            lab = src.parent.parent / "labels" / f"{src.stem}.txt"
            for line in lab.read_text().split("\n") if lab.exists() else []:
                p = line.split()
                if len(p) == 5 and int(p[0]) in VN_SPEED_CLASS_IDS:
                    cls = 1 if VN_SPEED_CLASS_IDS[int(p[0])] == "end" else 0
                    lines.append(" ".join([str(cls), *p[1:]]))
            (work / s / "labels" / f"{src.stem}.txt").write_text("\n".join(lines))
    yaml = work / "data.yaml"
    yaml.write_text(f"path: {work}\ntrain: train/images\nval: val/images\ntest: test/images\n"
                    "names:\n  0: speed_limit\n  1: speed_end\n")
    return yaml


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("/data/signs/vn/dataset"))
    ap.add_argument("--prepared", type=Path, default=Path("/data/signs/prepared"))
    ap.add_argument("--work", type=Path, default=Path("/data/signs/yolo"))
    ap.add_argument("--weights", default="yolo26n.pt")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--probe", action="store_true")
    a = ap.parse_args(argv)
    from ultralytics import YOLO

    if a.probe:
        yaml = build(a.data, a.prepared, a.work.with_name(a.work.name + "_probe"), limit=200)
        t0 = time.time()
        YOLO(a.weights).train(data=str(yaml), epochs=1, imgsz=a.imgsz, batch=8, device="cpu", workers=2, val=False,
                              project=str(a.work.parent / "yolo_runs"), name="probe", exist_ok=True, plots=False)
        dt = time.time() - t0
        n_train = len(json.loads((a.prepared / "split.json").read_text())["images"]["train"])
        print(json.dumps({"seconds_per_image": round(dt / 200, 3), "train_images": n_train,
                          "estimated_hours_per_epoch_cpu": round(dt / 200 * n_train / 3600, 2)}))
        return
    yaml = build(a.data, a.prepared, a.work)
    model = YOLO(a.weights)
    model.train(data=str(yaml), epochs=a.epochs, imgsz=a.imgsz, batch=32, device=a.device, project=str(a.work / "runs"),
                name="signs", exist_ok=True, fliplr=0.0, mosaic=1.0, close_mosaic=10)
    best = a.work / "runs/signs/weights/best.pt"
    m = YOLO(str(best))
    r = m.val(data=str(yaml), split="test", imgsz=a.imgsz)
    print(json.dumps({"test_map50": float(r.box.map50), "test_map50_95": float(r.box.map)}))
    m.export(format="onnx", imgsz=(544, 960), opset=17, simplify=True)


if __name__ == "__main__":
    main()
