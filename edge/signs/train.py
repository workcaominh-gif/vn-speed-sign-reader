"""Train the speed-limit reader on the prepared crops (CPU, in Docker), export ONNX, score the held-out blocks.

  python -m edge.signs.train --prepared /data/signs/prepared --out /data/signs/models [--epochs 30]

Augmentation (no horizontal flip: digits): random scale 0.85-1.2, shift ±3 px, rotation ±8°, brightness/contrast
±30 %, and for 40 % of the crops a down-and-up resample to 10-21 px (far signs are 10-20 px wide in a 640-px frame),
sometimes a light blur. Loss: cross-entropy with class weights 1/sqrt(frequency). By default the validation blocks
are added to training (the rare limits sit in only 4-5 blocks each) and the last epoch is kept; `--hold-out-val`
keeps them apart and picks the best epoch on them. Synthetic renders (crops_synth.npz from edge/signs/synth.py) are
added unless --no-synth. The test blocks are never seen. Writes reader.onnx, reader.pt, reader_metrics.json (accuracy per class, confusion matrix, test blocks).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from edge.signs.labels import CLASSES
from edge.signs.reader import SIZE, build_model

RESIZED = round(SIZE * 56 / 48)  # the 56-px prepared crop scaled so its centre SIZE px is the CROP_SCALE region


def augment(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    img = cv2.resize(img, (RESIZED, RESIZED), interpolation=cv2.INTER_AREA)
    h = img.shape[0]
    s = rng.uniform(0.85, 1.2)
    ang = rng.uniform(-8, 8)
    m = cv2.getRotationMatrix2D((h / 2, h / 2), ang, s)
    m[:, 2] += rng.uniform(-3, 3, 2)
    out = cv2.warpAffine(img, m, (h, h), borderMode=cv2.BORDER_REPLICATE)
    c = (h - SIZE) // 2
    out = out[c : c + SIZE, c : c + SIZE].astype(np.float32)
    out = (out - 128) * rng.uniform(0.7, 1.3) + 128 + rng.uniform(-40, 40)
    out = np.clip(out, 0, 255).astype(np.uint8)
    if rng.random() < 0.4:
        k = int(rng.integers(10, 22))
        out = cv2.resize(cv2.resize(out, (k, k), interpolation=cv2.INTER_AREA), (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)
    if rng.random() < 0.2:
        out = cv2.GaussianBlur(out, (3, 3), 0)
    return out


def centre(x: np.ndarray) -> np.ndarray:
    c = (RESIZED - SIZE) // 2
    return np.stack([cv2.resize(i, (RESIZED, RESIZED), interpolation=cv2.INTER_AREA)[c : c + SIZE, c : c + SIZE] for i in x])


def predict(net, x: np.ndarray, bs: int = 512) -> np.ndarray:
    net.eval()
    out = []
    with torch.inference_mode():
        for i in range(0, len(x), bs):
            t = torch.from_numpy(x[i : i + bs].transpose(0, 3, 1, 2).astype(np.float32))
            out.append(torch.softmax(net(t), 1).numpy())
    return np.concatenate(out)


def report(y: np.ndarray, p: np.ndarray) -> dict:
    pred = p.argmax(1)
    n = len(CLASSES)
    cm = np.zeros((n, n), int)
    for a, b in zip(y, pred, strict=True):
        cm[a, b] += 1
    per = {CLASSES[i]: {"n": int(cm[i].sum()), "accuracy": round(float(cm[i, i] / cm[i].sum()), 4) if cm[i].sum() else None}
           for i in range(n)}
    speed = y != 0
    return {"accuracy": round(float((pred == y).mean()), 4),
            "accuracy_speed_signs": round(float((pred[speed] == y[speed]).mean()), 4),
            "other_read_as_limit": round(float((pred[~speed] != 0).mean()), 4),
            "per_class": per, "confusion": cm.tolist(), "labels": list(CLASSES)}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepared", type=Path, default=Path("/data/signs/prepared"))
    ap.add_argument("--out", type=Path, default=Path("/data/signs/models"))
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--hold-out-val", action="store_true")
    ap.add_argument("--no-synth", action="store_true", help="ignore crops_synth.npz (edge/signs/synth.py)")
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    cv2.setNumThreads(1)
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    d = {s: np.load(a.prepared / f"crops_{s}.npz", allow_pickle=True) for s in ("train", "val", "test")}
    xtr, ytr = d["train"]["x"], d["train"]["y"]
    xva, yva = centre(d["val"]["x"]), d["val"]["y"]
    if not a.hold_out_val:
        xtr, ytr = np.concatenate([xtr, d["val"]["x"]]), np.concatenate([ytr, yva])
    n_synth = 0
    if not a.no_synth and (a.prepared / "crops_synth.npz").exists():
        syn = np.load(a.prepared / "crops_synth.npz")
        xtr, ytr = np.concatenate([xtr, syn["x"]]), np.concatenate([ytr, syn["y"]])
        n_synth = len(syn["y"])
    xte, yte = centre(d["test"]["x"]), d["test"]["y"]
    counts = np.bincount(ytr, minlength=len(CLASSES)).astype(np.float32)
    weights = torch.tensor(1 / np.sqrt(np.maximum(counts, 1)), dtype=torch.float32)
    weights = weights / weights.mean()
    sign_net, with_softmax = build_model()
    net = sign_net()
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-4)
    steps = a.epochs * int(np.ceil(len(ytr) / 256))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=steps, pct_start=0.15)
    lossf = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.05)
    best, best_state, log = -1.0, None, []
    t0 = time.time()
    for ep in range(a.epochs):
        net.train()
        order = rng.permutation(len(ytr))
        tot = 0.0
        for i in range(0, len(order), 256):
            idx = order[i : i + 256]
            xb = np.stack([augment(xtr[j], rng) for j in idx]).transpose(0, 3, 1, 2).astype(np.float32)
            yb = torch.from_numpy(ytr[idx])
            loss = lossf(net(torch.from_numpy(xb)), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss) * len(idx)
        acc = float((predict(net, xva).argmax(1) == yva).mean())
        log.append({"epoch": ep + 1, "loss": round(tot / len(ytr), 4), "val_accuracy": round(acc, 4),
                    "minutes": round((time.time() - t0) / 60, 2)})
        print(json.dumps(log[-1]), flush=True)
        if acc > best or not a.hold_out_val:
            best, best_state = acc, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    a.out.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, a.out / "reader.pt")
    full = with_softmax(net).eval()
    onnx_path = a.out / "reader.onnx"
    torch.onnx.export(full, torch.zeros(1, 3, SIZE, SIZE), str(onnx_path), opset_version=17, input_names=["crop"],
                      output_names=["prob"], dynamic_axes={"crop": {0: "n"}, "prob": {0: "n"}})
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    p_onnx = sess.run(None, {"crop": xte.transpose(0, 3, 1, 2).astype(np.float32)})[0]
    p_torch = predict(net, xte)
    metrics = {
        "train_crops": int(len(ytr)), "synthetic_crops": n_synth, "val_crops": int(len(yva)), "test_crops": int(len(yte)),
        "parameters": int(sum(p.numel() for p in net.parameters())), "onnx_bytes": onnx_path.stat().st_size,
        "train_minutes": round((time.time() - t0) / 60, 1), "epochs": a.epochs, "val_in_training": not a.hold_out_val,
        "selected_val_accuracy": round(best, 4),
        "onnx_vs_torch_max_abs_diff": float(np.abs(p_onnx - p_torch).max()),
        "test": report(yte, p_onnx), "val": report(yva, predict(net, xva)), "log": log,
    }
    (a.out / "reader_metrics.json").write_text(json.dumps(metrics, indent=1))
    print(json.dumps({k: v for k, v in metrics.items() if k not in ("log", "val")}, indent=1)[:3000])


if __name__ == "__main__":
    main()
