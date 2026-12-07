"""ProhibitionReader: a second tiny CNN (same 32x32 crop, same architecture as reader.py) for the Vietnamese no-stopping /
no-parking signs, kept apart from the 14-class speed reader (merging them cost 3.7 points of speed-limit accuracy).

Classes (labels.PROHIBITION_CLASSES): other, no_stop_no_park, no_park, no_park_odd, no_park_even. Everything else, speed
signs included, is "other". There is no "no_stop" class: the Vietnamese set has no such sign.
Data: the prepared crops (prepare.py, same video-block split; label space labels.PREPARED_CLASSES) plus crops_synth.npz
(speed renders count as "other", the odd/even renders as those classes).

  python -m edge.signs.prohibition train   --prepared /data/signs/prepared5 --out /data/signs/models6
  python -m edge.signs.prohibition coreml  --out /data/signs/models6        (signs-coreml image)
  python -m edge.signs.prohibition check   --out <dir>                      (Mac venv: coremltools + pillow + numpy)
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np

from edge.signs.labels import PROHIBITION_CLASSES, PREPARED_CLASSES

SIZE = 32
SCALE, BIAS = 1 / 255, -0.5
N_VERIFY = 300


def to_prohibition(y: np.ndarray) -> np.ndarray:
    """Prepared label index -> index in PROHIBITION_CLASSES (anything not a prohibition sign -> 0)."""
    out = np.zeros(len(y), np.int64)
    for k, name in enumerate(PROHIBITION_CLASSES[1:], 1):
        out[y == PREPARED_CLASSES.index(name)] = k
    return out


def build(n: int = len(PROHIBITION_CLASSES)):
    import torch

    from edge.signs.reader import build_model

    signnet, with_softmax = build_model()
    net = signnet(n)
    return net, with_softmax


def stage_train(a) -> None:
    import cv2
    import torch
    from torch import nn

    from edge.signs.train import augment, centre, predict

    torch.set_num_threads(a.threads)
    cv2.setNumThreads(1)
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    d = {s: np.load(a.prepared / f"crops_{s}.npz", allow_pickle=True) for s in ("train", "val", "test")}
    syn = np.load(a.prepared / "crops_synth.npz")
    xtr = np.concatenate([d["train"]["x"], d["val"]["x"], syn["x"]])  # val joins training, as in train.py
    ytr_prep = np.concatenate([d["train"]["y"], d["val"]["y"], syn["y"]])
    ytr = to_prohibition(ytr_prep)
    xte, yte_prep = centre(d["test"]["x"]), d["test"]["y"]
    yte = to_prohibition(yte_prep)
    counts = np.bincount(ytr, minlength=len(PROHIBITION_CLASSES)).astype(np.float32)
    weights = torch.tensor(1 / np.sqrt(counts), dtype=torch.float32)
    weights = weights / weights.mean()
    net, with_softmax = build()
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-4)
    steps = a.epochs * int(np.ceil(len(ytr) / 256))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=steps, pct_start=0.15)
    lossf = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.05)
    t0 = time.time()
    for ep in range(a.epochs):
        net.train()
        order = rng.permutation(len(ytr))
        tot = 0.0
        for i in range(0, len(order), 256):
            idx = order[i : i + 256]
            xb = np.stack([augment(xtr[j], rng) for j in idx]).transpose(0, 3, 1, 2).astype(np.float32)
            loss = lossf(net(torch.from_numpy(xb)), torch.from_numpy(ytr[idx]))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss) * len(idx)
        print(json.dumps({"epoch": ep + 1, "loss": round(tot / len(ytr), 4), "minutes": round((time.time() - t0) / 60, 2)}), flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), a.out / "prohibition.pt")
    full = with_softmax(net).eval()
    torch.onnx.export(full, torch.zeros(1, 3, SIZE, SIZE), str(a.out / "prohibition.onnx"), opset_version=17,
                      input_names=["crop"], output_names=["prob"], dynamic_axes={"crop": {0: "n"}, "prob": {0: "n"}})
    p = predict(net, xte)
    pred = p.argmax(1)
    n = len(PROHIBITION_CLASSES)
    cm = np.zeros((n, n), int)
    for t, q in zip(yte, pred, strict=True):
        cm[t, q] += 1
    per = {c: {"n": int(cm[i].sum()), "precision": round(float(cm[i, i] / cm[:, i].sum()), 4) if cm[:, i].sum() else None,
               "recall": round(float(cm[i, i] / cm[i].sum()), 4) if cm[i].sum() else None} for i, c in enumerate(PROHIBITION_CLASSES)}
    # "other" split: ordinary other crops (prepared class 0) vs speed-limit / end crops (prepared classes 1..13)
    sp = (yte_prep >= 1) & (yte_prep <= 13)
    oth = yte_prep == 0
    m = {"labels": list(PROHIBITION_CLASSES), "confusion": cm.tolist(), "per_class": per, "test_crops": int(len(yte)),
         "train_crops": int(len(ytr)), "train_counts": dict(zip(PROHIBITION_CLASSES, counts.astype(int).tolist(), strict=True)),
         "other_read_as_prohibition": {"other_crops": int(oth.sum()), "n": int((pred[oth] != 0).sum()),
                                       "rate": round(float((pred[oth] != 0).mean()), 5),
                                       "speed_crops": int(sp.sum()), "speed_n": int((pred[sp] != 0).sum()),
                                       "speed_rate": round(float((pred[sp] != 0).mean()), 5)},
         "parameters": int(sum(q.numel() for q in net.parameters())), "epochs": a.epochs, "train_minutes": round((time.time() - t0) / 60, 1)}
    (a.out / "prohibition_metrics.json").write_text(json.dumps(m, indent=1))
    # parity material: 300 test crops (PNG, centre 32 px) and the PyTorch probabilities
    from PIL import Image

    verify = a.out / "verify"
    (verify / "crops").mkdir(parents=True, exist_ok=True)
    pick = np.random.default_rng(1).choice(len(xte), min(N_VERIFY, len(xte)), replace=False)
    for k, i in enumerate(pick):
        Image.fromarray(xte[i]).save(verify / "crops" / f"{k:03d}.png")
    np.savez(verify / "reference.npz", p_torch=p[pick], y=yte[pick])
    (verify / "labels.json").write_text(json.dumps(list(PROHIBITION_CLASSES)))
    print(json.dumps({k: m[k] for k in ("per_class", "other_read_as_prohibition", "confusion")}, indent=1))


def stage_coreml(a) -> None:
    import coremltools as ct
    import torch

    net, _ = build()
    net.load_state_dict(torch.load(a.out / "prohibition.pt", map_location="cpu"))
    net.eval()

    class Normalised(torch.nn.Module):  # input already x / 255 - 0.5 (the Core ML image scale/bias does that)
        def __init__(self):
            super().__init__()
            self.net = net

        def forward(self, x):
            return torch.softmax(self.net.head(self.net.features(x)), 1)

    shutil.rmtree(a.out / "phone" / "ProhibitionReader.mlpackage", ignore_errors=True)
    (a.out / "phone").mkdir(parents=True, exist_ok=True)
    m = ct.convert(
        torch.jit.trace(Normalised().eval(), torch.zeros(1, 3, SIZE, SIZE)),
        inputs=[ct.ImageType(name="crop", shape=(1, 3, SIZE, SIZE), scale=SCALE, bias=[BIAS] * 3, color_layout=ct.colorlayout.RGB)],
        outputs=[ct.TensorType(name="softmax_out")],
        classifier_config=ct.ClassifierConfig(list(PROHIBITION_CLASSES), predicted_probabilities_output="softmax_out"),
        convert_to="mlprogram", compute_precision=ct.precision.FLOAT32, minimum_deployment_target=ct.target.iOS16)
    m.short_description = "No-stopping / no-parking sign reader: 32x32 RGB crop -> 5 class probabilities"
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        m.save(str(Path(tmp) / "m.mlpackage"))
        mm = ct.models.MLModel(str(Path(tmp) / "m.mlpackage"), skip_model_load=True)
        sp = mm.get_spec()
        if "classLabel_probs" in [o.name for o in sp.description.output]:
            ct.utils.rename_feature(sp, "classLabel_probs", "probabilities")
        ct.models.MLModel(sp, weights_dir=mm.weights_dir, skip_model_load=True).save(str(a.out / "phone" / "ProhibitionReader.mlpackage"))
    print("saved")


def stage_check(a) -> None:
    import coremltools as ct
    from PIL import Image

    verify = a.out / "verify"
    ref = np.load(verify / "reference.npz")
    labels = json.loads((verify / "labels.json").read_text())
    model = ct.models.MLModel(str(a.out / "phone" / "ProhibitionReader.mlpackage"))
    got = []
    for i in range(len(ref["p_torch"])):
        out = model.predict({"crop": Image.open(verify / "crops" / f"{i:03d}.png").convert("RGB")})
        got.append([out["probabilities"][k] for k in labels])
    got = np.array(got)
    res = {"coremltools": ct.__version__, "n": len(got), "top1_agreement": float((got.argmax(1) == ref["p_torch"].argmax(1)).mean()),
           "max_abs_prob_diff": float(np.abs(got - ref["p_torch"]).max())}
    (verify / "coreml_mac.json").write_text(json.dumps(res, indent=1))
    print(res)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["train", "coreml", "check"])
    ap.add_argument("--prepared", type=Path, default=Path("/data/signs/prepared5"))
    ap.add_argument("--out", type=Path, default=Path("/data/signs/models6"))
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args(argv)
    {"train": stage_train, "coreml": stage_coreml, "check": stage_check}[a.stage](a)


if __name__ == "__main__":
    main()
