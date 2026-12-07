"""Run the shipped speed-sign reader (release/sign-reader.param + .bin, NCNN fp32) with plain PyTorch ops.

No ncnn, ONNX or Core ML runtime needed: the .param file is a straight chain of conv+relu / maxpool / GAP / linear / softmax
layers, and the .bin holds [4-byte tag + fp32 weights (+ fp32 bias)] per layer. Input: RGB uint8 32x32, output: 14 probabilities.
usage: python3 scripts/ncnn_reader.py crop1.jpg [crop2.jpg ...]
"""
import re, struct, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
LABELS = ["other"] + [str(v) for v in range(10, 130, 10)] + ["end"]  # edge/signs/labels.py CLASSES


def load(param=ROOT / "release/sign-reader.param", binf=ROOT / "release/sign-reader.bin"):
    data = Path(binf).read_bytes(); pos = 0
    layers = []
    for line in Path(param).read_text().splitlines()[2:]:
        t = line.split()
        kind = t[0]
        kv = dict(a.split("=") for a in t[4 + int(t[2]) + int(t[3]):])
        if kind == "Convolution":
            cout, k, wsize = int(kv["0"]), int(kv["1"]), int(kv["6"])
            pos += 4; w = np.frombuffer(data, "<f4", wsize, pos); pos += 4 * wsize
            b = np.frombuffer(data, "<f4", cout, pos); pos += 4 * cout
            cin = wsize // (cout * k * k)
            layers.append(("conv", torch.tensor(w.reshape(cout, cin, k, k).copy()), torch.tensor(b.copy())))
        elif kind == "Pooling":
            layers.append(("gap",) if kv.get("4") == "1" else ("pool",))
        elif kind == "InnerProduct":
            n, wsize = int(kv["0"]), int(kv["2"])
            pos += 4; w = np.frombuffer(data, "<f4", wsize, pos); pos += 4 * wsize
            b = np.frombuffer(data, "<f4", n, pos); pos += 4 * n
            layers.append(("fc", torch.tensor(w.reshape(n, -1).copy()), torch.tensor(b.copy())))
        elif kind == "Softmax":
            layers.append(("softmax",))
    assert pos == len(data), (pos, len(data))
    return layers


def predict(layers, rgb_uint8):
    """rgb_uint8: N x 32 x 32 x 3 -> N x 14 probabilities (input scaling x/255 - 0.5, as in reader_phone.json)."""
    x = torch.tensor(np.asarray(rgb_uint8), dtype=torch.float32).permute(0, 3, 1, 2) / 255.0 - 0.5
    for l in layers:
        if l[0] == "conv": x = F.relu(F.conv2d(x, l[1], l[2], padding=1))
        elif l[0] == "pool": x = F.max_pool2d(x, 2)
        elif l[0] == "gap": x = x.mean((2, 3))
        elif l[0] == "fc": x = x @ l[1].T + l[2]
        elif l[0] == "softmax": x = torch.softmax(x, 1)
    return x.numpy()


if __name__ == "__main__":
    from PIL import Image
    L = load()
    for p in sys.argv[1:]:
        c = np.asarray(Image.open(p).convert("RGB").resize((32, 32), Image.BOX))[None]
        pr = predict(L, c)[0]; i = int(pr.argmax())
        print(f"{p}: {LABELS[i]} (p={pr[i]:.2f})")
