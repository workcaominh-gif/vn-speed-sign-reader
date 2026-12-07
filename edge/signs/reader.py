"""The speed-limit reader: a 32x32 crop of one detected sign in, one of `labels.CLASSES` out.

A small CNN (seven 3x3 conv layers, 8 to 64 channels, about 37 k parameters, under 0.2 MB in FP32) instead of OCR:
the set of answers is closed (12 limits, end of limit, other), a classifier needs no text decoding, and it exports
to ONNX, Core ML and NCNN with plain conv layers. 32 px is enough: in a 640-px-wide frame a sign is 10-40 px wide.
Input `crop` float32 Nx3x32x32 RGB 0..255 (scaling inside the graph), output `prob` Nx14 softmax.
The crop is square, CROP_SCALE x the sign box's longer side, centred on the box (`crop`).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from edge.signs.labels import CLASSES

SIZE = 32
CROP_SCALE = 1.35 * 48 / 56  # the training crops' centre region (prepare: 1.35 x box at 56 px, centre 48/56)


def crop(rgb: np.ndarray, box) -> np.ndarray:
    from edge.signs.prepare import square_crop

    return square_crop(rgb, *box[:4], size=SIZE, scale=CROP_SCALE)


def build_model():
    import torch
    from torch import nn

    def block(cin, cout):
        return [nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True)]

    class SignNet(nn.Module):
        def __init__(self, n: int = len(CLASSES)):
            super().__init__()
            self.features = nn.Sequential(
                *block(3, 8), *block(8, 8), nn.MaxPool2d(2),
                *block(8, 16), *block(16, 16), nn.MaxPool2d(2),
                *block(16, 32), *block(32, 32), nn.MaxPool2d(2),
                *block(32, 64), nn.AdaptiveAvgPool2d(1),
            )
            self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.2), nn.Linear(64, n))

        def forward(self, x):
            return self.head(self.features(x / 255.0 - 0.5))

    class WithSoftmax(nn.Module):
        def __init__(self, net):
            super().__init__()
            self.net = net

        def forward(self, crop):
            return torch.softmax(self.net(crop), 1)

    return SignNet, WithSoftmax


class Reader:
    """ONNX runtime reader (no torch needed)."""

    def __init__(self, onnx_path: Path, threads: int = 2):
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])

    def __call__(self, crops: np.ndarray) -> np.ndarray:
        """crops: N x 32 x 32 x 3 uint8 RGB -> N x 14 probabilities."""
        if len(crops) == 0:
            return np.zeros((0, len(CLASSES)), np.float32)
        x = crops.transpose(0, 3, 1, 2).astype(np.float32)
        return self.sess.run(None, {"crop": x})[0]
