"""Sign reader -> the two phone formats (Core ML for iOS, NCNN for Android), converted and checked.

Stages (run by `edge/signs/export_phone.sh`; torch/onnx/coremltools/pnnx stages only inside Docker):
  reference     signs-ncnn      pick test crops, PyTorch + ONNX probabilities -> verify/reference.npz, PNG crops
  ncnn          signs-ncnn      pnnx -> sign-reader.param/.bin, NCNN run on the crops vs PyTorch
  coreml        signs-coreml    SignReader.mlpackage (image in) and SignReaderArray.mlpackage, spec check
  check-coreml  Mac venv       Core ML prediction on the PNG crops (coremltools + pillow + numpy only)
  manifest      any python     reader_phone.json (labels, constants, names, sizes, sha256, agreement numbers)

Preprocessing: the reader's graph does x / 255 - 0.5 on RGB 0..255. The phone formats move that into the format's own
input handling: Core ML ImageType scale 1/255, bias -0.5 per channel; NCNN substract_mean_normalize mean 127.5, norm
1/255 (both give x / 255 - 0.5). The array variant keeps the normalisation inside the graph (raw 0..255 in).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

SIZE = 32
N_VERIFY = 300
SCALE, BIAS = 1 / 255, -0.5
NCNN_MEAN, NCNN_NORM = 127.5, 1 / 255
FILES = ("SignReader.mlpackage", "SignReaderArray.mlpackage", "sign-reader.param", "sign-reader.bin")


def _load_nets(models: Path):
    import torch

    from edge.signs.labels import CLASSES
    from edge.signs.reader import build_model

    signnet, with_softmax = build_model()
    net = signnet()
    net.load_state_dict(torch.load(models / "reader.pt", map_location="cpu"))
    net.eval()

    class Normalised(torch.nn.Module):
        """Same network, input already normalised (x / 255 - 0.5): the phone format does that step."""

        def __init__(self):
            super().__init__()
            self.net = net

        def forward(self, x):
            return torch.softmax(self.net.head(self.net.features(x)), 1)

    return net, with_softmax(net).eval(), Normalised().eval(), CLASSES


def _jdump(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=1) + "\n")


def _compare(ref, got) -> dict:
    import numpy as np

    return {"n": int(len(ref)), "top1_agreement": round(float((ref.argmax(1) == got.argmax(1)).mean()), 6),
            "max_abs_prob_diff": float(np.abs(ref - got).max())}


def stage_reference(a) -> None:
    import numpy as np
    import onnxruntime as ort
    import torch
    from PIL import Image

    from edge.signs.train import centre

    verify = a.out / "verify"
    (verify / "crops").mkdir(parents=True, exist_ok=True)
    _, full, _, classes = _load_nets(a.models)
    d = np.load(a.prepared / "crops_test.npz", allow_pickle=True)
    y_all = d["y"]
    rng = np.random.default_rng(0)
    # all classes represented: up to 12 per class, the rest filled with random test crops
    pick = []
    for c in range(len(classes)):
        idx = np.flatnonzero(y_all == c)
        pick += list(rng.choice(idx, min(12, len(idx)), replace=False))
    rest = np.setdiff1d(np.arange(len(y_all)), pick)
    pick += list(rng.choice(rest, N_VERIFY - len(pick), replace=False))
    pick = np.array(sorted(pick))
    x = centre(d["x"][pick])  # N x 32 x 32 x 3 uint8 RGB, exactly the evaluation crops of train.py
    y = y_all[pick]
    with torch.inference_mode():
        p_torch = full(torch.from_numpy(x.transpose(0, 3, 1, 2).astype(np.float32))).numpy()
    sess = ort.InferenceSession(str(a.models / "reader.onnx"), providers=["CPUExecutionProvider"])
    p_onnx = sess.run(None, {"crop": x.transpose(0, 3, 1, 2).astype(np.float32)})[0]
    for i, c in enumerate(x):
        Image.fromarray(c).save(verify / "crops" / f"{i:03d}.png")
    np.savez(verify / "reference.npz", x=x, y=y, p_torch=p_torch)
    res = {"crops": len(x), "source": "crops_test.npz (centre 32 px of the 56 px prepared crops, as in train.py)",
           "torch_accuracy_on_crops": round(float((p_torch.argmax(1) == y).mean()), 4),
           "onnx_vs_torch": _compare(p_torch, p_onnx)}
    _jdump(verify / "onnx.json", res)
    print(res)


def stage_ncnn(a) -> None:
    import ncnn
    import numpy as np
    import pnnx
    import torch

    verify = a.out / "verify"
    _, _, norm_net, _ = _load_nets(a.models)
    ref = np.load(verify / "reference.npz")
    with tempfile.TemporaryDirectory() as tmp:
        pt = Path(tmp) / "sign-reader.pt"
        pnnx.export(norm_net, str(pt), torch.zeros(1, 3, SIZE, SIZE), fp16=False)
        shutil.copy(Path(tmp) / "sign_reader.ncnn.param", a.out / "sign-reader.param")
        shutil.copy(Path(tmp) / "sign_reader.ncnn.bin", a.out / "sign-reader.bin")
    param = (a.out / "sign-reader.param").read_text().split("\n")
    names = {"input": "in0", "output": "out0"}
    text = "\n".join(param)
    assert "in0" in text and "out0" in text, "unexpected blob names; see the .param file"
    net = ncnn.Net()
    net.opt.use_vulkan_compute = False
    for k in ("use_fp16_packed", "use_fp16_storage", "use_fp16_arithmetic"):  # fp32 reference run; phones may use fp16
        setattr(net.opt, k, False)
    net.load_param(str(a.out / "sign-reader.param"))
    net.load_model(str(a.out / "sign-reader.bin"))
    got = []
    for img in ref["x"]:
        # the exact Android route: RGB pixels -> Mat -> substract_mean_normalize
        mat = ncnn.Mat.from_pixels(np.ascontiguousarray(img), ncnn.Mat.PixelType.PIXEL_RGB, SIZE, SIZE)
        mat.substract_mean_normalize([NCNN_MEAN] * 3, [NCNN_NORM] * 3)
        ex = net.create_extractor()
        ex.input(names["input"], mat)
        _, out = ex.extract(names["output"])
        got.append(np.array(out).reshape(-1))
    got = np.array(got)
    res = {"blob_names": names, "ncnn_version": ncnn.__version__, "param_layers": len(param) - 3,
           "ncnn_vs_torch": _compare(ref["p_torch"], got),
           "ncnn_accuracy_on_crops": round(float((got.argmax(1) == ref["y"]).mean()), 4)}
    _jdump(verify / "ncnn.json", res)
    print(res)


def stage_coreml(a) -> None:
    import coremltools as ct
    import numpy as np
    import torch

    _, full, norm_net, classes = _load_nets(a.models)
    verify = a.out / "verify"
    labels = list(classes)
    ex = torch.zeros(1, 3, SIZE, SIZE)
    for name in ("SignReader.mlpackage", "SignReaderArray.mlpackage"):
        shutil.rmtree(a.out / name, ignore_errors=True)
    img = ct.convert(
        torch.jit.trace(norm_net, ex),
        inputs=[ct.ImageType(name="crop", shape=(1, 3, SIZE, SIZE), scale=SCALE, bias=[BIAS] * 3,
                             color_layout=ct.colorlayout.RGB)],
        outputs=[ct.TensorType(name="softmax_out")],
        classifier_config=ct.ClassifierConfig(labels, predicted_probabilities_output="softmax_out"),
        convert_to="mlprogram", compute_precision=ct.precision.FLOAT32, minimum_deployment_target=ct.target.iOS16)
    img.short_description = "Speed-limit sign reader: 32x32 RGB crop -> 14 class probabilities"
    # coremltools names the classifier's dictionary output "<label output>_probs"; the apps are told "probabilities"
    with tempfile.TemporaryDirectory() as tmp:
        img.save(str(Path(tmp) / "m.mlpackage"))
        m = ct.models.MLModel(str(Path(tmp) / "m.mlpackage"), skip_model_load=True)
        sp = m.get_spec()
        if "classLabel_probs" in [o.name for o in sp.description.output]:
            ct.utils.rename_feature(sp, "classLabel_probs", "probabilities")
        ct.models.MLModel(sp, weights_dir=m.weights_dir, skip_model_load=True).save(str(a.out / "SignReader.mlpackage"))
    arr = ct.convert(
        torch.jit.trace(full, ex),
        inputs=[ct.TensorType(name="crop", shape=(1, 3, SIZE, SIZE), dtype=np.float32)],
        outputs=[ct.TensorType(name="probabilities")],
        convert_to="mlprogram", compute_precision=ct.precision.FLOAT32, minimum_deployment_target=ct.target.iOS16)
    arr.short_description = "Speed-limit sign reader: float32 1x3x32x32 RGB 0..255 -> 14 class probabilities"
    arr.save(str(a.out / "SignReaderArray.mlpackage"))
    spec = {}
    for name in ("SignReader.mlpackage", "SignReaderArray.mlpackage"):
        s = ct.models.MLModel(str(a.out / name), skip_model_load=True).get_spec()
        spec[name] = {"inputs": [{"name": i.name, "type": i.type.WhichOneof("Type"),
                                  **({"width": i.type.imageType.width, "height": i.type.imageType.height,
                                      "color_space": ct.proto.FeatureTypes_pb2.ImageFeatureType.ColorSpace.Name(
                                          i.type.imageType.colorSpace)}
                                     if i.type.WhichOneof("Type") == "imageType" else
                                     {"shape": list(i.type.multiArrayType.shape)})} for i in s.description.input],
                      "outputs": [{"name": o.name, "type": o.type.WhichOneof("Type")} for o in s.description.output]}
    spec["coremltools_version"] = ct.__version__
    spec["note"] = "converted on Linux (no Core ML runtime there); predictions are checked on the Mac by check-coreml"
    _jdump(verify / "coreml_spec.json", spec)
    print(spec)


def stage_check_coreml(a) -> None:
    import coremltools as ct
    import numpy as np
    from PIL import Image

    verify = a.out / "verify"
    ref = np.load(verify / "reference.npz")
    labels = json.loads((verify / "labels.json").read_text())
    res = {"coremltools_version": ct.__version__}
    image_model = ct.models.MLModel(str(a.out / "SignReader.mlpackage"))
    array_model = ct.models.MLModel(str(a.out / "SignReaderArray.mlpackage"))
    p_img, p_arr, lab_ok = [], [], 0
    for i, expected in enumerate(ref["p_torch"]):
        im = Image.open(verify / "crops" / f"{i:03d}.png").convert("RGB")
        out = image_model.predict({"crop": im})
        p_img.append([out["probabilities"][k] for k in labels])
        lab_ok += out["classLabel"] == labels[int(expected.argmax())]
        x = np.asarray(im, np.float32).transpose(2, 0, 1)[None]
        p_arr.append(array_model.predict({"crop": x})["probabilities"].reshape(-1))
    res["SignReader.mlpackage"] = {**_compare(ref["p_torch"], np.array(p_img)),
                                   "classLabel_matches_torch_top1": lab_ok}
    res["SignReaderArray.mlpackage"] = _compare(ref["p_torch"], np.array(p_arr))
    _jdump(verify / "coreml_mac.json", res)
    print(res)


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    if p.is_dir():
        for f in sorted(p.rglob("*")):
            if f.is_file():
                h.update(str(f.relative_to(p)).encode())
                h.update(f.read_bytes())
    else:
        h.update(p.read_bytes())
    return h.hexdigest()


def _size(p: Path) -> int:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) if p.is_dir() else p.stat().st_size


def stage_manifest(a) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from edge.signs.labels import CLASSES

    verify = a.out / "verify"
    metrics = json.loads((a.models / "reader_metrics.json").read_text())

    def load(n):
        f = verify / n
        return json.loads(f.read_text()) if f.exists() else None

    names = {"onnx": {"input": "crop", "output": "prob"}}
    ncnn_res = load("ncnn.json")
    man = {
        "model": "speed-limit sign reader, tiny CNN",
        "parameters": metrics.get("parameters"),
        "labels": list(CLASSES),
        "input": {"size": [SIZE, SIZE], "channels": "RGB", "pixels": "crop square, 1.35*48/56 x box longer side, "
                  "resized to 32x32 (edge/signs/reader.py crop); values 0..255", "normalisation": "x / 255 - 0.5"},
        "reader_test_accuracy": {"accuracy": metrics["test"]["accuracy"],
                                 "accuracy_speed_signs": metrics["test"]["accuracy_speed_signs"],
                                 "other_read_as_limit": metrics["test"]["other_read_as_limit"],
                                 "test_crops": metrics["test_crops"], "source": "reader_metrics.json"},
        "formats": {
            "coreml_image": {"file": "SignReader.mlpackage", "input": "crop (Image 32x32 RGB)", "output":
                             "probabilities (dict label -> prob), classLabel (string)",
                             "preprocessing": {"scale": SCALE, "bias_rgb": [BIAS] * 3, "color_layout": "RGB",
                                               "meaning": "y = x * 1/255 - 0.5, set inside the model"}},
            "coreml_array": {"file": "SignReaderArray.mlpackage", "input": "crop (float32 1x3x32x32, NCHW, RGB 0..255)",
                             "output": "probabilities (float32 1x14)",
                             "preprocessing": "none: pass raw 0..255, the graph does x / 255 - 0.5"},
            "ncnn": {"files": ["sign-reader.param", "sign-reader.bin"],
                     "input_blob": (ncnn_res or {}).get("blob_names", {}).get("input", "in0"),
                     "output_blob": (ncnn_res or {}).get("blob_names", {}).get("output", "out0"),
                     "preprocessing": {"pixel_order": "RGB", "size": [SIZE, SIZE],
                                       "substract_mean_normalize": {"mean_vals": [NCNN_MEAN] * 3,
                                                                    "norm_vals": [NCNN_NORM] * 3},
                                       "meaning": "(x - 127.5) * 1/255 = x / 255 - 0.5; output is softmax probabilities"}},
            "onnx": names["onnx"],
        },
        "files": {n: {"bytes": _size(a.out / n), "sha256": _sha(a.out / n)} for n in FILES if (a.out / n).exists()},
        "verification": {"onnx": load("onnx.json"), "ncnn": ncnn_res, "coreml_spec": load("coreml_spec.json"),
                         "coreml_mac_prediction": load("coreml_mac.json")},
    }
    _jdump(a.out / "reader_phone.json", man)
    print(json.dumps({k: man[k] for k in ("files",)}, indent=1))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["reference", "ncnn", "coreml", "check-coreml", "manifest"])
    ap.add_argument("--models", type=Path, default=Path("/data/signs/models"))
    ap.add_argument("--prepared", type=Path, default=Path("/data/signs/prepared"))
    ap.add_argument("--out", type=Path, default=Path("/data/signs/models/phone"))
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "verify").mkdir(exist_ok=True)
    if a.stage == "reference":
        from edge.signs.labels import CLASSES

        _jdump(a.out / "verify" / "labels.json", list(CLASSES))
    {"reference": stage_reference, "ncnn": stage_ncnn, "coreml": stage_coreml, "check-coreml": stage_check_coreml,
     "manifest": stage_manifest}[a.stage](a)


if __name__ == "__main__":
    main()
