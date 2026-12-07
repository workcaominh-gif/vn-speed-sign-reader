# Checkpoints

Both readers are tiny CNNs (about 37.8 k parameters, 32x32 input) and are far below 100 MB, so they were copied
as they are, not converted. They are listed here and kept out of git (`release/*` is ignored except this file).
The PyTorch `reader.pt` and the ONNX files lived on an external drive that is not mounted; they are rebuilt by
`edge/signs/run.sh train`. I did not re-run training for this release.

| File | Local source (original repo path) | Size | sha256 | Format | What it is | Publishable |
|---|---|---|---|---|---|---|
| `SignReader.mlpackage` (weights file) | `ios/DistanceCamera/Models/SignReader.mlpackage` | 151,296 bytes `weight.bin` (168 KB package) | `8e808ef0ed2b757d7c88f8ceae725f903e45c6f5f135439ece9a95dbec86b17d` (weight.bin) | Core ML | speed-limit reader, 14 classes (other, 10..120, end) | Yes, with credit to the training set; see the licence note below |
| `ProhibitionReader.mlpackage` (weights file) | `ios/DistanceCamera/Models/ProhibitionReader.mlpackage` | 148,864 bytes `weight.bin` | `6ad5e88ff8027a29c9b1c6dca789b88a8401ee22720f95b7874a5d5fe9e27c4e` (weight.bin) | Core ML | no-stopping / no-parking reader, 5 classes | Same |
| `sign-reader.bin` + `sign-reader.param` | `android/app/src/main/assets/` | 150,392 bytes (bin), 1,362 bytes (param) | `6279f6f4ed4b9bb74211fcf7da1577b41db58b6d069c90ea61a9808c9b28342c` (bin); param `72a93a5cb13a953e8dfb5c75a8b26b30f322138233a5b6cc0caa3e5b031b6523` | NCNN fp32 | the speed reader for Android | Same |
| `reader_phone.json` | same folder | small | `413b92ea7b40934b28afa6c75e0767af125acafd290896a5dbdead2dae167356` | JSON | labels, constants, accuracy and conversion check of the speed reader | Yes |

Licence note: the weights were trained on crops of the Vietnamese sign set (Hugging Face, star092304), whose card
metadata says CC BY 4.0 while its badge links CC BY-NC 4.0, plus synthetic renders. Until that is settled, treat the
weights as non-commercial and credit the dataset (unverified which licence applies).

The detector is the BDD100K-trained YOLO26n of the phone app (class "traffic sign"). It is a third-party Ultralytics
model (AGPL-3.0 per Ultralytics' public licence, unverified here) and is not included; the reader files above do not depend on it.

Conversion check recorded in `docs/signs_design.md`: Core ML vs PyTorch top-1 agreement 1.0 on 300 test crops for the
prohibition reader (max probability difference 7e-7); not re-run here (unverified).
