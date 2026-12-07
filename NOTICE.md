# Third-party work and data

| Item | Licence | Use here |
|---|---|---|
| Traffic-sign-detection-VietNam (star092304, Hugging Face), https://huggingface.co/datasets/star092304/Traffic-sign-detection-VietNam | CC BY 4.0 in the card metadata; the card's badge links CC BY-NC 4.0 (treat as non-commercial, credit the author) | all reader training and evaluation; a few example frames in `media/dataset_examples/` (see "Unverified provenance" below) |
| Ultralytics YOLO (YOLO26n architecture, `ultralytics` package) | AGPL-3.0 per Ultralytics' public licence (not checked here) | detector runtime and optional detector training; not copied, installed from PyPI |
| BDD100K (Yu et al.) | BDD100K licence (non-commercial research) | training data of the phone detector's weights (class "traffic sign") |
| DejaVu fonts via matplotlib | Bitstream Vera / DejaVu licence | synthetic sign renders in `synth.py` |
| Vietnamese dashcam drives (37 min) | third-party public videos | only aggregate counts and hand-check verdicts are published; no footage, frames, links or channel names |

Unverified provenance: the sign set's card says "dashcam frames" but I could not check where its pictures were
taken from. The 24 example images in `media/dataset_examples/` can be deleted without affecting any code.
