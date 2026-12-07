# vn-speed-sign-reader

Detection and reading of Vietnamese speed-limit signs from dashcam frames, plus a second small reader for no-stopping and no-parking signs. A detector finds sign boxes (the BDD100K "traffic sign" class of a YOLO26n that already runs for vehicles), a 32x32 CNN with about 38 k parameters reads each crop into one of 14 classes (10 to 120 km/h, end of limit, other), and a short temporal rule confirms a limit only after three consistent reads. The pipeline works on held-out frames of a public Vietnamese sign set at 0.343 correct limit reads end to end; most of the loss is the detector, which finds 62.5% of the signs. The reader reads 78% of detected signs correctly.

## Demo

<!-- inline-videos -->
**Demo** ([full-quality file](media/demo.mp4))

https://github.com/user-attachments/assets/9421c6f5-ffe7-4288-96ea-429f5a0a7f10


**Video:** [media/demo.mp4](media/demo.mp4) (40 s, 960x540). For 12 example images of the public sign set it shows the frame, the 128 px crop, the 32x32 reader input and the reader's top-3 probabilities. What is real and what is not:

- The reader is run for real: `weights/sign-reader.param` and `.bin` (the shipped NCNN weights) are loaded by `scripts/ncnn_reader.py` with plain PyTorch ops and run on each crop.
- The detector is not run. Its weights are not in this repo, so the box and the crop come from the dataset's ground truth.
- The "by eye" line is my own reading of the image; the examples have no label file here. By that reading 6 of the 12 are right (30, 40, 50, 60, 70, 90), 4 are wrong (110 read as 100; a 60 read as 80; a cut-off 50 read as other; a no-parking sign read as 30, which this reader cannot express because prohibition signs belong to the separate reader), and 2 are too blurry to judge. These 12 are illustration, not a measurement: the measured numbers are in Results. The video is not footage of a drive.

Images: Traffic-sign-detection-VietNam (star092304, Hugging Face), see [NOTICE.md](NOTICE.md).

![Examples: ground-truth sign frames and an occlusion augmentation](media/examples.jpg)

The image shows frames from the public sign set with ground-truth boxes (top row, bottom left) and one occlusion-augmented copy (bottom right, green blob over a sign). More examples are in `media/dataset_examples/`. All sign videos made for this work were cut from third-party YouTube drives and are not published.

## Results

Held-out blocks of the Vietnamese sign set: 2,650 frames, 557 dashcam-scale speed-sign boxes (207 close-up photos ignored).[^1]

| Metric | Value |
|---|---|
| Detector recall at IoU 0.5 (ceiling for everything below) | 0.625 |
| Read accuracy on detected boxes | 0.782 |
| Correct limit read, end to end | 0.343 |
| Detection AP@0.5, speed sign | 0.414 |
| False limit reads per frame | 0.044 |
| Same, counting the 207 close-up photos: AP / correct read | 0.319 / 0.261 |

Reader alone on ground-truth crops (4,691 test crops):[^1]

| Variant | Speed-sign accuracy | Other read as a limit |
|---|---|---|
| Trained with synthetic renders (default) | 0.825 | 0.010 |
| Without synthetic renders (baseline) | 0.610 | not measured |

Per value, end-to-end rates vary a lot: end-of-limit 1.0, 40 km/h 0.778, 70 0.647, 90 0.600, 50 0.295, 80 0.158, 60 0.141, 10 0.071 (few boxes for 10, 70, 90 and 110).[^1]

Vietnamese drives, 37 minutes at 3 frames/s, temporal rule on: 7 confirmed limits, 6 correct by eye (100, 80, 70, 50, 60, 60), 1 false (a 5 km/h toll-plaza sign read as 50, because 5 is not a class). Misses were not counted, so this says nothing about recall on the road.[^2]

Latency on a 4-CPU linux/arm64 container on a Mac (not a phone): detector p50 191 ms (p95 236 ms) per 960x544 frame, reader 0.47 ms per crop.[^1]

No-stopping / no-parking reader (separate model, one run, 5,122 ground-truth test crops):[^3]

| Class | Test crops | Precision | Recall |
|---|---|---|---|
| no_stop_no_park (P.130) | 342 | 0.944 | 0.988 |
| no_park (P.131a) | 243 | 0.991 | 0.926 |
| no_park_odd (P.131b) | 46 | 0.978 | 0.978 |
| no_park_even (P.131c) | 17 | 1.000 | 1.000 |

The odd and even classes have 4 and 45 real training crops from one or two physical sign runs, so their numbers are optimistic with wide error. End to end (detector box, then this reader) was not measured.

## What worked and what failed

Worked:
- Reusing the vehicle detector's traffic-sign class costs nothing extra on a phone, and a closed-set 32x32 CNN converts to Core ML and NCNN without custom layers.
- Synthetic renders lifted speed-sign accuracy from 0.610 to 0.825.
- Splitting by blocks of 50 consecutive images with a 10-image guard removed near-duplicate frames from test; the set's own split puts neighbouring frames of one video on both sides.
- Confirming over three reads in two seconds kept false limits to 1 of 7 on the drive.

Failed or weak:
- The detector misses 37.5% of signs. Far, small signs (10 to 20 px in this 640x360 set) are the cause; a dedicated detector is the untested upgrade (`train_detector.py`, not run for a result).
- 60 and 80 km/h read poorly end to end (0.141 and 0.158) despite 0.81 and 0.65 on clean crops; they are also the most numerous and the smallest.
- 5 and 15 km/h signs exist in Vietnam but are not in the data; they read as "other" or are misread (the one false read on the drive).
- Merging the prohibition classes into the speed reader cost 3.7 points of speed accuracy (0.825 to 0.788, one run), so they are separate models.
- Occlusion augmentation (`occlude.py`: slab, bar, blob, cutout covering 20 to 60% of a sign) was built and previewed; I found no trained-with-occlusion result: not measured.

## How it works

```mermaid
flowchart LR
  F[frame] --> D[YOLO26n, class traffic sign]
  D --> C[square crop]
  C --> R[speed reader CNN 32x32, 14 classes]
  C --> P[prohibition reader CNN, 5 classes]
  R --> T[LimitTracker: 3 consistent reads in 2 s]
  T --> E[SpeedSignEvent while in force]
```

Details, data split and the phone formats are in `docs/signs_design.md`.

## How to run

Tested on macOS with Python 3.11. Create an environment (the demo run used torch 2.15.0, numpy 2.4.6, Pillow 13.0.0, pytest 9.2.0; `requirements.txt` pins the versions of the original pipeline) and `ffmpeg` on the PATH for the video:

```bash
git clone https://github.com/workcaominh-gif/vn-speed-sign-reader.git
cd vn-speed-sign-reader
python3 -m venv .venv && . .venv/bin/activate
pip install torch numpy pillow pytest==9.2.0
```

Unit tests (labels and the temporal rule; stdlib plus pytest):

```bash
scripts/run_tests.sh          # 9 tests
```

Read a crop with the shipped weights (no ncnn, ONNX or Core ML runtime needed):

```bash
python3 scripts/ncnn_reader.py media/dataset_examples/ex01_crop.jpg media/dataset_examples/ex02_crop.jpg
# media/dataset_examples/ex01_crop.jpg: 30 (p=0.62)
# media/dataset_examples/ex02_crop.jpg: 40 (p=0.96)
```

Re-make the demo video and GIF (about 20 s):

```bash
python3 scripts/make_demo.py   # writes media/demo.mp4 (about 0.5 MB) and media/demo.gif (about 0.5 MB)
```

The full training and evaluation pipeline needs Docker, the sign set from Hugging Face, and the detector weights (see `release/CHECKPOINTS.md`):

```bash
docker build --platform linux/arm64 -t signs-perception edge/signs
export SIGNS_DIR=data/signs LANE_ROOT=/path/with/export/BDD100K-yolo26n.pt
edge/signs/run.sh export      # detector -> ONNX
edge/signs/run.sh prepare     # reader crops, block split
edge/signs/run.sh train       # synthetic renders, reader training, about 15 min on 4 CPUs
edge/signs/run.sh evaluate    # end-to-end on the test blocks
python3 -m edge.signs.report  # writes the tables in results/
```

The scores in `results/` came from an earlier copy of these scripts; I did not re-run the Docker pipeline for this release (unverified reproduction).

## Checkpoints

Small Core ML and NCNN files for both readers, listed with sha256 in `release/CHECKPOINTS.md` (kept out of git).

## Data and licences

Vietnamese Traffic-sign-detection-VietNam set (Hugging Face, star092304; licence ambiguous, see `NOTICE.md`), BDD100K detector weights, Ultralytics YOLO. Our code is MIT.

## Limitations

- The test set is small per value and comes from a few videos per rare value, so per-value numbers are wide.
- The set is 640x360, so signs are small; a phone sees 1080p, where the same sign is about 3 times larger (not measured).
- Boards with several limits for different vehicle types are read sign by sign; the tracker may keep the truck limit.
- On-road evidence is 7 confirmations in 37 minutes of third-party video.
- No phone timing; latency numbers are a CPU container.

## Citation

- Traffic-sign-detection-VietNam, star092304, Hugging Face datasets.
- Yu, F. et al. BDD100K: A Diverse Driving Dataset for Heterogeneous Multitask Learning. CVPR 2020.
- Jocher, G., Qiu, J. Ultralytics YOLO. https://github.com/ultralytics/ultralytics

[^1]: `eval/results/edge/signs_results.md`, `eval/results/edge/signs_results.json` (copied to `results/`); `docs/STATUS.md` checkpoint 5.
[^2]: `eval/results/edge/signs_results.md` section "Vietnamese drives", `eval/results/edge/signs_handcheck.json`.
[^3]: Prohibition-reader section of `edge/signs/README.md` (copied to `docs/signs_design.md`); branch feat/no-park-signs-2.
