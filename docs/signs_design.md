# edge/signs: speed-limit signs

Find speed-limit signs in a dashcam frame, read the number, confirm it over a few frames, and hand a
`SpeedSignEvent` to [edge/alerts](../alerts/README.md) (which says the limit once and warns when the car is over it).
Only information and warnings: nothing here controls the vehicle.

## Approach

```
frame -> BDD100K YOLO26n (the phones' own detector, class "traffic sign")      already runs every frame on both apps
      -> square crop of each sign box -> reader CNN (32x32, 14 classes)        ~38 k parameters, 0.15 MB ONNX
      -> LimitTracker: 3 consistent reads in 2 s with a 2/3 majority           pure Python (temporal.py)
      -> SpeedSignEvent(limit_kmh) while the limit is in force
```

- **Detector: reuse, do not add.** The apps already run BDD100K YOLO26n for vehicles; its class 9 "traffic sign" was
  ignored. Using it costs nothing extra on the phone. A dedicated detector (`train_detector.py`) is the upgrade path
  if far small signs are missed; it needs a GPU (see below).
- **Reader: closed-set classifier, not OCR.** Answers are a fixed set: 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110,
  120 km/h, end of limit, other. A 7-layer CNN on a 32x32 crop has no text decoding, no language model and only
  conv/BN/ReLU/pool ops, so it converts to ONNX (done), Core ML and NCNN without custom layers. 5 and 15 km/h signs
  exist in Vietnam but are not in the data: they read as "other".
- **Temporal rule** (`temporal.py`, standard library, ports to Swift/Kotlin): a limit is confirmed only after
  `n_consistent` = 3 confident reads (p >= 0.6) of the same value within 2 s that are also >= 2/3 of the reads in
  that window; an end sign needs the same and clears the limit; the limit stays in force until replaced, ended, or
  10 min. While in force, every update returns a `SpeedSignEvent`.

## Data

| Set | Use | Licence | Where |
|---|---|---|---|
| [star092304/Traffic-sign-detection-VietNam](https://huggingface.co/datasets/star092304/Traffic-sign-detection-VietNam) (10,157 Vietnamese dashcam frames, 82 classes incl. 12 speed limits and end-of-50) | reader training, all evaluation | CC BY 4.0 in the dataset-card metadata; the card's badge links CC BY-NC 4.0 (treat as non-commercial, credit the author) | downloaded to `data/signs/vn/` |
| synthetic renders (`synth.py`, DejaVu fonts from matplotlib) | extra reader training, 500 per class | ours | `signs/prepared/crops_synth.npz` |
| BDD100K YOLO26n weights (from the author's app checkout; see NOTICE.md) | detector | the app's own model | mounted read-only |

Not used: Zalo AI Challenge 2020 traffic signs (only a "max speed" class without values; a mirror on Hugging Face has
no licence statement), GTSRB/GTSDB and TT100K (not needed once a Vietnamese set with per-value labels was found;
TT100K is CC BY-NC), Mapillary Traffic Sign Dataset (needs an account).

**Split.** The set's own split is random over consecutive frames of the same videos (image 0010 train, 0011 test,
0012 train: nearly the same picture). `prepare.py` pools the images and splits by blocks of 50 consecutive image
numbers, stratified by each block's rarest speed sign, with 10 images either side of every test block dropped. The
rare limits (70, 90, 100, 110, 120, end) each sit in only 4-5 blocks, so the test set has few physical signs per value.

## Results

[eval/results/edge/signs_results.md](../../eval/results/edge/signs_results.md). Held-out blocks, dashcam-scale signs
(557 boxes; 207 close-up photos ignored): detection AP@0.5 0.414, detector recall 0.625, correct limit read 0.343,
read accuracy on detected signs 0.782, 0.044 false limit reads per frame. Reader on ground-truth crops: 82.5 % on
speed signs (61.0 % without the synthetic renders), 1.0 % of other signs read as a limit. Latency (4 CPUs, nothing
else running): detector p50 191 ms / p95 236 ms per 960x544 frame, reader 0.47 ms per crop. Vietnamese drives
(37 min, 3 fps): 7 confirmed limits, 6 correct by eye, 1 false (a 5 km/h toll-plaza sign read as 50).

## ProhibitionReader: no-stopping / no-parking signs (separate model)

A second tiny CNN (same architecture and 32x32 crop as the speed reader, 37 k parameters) reads the same crop into
`other`, `no_stop_no_park` (P.130), `no_park` (P.131a), `no_park_odd` (P.131b), `no_park_even` (P.131c). It is separate
because merging all classes into the 14-class reader cost 3.7 points of speed-limit accuracy (0.825 -> 0.788 on 764 test
crops, one run). The speed reader is unchanged. There is no `no_stop` class: the Vietnamese set has no such sign.
Code: `prohibition.py` (train / coreml / check), labels in `labels.py` (`PROHIBITION_CLASSES`, `PREPARED_CLASSES`).

**Data** (classid.xlsx ids 23, 24, 66, 67), crops in the README video-block split (the split of the speed reader,
reused with `prepare.py --split-from`; crops in `prepared5` under the signs data folder):

| Class | VN id | boxes | train | val | test |
|---|---|---|---|---|---|
| no_stop_no_park | 23 | 1446 | 657 | 347 | 342 |
| no_park | 24 | 915 | 412 | 129 | 243 |
| no_park_odd | 66 | 67 | **4** | 0 | 46 |
| no_park_even | 67 | 93 | 45 | 22 | 17 |

Odd days has 4 real training crops, so **500 synthetic renders each for odd and even** were added
(`synth.py`, `render_prohibition`, shapes copied from the real crops); training also uses the speed renders as `other`.
Training set (val included, as for the speed reader): other 17797, no_stop_no_park 1004, no_park 541, no_park_odd 504
(500 synthetic), no_park_even 567 (500 synthetic).

**Held-out results** (5122 test crops, ground-truth boxes, one run, 15 epochs):

| Class | n | precision | recall |
|---|---|---|---|
| no_stop_no_park | 342 | 0.944 | 0.988 |
| no_park | 243 | 0.991 | 0.926 |
| no_park_odd | 46 | 0.978 | 0.978 |
| no_park_even | 17 | 1.000 | 1.000 |
| other | 4474 | 1.000 | 1.000 |

False announcements: `other` read as a prohibition sign 1 of 3710 (0.03 %); the 764 speed-limit and end crops: 0 of 764.
Main confusion: 18 `no_park` read as `no_stop_no_park`.

**Caveat (odd / even).** Odd has 4 real training crops and even 45, from one or two physical sign runs; their test crops
come from the same runs (other frames, 10-image guard), so those numbers are optimistic with wide uncertainty. End to
end (detector box -> reader) was not measured: unverified. The hub's temporal confirmation sits on top of these reads.

**Phone.** `ProhibitionReader.mlpackage` (image in, `classLabel` + `probabilities`), copied to
`ios/DistanceCamera/Models/`. Parity on the Mac (coremltools, 300 test crops): top-1 agreement 1.0, max probability
difference 7e-7. `AlertPipeline` reads each YOLO class-9 crop it already makes with `BackgroundProhibitionReader`
and passes the read to `LandmarkHub.shared.prohibitionRead`; the speed reads (`LimitTracker`) never see these labels.

## Rerun

```bash
docker build --platform linux/arm64 -t signs-perception edge/signs     # once
edge/signs/run.sh export      # detector -> ONNX 960x544
edge/signs/run.sh prepare     # crops + split
edge/signs/run.sh train       # synthetic renders + reader training (about 15 min on 4 CPUs)
edge/signs/run.sh evaluate    # end-to-end on the test blocks
edge/signs/run.sh vn          # Vietnamese drives (first 5 min of each, 3 fps); then check the saved crops by eye
python3 -m edge.signs.report
pytest -q tests
```

Optional dedicated detector, on a GPU (Colab):

```python
!git clone <this repo> signs && cd signs && pip install ultralytics==8.4.150 onnx onnxslim
# upload or mount the dataset (signs/vn/dataset) and signs/prepared/split.json, then:
!python -m edge.signs.train_detector --data /content/vn/dataset --prepared /content/prepared --work /content/yolo \
    --weights yolo26n.pt --epochs 80 --imgsz 960 --device 0
```

## Limits

- The test set is small per value and comes from the same handful of Vietnamese videos per rare value, so per-value
  numbers carry wide uncertainty.
- Frames in the set are 640x360 content (downscaled), so many signs are 10-20 px wide; the phones see 1080p frames,
  where the same sign is about 3x larger.
- Vehicle-specific limit panels (several limits on one board for cars/trucks/motorbikes) are read sign by sign; the
  tracker takes the majority, which may be the truck limit.
- The detector's latency is shared with vehicle detection on the phone; the timings here are a CPU container, not a
  phone.

## Phone formats of the reader (Core ML, NCNN)

`edge/signs/export_phone.sh` converts `reader.pt` and checks the result on 300 test crops; everything lands in
`$SIGNS_DIR/models/phone/`, with `reader_phone.json` (labels, constants, names, sizes, sha256, agreement numbers).
Docker does the torch/pnnx/coremltools work; the Core ML prediction check runs on the Mac in a throwaway coremltools
venv (Python 3.12). Nothing is copied into the apps; copy by hand:

| File | iOS | Android |
|---|---|---|
| `SignReader.mlpackage` (image in) | `ios/DistanceCamera/Models/SignReader.mlpackage` | |
| `SignReaderArray.mlpackage` (fallback) | same folder, only if the image variant is a problem | |
| `sign-reader.param`, `sign-reader.bin` | | `android/app/src/main/assets/` |

Input in all cases: the 32x32 RGB crop of `reader.crop` (square, `CROP_SCALE` x the box's longer side, centred). Output:
14 probabilities in the order of `labels.CLASSES`.

- Core ML `SignReader`: input `crop`, Image 32x32 RGB (pass the CVPixelBuffer crop, BGRA or RGB); scale 1/255 and bias
  -0.5 per channel are inside the model. Outputs `classLabel` (string) and `probabilities` (dictionary label -> prob).
- Core ML `SignReaderArray`: input `crop` float32 1x3x32x32 (NCHW, RGB, raw 0..255, normalisation inside), output
  `probabilities` float32 1x14.
- NCNN: input blob `in0`, output blob `out0` (softmax). Load RGB pixels with
  `Mat.from_pixels(.., PIXEL_RGB, 32, 32)`, then `substract_mean_normalize(mean=[127.5,127.5,127.5],
  norm=[1/255,1/255,1/255])`, which equals x/255 - 0.5.

Weights are FP32 (150 kB NCNN, about 165 kB per mlpackage). pnnx's default FP16 weights were rejected: top-1 agreement
fell to 99.7% (max probability difference 0.035). Phones running NCNN with fp16 arithmetic enabled will see differences of
that size.
