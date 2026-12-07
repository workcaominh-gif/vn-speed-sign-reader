#!/usr/bin/env bash
# Speed-sign pipeline in Docker (one container at a time, 4 CPUs). Data and models stay outside git.
#   edge/signs/run.sh export      # BDD100K YOLO26n (the phones' detector) -> ONNX 960x544
#   edge/signs/run.sh prepare     # reader crops + leakage-safe split from the Vietnamese sign set
#   edge/signs/run.sh train       # synthetic renders + train the reader (CPU), reader.onnx, test-block metrics
#   edge/signs/run.sh evaluate    # detector + reader on the test blocks: AP50, correct-read rate, latency
#   edge/signs/run.sh vn [VIDEO]  # Vietnamese drives: reads + temporal rule, crops of every confirmed limit
# Then: python3 -m edge.signs.report   (standard library)
# Env: SIGNS_DIR, LANE_ROOT (a folder holding export/BDD100K-yolo26n.pt, the detector weights), FOOTAGE, SIGNS_VN_MAX_S (default 300),
#      SIGNS_FPS (default 3).
set -euo pipefail
cd "$(dirname "$0")/../.."
SIGNS_DIR=${SIGNS_DIR:-"data/signs"}
LANE_ROOT=${LANE_ROOT:-""}
FOOTAGE=${FOOTAGE:-"footage"}
IMAGE=signs-perception
docker image inspect $IMAGE >/dev/null 2>&1 || docker build --platform linux/arm64 -t $IMAGE edge/signs
RUN=(docker run --rm --cpus 4 --memory 8g -v "$PWD":/repo:ro -v "$SIGNS_DIR":/data/signs -v "$LANE_ROOT":/lane:ro
     -v "$FOOTAGE":/footage:ro $IMAGE python -W ignore -m)
case "${1:-}" in
  export) "${RUN[@]}" edge.signs.detector export ;;
  prepare) "${RUN[@]}" edge.signs.prepare ;;
  train) "${RUN[@]}" edge.signs.synth --per-class 500 && "${RUN[@]}" edge.signs.train --epochs 15 --threads 2 ;;
  evaluate) "${RUN[@]}" edge.signs.evaluate ;;
  vn)
    shift
    vids=("$@")
    [ ${#vids[@]} -gt 0 ] || mapfile -t vids < <(ls "$FOOTAGE"/*.mp4)
    for v in "${vids[@]}"; do
      name=$(basename "$v" .mp4)
      [ -s "$SIGNS_DIR/runs/vn/$name.announce.json" ] && continue
      "${RUN[@]}" edge.signs.run_video "/footage/$name.mp4" --out-dir /data/signs/runs/vn \
        --fps "${SIGNS_FPS:-3}" --duration "${SIGNS_VN_MAX_S:-300}"
    done ;;
  *) echo "usage: $0 export|prepare|train|evaluate|vn" >&2; exit 2 ;;
esac
