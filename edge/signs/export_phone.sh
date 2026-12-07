#!/usr/bin/env bash
# Sign reader -> Core ML + NCNN, verified. Output in $SIGNS_DIR/models/phone (never into ios/ or android/).
#   edge/signs/export_phone.sh        # everything: ~ a few minutes (Core ML conversion is amd64-emulated)
# Torch/onnx/coremltools/pnnx run in Docker, one container at a time, 4 CPUs; the Core ML prediction check runs on the
# Mac in a throwaway venv with only coremltools + pillow + numpy.
set -euo pipefail
cd "$(dirname "$0")/../.."
SIGNS_DIR=${SIGNS_DIR:-"data/signs"}
VENV=${COREML_CHECK_VENV:?set COREML_CHECK_VENV to a venv with coremltools, pillow and numpy}
OUT="$SIGNS_DIR/models/phone"
docker image inspect signs-perception >/dev/null 2>&1 || docker build --platform linux/arm64 -t signs-perception edge/signs
docker image inspect signs-coreml >/dev/null 2>&1 \
  || { echo "build an amd64 image named signs-coreml with torch, onnx, coremltools (versions not recorded: unverified) first" >&2; exit 1; }
docker image inspect signs-ncnn >/dev/null 2>&1 \
  || printf 'FROM signs-perception\nRUN pip install --no-cache-dir pnnx ncnn\n' | docker build -t signs-ncnn -
run() {  # run IMAGE STAGE
  docker run --rm --cpus 4 --memory 8g -v "$PWD":/repo:ro -v "$SIGNS_DIR":/data/signs -w /repo \
    -e PYTHONPATH=/repo -e PYTHONDONTWRITEBYTECODE=1 "$1" python -W ignore -m edge.signs.export_phone "$2"
}
run signs-ncnn reference
run signs-ncnn ncnn
run signs-coreml coreml
if [ ! -x "$VENV/bin/python" ]; then
  # python 3.12: coremltools has no native libs for 3.15
  /opt/homebrew/bin/python3.12 -m venv "$VENV" && "$VENV/bin/pip" install -q coremltools pillow numpy
fi
"$VENV/bin/python" edge/signs/export_phone.py check-coreml --out "$OUT" || echo "Core ML Mac check failed (see above)"
python3 edge/signs/export_phone.py manifest --out "$OUT" --models "$SIGNS_DIR/models"
echo "done: $OUT"
