# Image for the sign pipeline: linux/arm64, CPU only.   docker build --platform linux/arm64 -t signs-perception edge/signs
# Versions are those the evaluation used (torch 2.5.1 CPU, onnxruntime 1.20.1, numpy 1.26.4, opencv 4.10, ultralytics 8.4.150).
FROM python:3.11-slim
RUN pip install --no-cache-dir torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir onnxruntime==1.20.1 numpy==1.26.4 opencv-python-headless==4.10.0.84 matplotlib==3.9.2 \
 && pip install --no-cache-dir --no-deps ultralytics==8.4.150 ultralytics-thop==2.0.18 \
 && pip install --no-cache-dir polars==1.17.1 requests==2.32.3 cloudpickle==3.1.1 filelock==3.16.1 onnxslim==0.1.48 \
      pyyaml scipy pillow
ENV YOLO_CONFIG_DIR=/tmp/ultralytics MPLCONFIGDIR=/tmp/mpl
# Code is mounted read-only at /repo, the detector weights at /lane (read-only), data at /data.
WORKDIR /repo
