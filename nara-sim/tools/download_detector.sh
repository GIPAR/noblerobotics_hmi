#!/usr/bin/env bash
set -euo pipefail
NARA_MODEL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/models"
mkdir -p "$NARA_MODEL_DIR"
NARA_MODEL_TMP="$(mktemp "$NARA_MODEL_DIR/yolox.XXXXXX")"
trap 'rm -f "$NARA_MODEL_TMP"' EXIT
curl -fL --retry 2 'https://huggingface.co/opencv/opencv_zoo/resolve/main/models/object_detection_yolox/object_detection_yolox_2022nov.onnx' -o "$NARA_MODEL_TMP"
printf '%s  %s\n' c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063 "$NARA_MODEL_TMP" | sha256sum --check
mv "$NARA_MODEL_TMP" "$NARA_MODEL_DIR/yolox_s.onnx"
