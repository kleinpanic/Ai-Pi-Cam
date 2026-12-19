#!/usr/bin/env bash
# Download TFLite model weights to models/ directory.
# Safe to re-run: skips files that already exist.
# Verified URLs (2026-06-16 / 2026-06-17):
#   ssd_mobilenet_v2_coco_quant_postprocess.tflite — ~6.2 MB SSD-MobileNet v2 quantised INT8
#   efficientdet_lite0_320_ptq.tflite              — ~4.6 MB EfficientDet-Lite0 quantised INT8
#   palm_detection_lite.tflite                     — ~2.0 MB BlazePalm palm detector (float32)
#   hand_landmark_lite.tflite                      — ~2.1 MB MediaPipe hand landmarks (float32)
#   blaze_face_short_range.tflite                  — 229,746 B BlazeFace short-range face detector (float16)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODELS_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)/models"

mkdir -p "${MODELS_DIR}"

SSD_URL="https://raw.githubusercontent.com/google-coral/test_data/master/ssd_mobilenet_v2_coco_quant_postprocess.tflite"
EFFDET_URL="https://raw.githubusercontent.com/google-coral/test_data/master/efficientdet_lite0_320_ptq.tflite"
PALM_URL="https://storage.googleapis.com/mediapipe-assets/palm_detection_lite.tflite"
HAND_LM_URL="https://storage.googleapis.com/mediapipe-assets/hand_landmark_lite.tflite"
FACE_URL="https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/latest/blaze_face_short_range.tflite"

fetch_if_missing() {
    local url="$1"
    local dest
    dest="${MODELS_DIR}/$(basename "$url")"
    if [ -f "${dest}" ]; then
        echo "Already present: $(basename "${dest}")"
    else
        echo "Downloading: $(basename "${dest}")"
        curl -fSL --progress-bar "${url}" -o "${dest}"
    fi
}

fetch_if_missing "${SSD_URL}"
fetch_if_missing "${EFFDET_URL}"
fetch_if_missing "${PALM_URL}"
fetch_if_missing "${HAND_LM_URL}"
fetch_if_missing "${FACE_URL}"

echo "Models ready in ${MODELS_DIR}"
