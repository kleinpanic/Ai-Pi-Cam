#!/usr/bin/env bash
# Camera-required. Runs the Ai-Pi-Cam appliance on the Pi with live TFLite detection.
# Prerequisites:
#   1. bash scripts/bootstrap_pi.sh   (apt: picamera2, libcamera, opencv, rpicam-apps)
#   2. bash scripts/fetch_models.sh   (downloads ssd_mobilenet_v2_coco_quant_postprocess.tflite)
# Usage:
#   bash scripts/run_tflite_detection.sh
#   AIPICAM_CONFIG=/path/to/custom.yaml bash scripts/run_tflite_detection.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
VENV_PYTHON="${PROJECT_ROOT}/.venv/bin/python3"

# Gate 1: venv must exist
if [ ! -x "${VENV_PYTHON}" ]; then
    echo "ERROR: venv not found — run scripts/bootstrap_pi.sh first" >&2
    exit 1
fi

# Gate 2: default model must exist (fast check; app validates the configured path at startup)
DEFAULT_MODEL="${PROJECT_ROOT}/models/ssd_mobilenet_v2_coco_quant_postprocess.tflite"
if [ ! -f "${DEFAULT_MODEL}" ]; then
    echo "Model not found — run scripts/fetch_models.sh first" >&2
    echo "  Expected: ${DEFAULT_MODEL}" >&2
    exit 1
fi

# Set config path if not already provided
export AIPICAM_CONFIG="${AIPICAM_CONFIG:-${PROJECT_ROOT}/config/examples/config.example.yaml}"

# src-layout: the package lives under src/ and is not pip-installed — put it on the import path.
export PYTHONPATH="${PROJECT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

exec "${VENV_PYTHON}" -m ai_pi_cam "$@"
