#!/usr/bin/env bash
# Ai-Pi-Cam — YoloCam Adapter (documented pointer, NOT a runner of upstream code)
#
# This script is a DOCUMENTED ADAPTER. It does NOT execute, clone, or import any
# YoloCam upstream code. YoloCam (github.com/Qengineering/YoloCam) ships as a
# pre-flashed Raspberry Pi OS image, not as a pip-installable Python package.
# It is an upstream reference for this project's appliance-layer concepts only.
#
# See docs/YOLOCAM.md        — full concept mapping: what was borrowed, what was changed.
# See third_party/README.md  — external-clone and vendoring policy.
# See scripts/run_tflite_detection.sh — this project's own live detection appliance.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

cat <<'EOF'
Ai-Pi-Cam — YoloCam Adapter
=============================

YoloCam is an UPSTREAM REFERENCE, not a dependency of this project.
  Source: https://github.com/Qengineering/YoloCam
  Doc:    docs/YOLOCAM.md  (feature mapping + what was changed)
  Policy: third_party/README.md  (external-clone policy)

YoloCam ships as a pre-flashed Raspberry Pi OS image and cannot be
run from a script in this repo. Its pipeline (C++ / nginx / HLS) is
separate from this project's Python + Flask MJPEG appliance.

To run THIS PROJECT's live TFLite detection appliance:
  bash scripts/run_tflite_detection.sh

To explore YoloCam upstream (read their README — they distribute a
Pi OS image, not source code):
  git clone https://github.com/Qengineering/YoloCam /tmp/YoloCam

EOF

exit 0
