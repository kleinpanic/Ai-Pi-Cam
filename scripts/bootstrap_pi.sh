#!/usr/bin/env bash
# Bootstrap script for Ai-Pi-Cam on Raspberry Pi 4.
# Target: Debian 13 trixie, Python 3.13.5, aarch64.
# Run this ONCE on a fresh Pi after cloning the repo.
# Idempotent: safe to run again if something was interrupted.
# This is the ONLY place apt/system changes happen — never run apt from other scripts.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
VENV_DIR="${PROJECT_ROOT}/.venv"

echo "=== Stage 1: apt camera + vision stack ==="
# CRITICAL pin (verified on trixie 2026-06-17): the Raspberry Pi apt repo ships the
# libcamera Python bindings WITH the VC4/OV5647 IPA tuning files; Debian's repo ships
# libcamera 0.4.0 WITHOUT the Pi IPA. The default trixie pin priorities favour Debian
# (990) over the Pi repo (400) and the stock `libcamera*` pin glob does NOT match
# `python3-libcamera`/`python3-picamera2` — so without this, apt installs Debian's
# IPA-less bindings and picamera2 fails with "Failed to load a suitable IPA library".
# This pin forces the python bindings (and matching libcamera0.7) from the Pi repo.
sudo tee /etc/apt/preferences.d/90-rpi-picamera >/dev/null <<'PIN'
Package: python3-libcamera python3-picamera2 libcamera0.7
Pin: origin archive.raspberrypi.com
Pin-Priority: 1001
PIN

# Update package lists before installing.
# shellcheck disable=SC2312
sudo apt-get update

# Install camera stack and prebuilt OpenCV.
#   python3-picamera2    — modern Pi camera API built on libcamera (apt-only; no pip equivalent)
#   python3-libcamera    — libcamera Python bindings (apt-only; inherited by venv via --system-site-packages)
#   python3-opencv       — OpenCV + NumPy, prebuilt against system libs; inherited by venv
#   ffmpeg               — muxes H264 into playable .mp4 event clips (picamera2 FfmpegOutput)
#
# NOTE 1: python3-opencv and python3-numpy from apt are NOT in requirements.txt.
#   They are inherited via --system-site-packages. Do not pip install them into the venv.
# NOTE 2: rpicam-apps (rpicam-hello/still/vid) ships PRE-INSTALLED on Raspberry Pi OS.
#   We intentionally do NOT list it here — forcing its upgrade on trixie can hit a
#   broken rpicam-apps-encoder ↔ libavdevice61 dependency conflict. The pin above lets
#   apt pull the consistent Pi libcamera 0.7.x set (which upgrades rpicam-apps cleanly
#   as a dependency when needed). Verify rpicam-hello works: `rpicam-hello --list-cameras`.
sudo apt-get install -y --no-install-recommends \
    python3-picamera2 \
    python3-libcamera \
    python3-opencv \
    ffmpeg

echo "apt camera + vision stack: OK"
echo "Verifying picamera2 can see the camera (loads the VC4 IPA)..."
python3 -c "from picamera2 import Picamera2; assert Picamera2.global_camera_info(), 'no camera detected'; print('picamera2 sees:', Picamera2.global_camera_info()[0].get('Model'))" \
    || { echo "ERROR: picamera2 cannot access the camera — check the libcamera IPA / camera ribbon" >&2; exit 1; }

echo "=== Stage 2: create --system-site-packages venv ==="
# CRITICAL: --system-site-packages allows the venv to import apt-installed
# picamera2 and libcamera Python bindings. These are NOT available via pip.
# Never use a plain (isolated) venv — `import picamera2` will fail.
# Never run `pip install picamera2` — it shadows the apt build and breaks
# against the apt libcamera bindings.
if [ -d "${VENV_DIR}" ]; then
    echo "Venv already exists at ${VENV_DIR} — skipping creation."
else
    python3 -m venv --system-site-packages "${VENV_DIR}"
    echo "Venv created at ${VENV_DIR}"
fi

# Activate the venv for the remaining stages of this script.
# shellcheck source=/dev/null
. "${VENV_DIR}/bin/activate"
echo "venv activated: OK"

echo "=== Stage 3: pip install into venv ==="
# Upgrade pip inside the venv to avoid resolver bugs on older bundled pip.
pip install --upgrade pip

# Install pip-only deps from requirements.txt:
#   ai-edge-litert  — LiteRT runtime, successor to frozen tflite-runtime.
#                     ONLY runtime with a Python 3.13 aarch64 wheel (cp313-manylinux_2_27).
#                     Import: from ai_edge_litert.interpreter import Interpreter
#                     (drop-in replacement for tflite_runtime.interpreter.Interpreter)
#   flask           — LAN MJPEG web live-view server
#   python-dotenv   — .env overlay for config/secrets
pip install -r "${PROJECT_ROOT}/requirements.txt"
echo "pip install (runtime): OK"

# Dev/test deps (pytest) so scripts/verify_host.sh Step 3 can run the host-safe
# test suite on a fresh Pi. Test-only — not required for the appliance to run.
if [ -f "${PROJECT_ROOT}/requirements-dev.txt" ]; then
    pip install -r "${PROJECT_ROOT}/requirements-dev.txt"
    echo "pip install (dev): OK"
fi

echo "=== Post-install validation ==="
# Verify ai-edge-litert is present in the venv.
PIP_FREEZE="$(pip freeze)"
if ! grep -qi 'ai.edge.litert' <<<"${PIP_FREEZE}"; then
    echo "ERROR: ai-edge-litert not found in venv" >&2
    exit 1
fi
echo "ai-edge-litert: present"

# Reject tflite-runtime — it has no cp313 wheel and must never appear here.
if grep -qi 'tflite.runtime' <<<"${PIP_FREEZE}"; then
    echo "ERROR: tflite-runtime must not be installed (frozen at 2.14.0, no cp313 wheel)" >&2
    exit 1
fi
echo "tflite-runtime: absent (correct)"

echo ""
echo "Bootstrap complete. Venv at ${VENV_DIR}"
echo "To activate: . .venv/bin/activate"
echo "Pi-only camera checks: bash scripts/check_camera.sh (Phase 2)"
