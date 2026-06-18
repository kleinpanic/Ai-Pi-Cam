# Raspberry Pi 4 Setup Guide

[Pi-required] Verified on: Debian 13 trixie, Python 3.13.5, aarch64 (`uname -m`), OV5647 camera, board eulerpi4. Checked 2026-06-17.

This document covers the exact software stack, why it is structured the way it is, and how to verify each layer.

---

## Verified Stack

| Component | Version | Source |
|-----------|---------|--------|
| OS | Raspberry Pi OS Trixie (Debian 13), 64-bit | apt |
| Kernel | 6.6.47+rpt-rpi-v8, aarch64 | kernel |
| Python | 3.13.5 | system |
| `python3-picamera2` | 0.3.34-1 | apt |
| `python3-libcamera` | 0.7.0+rpt20260205-1 | apt |
| `python3-opencv` | 4.10.0 | apt |
| `ai-edge-litert` | 2.1.5 | pip (cp313 aarch64 manylinux_2_27 wheel) |
| `flask` | 3.x | pip |
| `python-dotenv` | 1.x | pip |
| Camera config path | `/boot/firmware/config.txt` | trixie-specific |
| Camera CLI | `rpicam-*` | apt `rpicam-apps` |

---

## Why --system-site-packages

[implemented-here]

The `python3-libcamera` and `python3-picamera2` packages are **apt-only**. No pip package for `libcamera` exists. A plain (isolated) Python venv cannot see apt-installed packages, so `import picamera2` will raise `ModuleNotFoundError`.

The `--system-site-packages` flag creates a venv that inherits all apt-installed Python packages alongside pip-installed ones. This is the approach documented by the Raspberry Pi Foundation for picamera2. [upstream-reference]

**Never run `pip install picamera2` inside the venv.** Doing so would shadow the apt-built `picamera2` with a pip-built version compiled against different libcamera headers, breaking the camera binding.

---

## Bootstrap Walkthrough

[implemented-here]

`scripts/bootstrap_pi.sh` runs in three explicit stages. You call it once; it is idempotent (safe to re-run if interrupted).

### Stage 1: apt camera + vision stack

```bash
sudo apt-get update
sudo apt-get install -y --no-install-recommends \
    python3-picamera2 \
    python3-libcamera \
    python3-opencv \
    rpicam-apps
```

Installs the camera stack and prebuilt OpenCV. `rpicam-apps` provides `rpicam-hello`, `rpicam-still`, and `rpicam-vid` — the trixie-era replacements for the removed `libcamera-apps` package.

### Stage 2: Create `--system-site-packages` venv

```bash
python3 -m venv --system-site-packages .venv
```

Creates `.venv/` at the project root. Skips creation if `.venv/` already exists.

### Stage 3: pip install into venv + validation

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

`requirements.txt` contains only the pip-only deps: `ai-edge-litert`, `flask`, `python-dotenv`. It does NOT list `picamera2`, `libcamera`, `opencv-python`, or `numpy` — those are inherited from apt via Stage 2.

After pip install, the script validates that:
- `ai-edge-litert` is present in the venv (`pip freeze | grep ai.edge.litert`)
- `tflite-runtime` is absent (it has no cp313 wheel and must not appear)

---

## Verifying the Stack

**Host-safe (run on any machine, no Pi or camera required):**

[implemented-here]

```bash
bash scripts/verify_host.sh
```

Checks shell syntax on scripts, Python compile for `src/`, runs the host-safe pytest suite (tests/), and validates that `requirements.txt` contains no apt-only or dead packages. Exit 0 = all clear.

**Pi-only, post-bootstrap (requires Pi, no camera needed):**

[Pi-required]

```bash
.venv/bin/python3 -c "from ai_edge_litert.interpreter import Interpreter; print('litert ok')"
```

Verifies the LiteRT runtime is importable inside the project venv.

**Pi-only, camera-required:**

[Pi-required]

```bash
bash scripts/check_camera.sh
```

Runs three ordered checks: `rpicam-hello --list-cameras` (OV5647 sensor detected), `picamera2` import in venv, and a 640x480 JPEG still capture with JPEG header validation.

---

## What NOT to Do

[implemented-here]

- **Do not `pip install tflite-runtime`** — it is frozen at version 2.14.0 (October 2023) with no Python 3.12 or 3.13 wheel. It will not install on this Pi's Python 3.13. Use `ai-edge-litert` instead.
- **Do not `pip install picamera2`** inside the venv — it shadows the apt build against incompatible libcamera headers and breaks camera capture.
- **Do not create a plain venv without `--system-site-packages`** — `import picamera2` and `import libcamera` will both fail since they are apt-only packages.
- **Do not edit `/boot/config.txt`** — on trixie that file is a 91-byte stub. The real config is at `/boot/firmware/config.txt`. Verify: `wc -c /boot/config.txt` returns ~91. The correct camera setting (`camera_auto_detect=1`) lives in `/boot/firmware/config.txt`.
- **Do not use `raspistill` or `raspivid`** — those tools were removed with the legacy firmware camera stack. The replacement commands are `rpicam-still` and `rpicam-vid`.

---

## Python Package Strategy

[implemented-here]

| Package | Managed by | Install command | Why |
|---------|-----------|-----------------|-----|
| `python3-picamera2` | apt | `sudo apt-get install python3-picamera2` | apt-only; no pip package |
| `python3-libcamera` | apt | `sudo apt-get install python3-libcamera` | apt-only; no pip package |
| `python3-opencv` | apt | `sudo apt-get install python3-opencv` | prebuilt against system libs; zero compile risk on ARM |
| `numpy` | apt (inherited) | (installed as picamera2/opencv dep) | ABI must match apt picamera2/opencv |
| `ai-edge-litert` | pip (in venv) | `pip install ai-edge-litert` | only LiteRT runtime with a cp313 aarch64 wheel |
| `flask` | pip (in venv) | `pip install flask` | not in apt at required version |
| `python-dotenv` | pip (in venv) | `pip install python-dotenv` | not needed as apt |

The apt packages are inherited by the venv automatically via `--system-site-packages`. Never pip-upgrade `numpy` or `opencv-python*` inside the venv — doing so risks ABI mismatches with the apt `picamera2` and `python3-opencv` builds.
