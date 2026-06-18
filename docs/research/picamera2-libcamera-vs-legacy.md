---
topic: picamera2 / libcamera vs legacy picamera — venv strategy and capture patterns
checked: 2026-06-16
confidence: HIGH
requirement: DOC-04
---

<!-- [DOC-04] -->

## Summary

picamera2 is the official modern Pi camera library for Bookworm/trixie, built on libcamera. It is
apt-only — there is no pip `libcamera` package, so a plain isolated venv cannot import it. The
required venv strategy is `python3 -m venv --system-site-packages`, which inherits the apt-installed
`python3-picamera2` and `python3-libcamera` bindings. The legacy `picamera` (v1) does not work on
Bookworm/trixie because the firmware camera interface it depended on was removed.

## Key Findings

- **apt versions on eulerpi4 (verified 2026-06-16)**:
  - `python3-picamera2` = `0.3.34-1`
  - `python3-libcamera` = `0.7.0+rpt20260205-1`
- **No pip libcamera**: `libcamera` Python bindings are built against the system interpreter by the
  apt package. No PyPI equivalent exists. `pip install picamera2` may appear to succeed but will
  fail at runtime with `ModuleNotFoundError: No module named 'libcamera'`.
- **Required venv strategy**: `python3 -m venv --system-site-packages .venv` — inherits apt
  picamera2/libcamera/numpy/opencv. Then `pip install ai-edge-litert flask python-dotenv` on top.
- **Do NOT pip-install picamera2 inside the venv**: it shadows the apt build and breaks against the
  apt libcamera ABI bindings. Keep picamera2 apt-only.
- **PEP 668 (externally-managed)**: Trixie/Bookworm block bare `pip install` outside a venv.
  A venv is mandatory regardless of the `--system-site-packages` requirement.
- **Legacy `picamera` (v1)**: does not work on Bookworm/trixie — the firmware camera interface
  (`/dev/vcsm`, `start_x=1`) was removed. Any tutorial that uses `import picamera` is targeting
  Bullseye or older and must not be followed.
- **Dual-stream config** (capture loop standard pattern):
  - `main`: RGB888, full resolution — for display/annotation/web streaming
  - `lores`: YUV420 (forced by VC4 hardware — cannot configure lores as RGB) — for inference
  - Both streams come from the same sensor frame via picamera2 dual-stream; the detector and the
    web view never each open the camera.
  - Source: `raspberrypi/picamera2` issues #549/#1085 (multi-stream config), #335 (single-instance constraint).
- **Single-instance constraint**: only one `Picamera2()` object per process. All consumers
  (detector, preview, MJPEG server, event recorder) must be read-only users of a shared
  `LatestFrame` buffer populated by the single `CameraSource` owner.
- **BGR/RGB contract**: picamera2 `main` in `RGB888` format returns RGB (not BGR). OpenCV `imshow`
  and video encoders expect BGR. Convert explicitly with `cv2.cvtColor` at the display boundary;
  feed RGB to the LiteRT model.

## Sources

- `https://github.com/raspberrypi/picamera2` — README (apt-recommended install, `--system-site-packages` venv requirement), library manual (dual-stream config, lores YUV constraint)
- `raspberrypi/picamera2` issue #549, #1085 — multi-stream configuration verified
- `raspberrypi/picamera2` issue #335 — single `Picamera2` instance constraint
- `raspberrypi/picamera2` issues #260, #843, #848 — BGR/RGB format confusion (RGB888/XBGR8888)
- `https://github.com/raspberrypi/picamera2/blob/main/examples/mjpeg_server.py` — `JpegEncoder` + `StreamingOutput` pattern, hardware-encoder variant for Pi 4
- `raspberrypi/picamera2` issues #446, #341, #503 — venv / libcamera bindings: must use `--system-site-packages`
- Target Pi `apt-cache policy python3-picamera2` and `python3-libcamera`, 2026-06-16 (version pins verified)
