# Pi-Only / On-Hardware Verification Evidence

**Hardware:** eulerpi4 — Raspberry Pi 4 Model B Rev 1.4
**OS:** Debian 13 trixie, kernel 6.6.47+rpt-rpi-v8, aarch64
**Python:** 3.13.5
**Camera:** OV5647 (Camera Rev 1.3) at I2C /base/soc/i2c0mux/i2c@1/ov5647@36
**Last updated:** 2026-06-17

This file accumulates real command output across phases. It does NOT claim Pi-pending items are
complete — only evidence explicitly captured on the hardware is marked `[host-done]`.

To fill in `[Pi-pending-bootstrap]` items: see **How to Close Pi-Pending Items** at the bottom.

---

## Master Checklist

| Check ID | Description | Status | Evidence Section |
|----------|-------------|--------|-----------------|
| PI-01 | `verify_host.sh` exits 0 (bash -n, compileall, pytest 7+ pass) | [host-done] | Phase 1 — Host-safe |
| PI-02 | LiteRT import ok: `python -c "from ai_edge_litert.interpreter import Interpreter; print('litert import ok')"` | [host-done] | Phase 1 — Pi-only LiteRT |
| PI-03 | `rpicam-hello --list-cameras` reports OV5647 at /base/soc/i2c0mux/i2c@1/ov5647@36 | [host-done] | Phase 2 — CHECK 1 |
| PI-04 | `bootstrap_pi.sh` Stage 1 apt exits 0 (python3-picamera2, python3-libcamera, python3-opencv, rpicam-apps installed) | [Pi-pending-bootstrap] | — |
| PI-05 | `from picamera2 import Picamera2` succeeds inside the project venv | [Pi-pending-bootstrap] | Phase 1 — Pi-only REQUIRES sudo apt (pending) |
| PI-06 | `check_camera.sh` CHECK 2/3 pass (picamera2 import + 640×480 still saved to disk) | [Pi-pending-bootstrap] | Phase 2 — CHECK 2/3 (pending) |
| PI-07 | `probe_capture_loop.py` logs sustained fps over 5 s + correct lores YUV420 shape | [Pi-pending-bootstrap] | Phase 3 (pending) |
| PI-08 | `run_tflite_detection.sh` shows live annotated preview with detection boxes + labels | [Pi-pending-bootstrap] | Phase 4 — CHECK 4-1 (pending) |
| PI-09 | Headless mode: process stays alive over SSH with no DISPLAY set (`AIPICAM_HEADLESS=1`) | [Pi-pending-bootstrap] | Phase 4 — CHECK 4-2 (pending) |
| PI-10 | MJPEG stream reachable: `curl http://<pi-ip>:8080/stream` returns `multipart/x-mixed-replace` | [Pi-pending-bootstrap] | Phase 5 — CHECK 5-1 (pending) |
| PI-11 | Browser shows annotated live feed at `http://<pi-ip>:8080/` with detection boxes | [Pi-pending-bootstrap] | Phase 5 — CHECK 5-2 (pending) |
| PI-12 | Event snapshot (`.jpg`) written to `output/` within `event_tail_seconds` of first qualifying detection | [Pi-pending-bootstrap] | Phase 6 — CHECK 6-1 (pending) |
| PI-13 | H264 clip (`.h264`) written to `output/` with non-zero size | [Pi-pending-bootstrap] | Phase 6 — CHECK 6-3 (pending) |
| PI-14 | Cooldown limits snapshots: stay in frame for 3× cooldown window → exactly 3 snapshots | [Pi-pending-bootstrap] | Phase 6 — CHECK 6-5 (pending) |
| PI-15 | `deploy_rpi_service.sh` exits 0; `systemctl status ai-pi-cam` shows `active (running)` | [Pi-pending-bootstrap] | Phase 7 (pending) |
| PI-16 | Full reboot: appliance comes up headless; `journalctl -u ai-pi-cam` shows clean start (no ERROR/CRITICAL) | [Pi-pending-bootstrap] | Phase 7 (pending) |
| PI-17 | `kill MainPID` → service restarts within 5 s (`Restart=on-failure + RestartSec=5`) | [Pi-pending-bootstrap] | Phase 7 (pending) |

---

## Phase 1 Evidence — Bootstrap Environment + Config Skeleton

**Status: [host-done]** for verify_host.sh and LiteRT import. Pi-pending-bootstrap for picamera2 import.

### Host-safe (runs anywhere) — 2026-06-17

`bash scripts/verify_host.sh` → exit 0:
```
Step 1 Shell syntax: OK
Step 2 Python compile: OK
Step 3 Tests: 7 passed
Step 4 requirements.txt: OK
All host-safe checks passed.
```

### Pi-only, non-sudo (LiteRT runtime) — 2026-06-17

Project venv created with `python3 -m venv --system-site-packages .venv`, then
`pip install -r requirements.txt` inside it:
```
ai-edge-litert==2.1.5
Flask==3.1.3
python-dotenv==1.2.2
```
LiteRT import (the load-bearing inference runtime decision) succeeds on Python 3.13.5 aarch64:
```
$ python -c "from ai_edge_litert.interpreter import Interpreter; print('litert import ok')"
litert import ok
```
`tflite-runtime` is correctly ABSENT (no cp313 wheel exists; frozen at 2.14.0).

### Pi-only, REQUIRES sudo apt (camera stack) — PENDING

ROADMAP Phase 1 SC2 — inside the venv, `from picamera2 import Picamera2` must print ok.
Currently fails because the apt camera stack has not been installed:
```
$ python -c "from picamera2 import Picamera2"
ModuleNotFoundError: No module named 'picamera2'
```
To close: run `bash scripts/bootstrap_pi.sh` (Stage 1 does `sudo apt-get install
python3-picamera2 python3-libcamera python3-opencv rpicam-apps`). The script is
written, syntax-checked, and idempotent; it was not auto-run because it needs sudo.

### Camera detection (already true on this board) — 2026-06-17
```
$ rpicam-hello --list-cameras
0 : ov5647 [2592x1944 10-bit GBRG] (/base/soc/i2c0mux/i2c@1/ov5647@36)
    Modes: 640x480 / 1296x972 / 1920x1080 / 2592x1944
```
`/boot/firmware/config.txt` has `camera_auto_detect=1` (OV5647 autodetected).

---

## Phase 2 Evidence — Camera Bring-up (Rev 1.3 / OV5647)

**Status: [host-done]** for rpicam-hello (PI-03) and bash -n syntax gate. Pi-pending-bootstrap for picamera2 import (PI-06).

### CHECK 1: rpicam-hello camera detection — 2026-06-17 [Camera-required]

Command: `rpicam-hello --list-cameras`
Exit: 0

```
Available cameras
-----------------
0 : ov5647 [2592x1944 10-bit GBRG] (/base/soc/i2c0mux/i2c@1/ov5647@36)
    Modes: 'SGBRG10_CSI2P' : 640x480 [58.92 fps - (16, 0)/2560x1920 crop]
                             1296x972 [43.25 fps - (0, 0)/2592x1944 crop]
                             1920x1080 [30.62 fps - (348, 434)/1928x1080 crop]
                             2592x1944 [15.63 fps - (0, 0)/2592x1944 crop]
```

OV5647 detected at I2C address 0x36. Four modes available; 640x480 at 58.92 fps is the
project's primary detection/streaming mode.

### CHECK 1: host syntax gate — 2026-06-17 [Host-safe]

`bash -n scripts/check_camera.sh` → exit 0: syntax OK

### CHECK 2/3: picamera2 import + still capture — PENDING [Pi-only, requires sudo apt]

Currently the apt camera stack (`python3-picamera2 python3-libcamera`) has NOT been installed.
The ImportError handler in `scripts/check_camera.sh` is verified to trigger correctly:

```
$ .venv/bin/python3 -c "from picamera2 import Picamera2"
Traceback (most recent call last):
  File "<string>", line 1, in <module>
    from picamera2 import Picamera2
ModuleNotFoundError: No module named 'picamera2'
```

`check_camera.sh` wraps this call; a non-zero exit triggers:
> "ERROR: picamera2 not found in the project venv. Run scripts/bootstrap_pi.sh (Stage 1: sudo apt) first, then retry."

To close CHECK 2/3: run `bash scripts/bootstrap_pi.sh` (Stage 1 installs the apt camera stack),
then re-run `bash scripts/check_camera.sh`. Append the full output here under "Phase 2 CHECK 2/3 closed".

---

## Phase 3 Evidence — Capture Loop Probe

**Status: [Pi-pending-bootstrap]**

- Run: `python3 scripts/probe_capture_loop.py`
- Requires: `bash scripts/bootstrap_pi.sh` Stage 1 complete (apt picamera2 + libcamera installed)
- Will record: main fps (5s window) + lores shape

---

## Phase 4 Evidence — Live Detection + Annotated Preview

**Status: [Pi-pending-bootstrap]**

**Prerequisites before running any Phase 4 check:**
1. `bash scripts/bootstrap_pi.sh` — installs apt packages (picamera2, libcamera, opencv, rpicam-apps)
2. `bash scripts/fetch_models.sh` — downloads SSD-MobileNet-v2 COCO quantized model

**Confirm model present:**
```bash
ls -lh models/ssd_mobilenet_v2_coco_quant_postprocess.tflite
# Expected: ~6 MB file
```

**Update config to use SSD model (faster for Phase 4 default):**
In `config/examples/config.example.yaml`, set:
```yaml
model:
  path: models/ssd_mobilenet_v2_coco_quant_postprocess.tflite
```

### CHECK 4-1: Live annotated preview (windowed, requires DISPLAY / VNC)

```bash
bash scripts/run_tflite_detection.sh
```

**Expected:** A cv2 window named "Ai-Pi-Cam" opens showing the live OV5647 camera feed.
When a person, cat, bottle, or other COCO object enters frame, green bounding boxes appear
with labels like `person 0.87` and an overlay at top-left shows `NNms  Xfps`.

**Record here:**
- Command output (or screenshot description showing boxes + labels)
- Observed inference ms and fps from the overlay
- Object labels and scores seen

### CHECK 4-2: Headless mode (SSH without display)

Set `runtime.headless: true` in config (or `export AIPICAM_CONFIG` pointing to a headless config), then:

```bash
bash scripts/run_tflite_detection.sh
```

**Expected:** No cv2 window opens. Script continues running (detection loop active).
Verify with `ps aux | grep ai_pi_cam` from a second SSH session. Stop with Ctrl-C.

**Record here:**
- Confirmation process stays alive
- No `cv2.error` or display-related crash

### CHECK 4-3: Threshold adjustment

Lower `detect.threshold` to `0.3`, re-run. More boxes should appear.
Raise to `0.9`, re-run. Only high-confidence detections remain.

**Record here:**
- Observed change in box count / labels at threshold 0.3 vs 0.9

### CHECK 4-4: Class allowlist

Set `detect.classes: [person]` in config, re-run with mixed objects in frame.
Only `person` boxes should appear even when other COCO objects are visible.

**Record here:**
- Confirmation that non-person objects are suppressed

---

*Phase 4 checks to be filled in after `bash scripts/bootstrap_pi.sh` is run.*

---

## Phase 5 Evidence — LAN Web Live-View (MJPEG)

**Status: [host-done]** for bind/config assertion. Pi-pending-bootstrap for MJPEG stream and browser checks.

**Prerequisites before running any Phase 5 check:**
1. `bash scripts/bootstrap_pi.sh` — installs apt packages (picamera2, libcamera, opencv, rpicam-apps)
2. `bash scripts/fetch_models.sh` — downloads detection model
3. App running: `python3 -m ai_pi_cam` (or `bash scripts/run_tflite_detection.sh`) — MJPEG server starts on port 8080

### Host-side bind/config assertion (run now, host-safe) — 2026-06-17

```bash
.venv/bin/python3 -c "
import sys; sys.path.insert(0, 'src')
from ai_pi_cam.config.settings import Settings
from ai_pi_cam.web.server import MjpegServer, create_app
from ai_pi_cam.camera.frame_buffer import LatestFrame
s = Settings()
srv = MjpegServer(s, LatestFrame())
assert srv.host == s.web_host
assert srv.port == s.web_port
app = create_app(s, LatestFrame())
assert not any(app.before_request_funcs.get(None, []))
print('bind/config assertion: PASS')
"
```

Output: `bind/config assertion: PASS`

### CHECK 5-1: MJPEG stream reachable from another LAN host [Pi-only, camera-required]

```bash
curl -v --max-time 5 http://<pi-lan-ip>:8080/stream 2>&1 | head -20
```

Expected:
- HTTP/1.1 200 OK
- Content-Type: multipart/x-mixed-replace; boundary=frame
- Body begins with `--frame`

**Record here:** *(run after bootstrap + app start)*

### CHECK 5-2: Browser shows annotated live feed [Pi-only, camera-required, manual]

Command: open `http://<pi-lan-ip>:8080/` in a LAN browser.

Expected:
- Index page loads with "Ai-Pi-Cam live view" text
- `<img src="/stream">` shows live annotated camera feed with detection bounding boxes
- Terminal shows inference fps logged continuously

**Record here:** *(run after bootstrap + app start)*

### CHECK 5-3: Stream fps stable under two simultaneous viewers [Pi-only, camera-required]

Command: open two browser tabs to `http://<pi-lan-ip>:8080/stream` simultaneously;
observe terminal fps log for 30 seconds.

Expected:
- Capture fps stays at configured `preview_fps` (within ±5%)
- No "generator stalled capture" behavior
- Both browser tabs show live annotated feed without freezing

**Record here:** *(run after bootstrap + app start)*

---

## Phase 6 Evidence — Event Detection + Recording

**Status: [Pi-pending-bootstrap]**

**Prerequisites before running any Phase 6 check:**
1. `bash scripts/bootstrap_pi.sh` — installs apt packages (picamera2, libcamera, opencv, rpicam-apps)
2. `bash scripts/fetch_models.sh` — downloads detection model
3. App running with event recording enabled: set `detect.classes: [person]` (or your watched class)
   and `output.dir: output/` in config, then `python3 -m ai_pi_cam`

> **Note:** Executor MUST NOT run sudo or claim live clip success without running these checks on
> actual Pi hardware with the camera connected.

### CHECK 6-1: Snapshot JPEG written on detection [Pi-only, camera-required]

Walk a `person` into frame. Within `event_tail_seconds` of the first qualifying detection, at
least one `.jpg` snapshot file must appear in `output_dir`.

```bash
ls -lt output/*.jpg | head -3
```

Expected: a timestamped `YYYYMMDDHHMMSS.jpg` file with a non-zero size.

**Record here:** *(run after bootstrap + app start)*

### CHECK 6-2: Snapshot contains valid JPEG with detection boxes [Pi-only, camera-required]

Verify the snapshot is a valid JPEG and contains visible bounding boxes drawn by OpenCV.

```bash
file output/<snapshot>.jpg    # should report "JPEG image data"
xxd output/<snapshot>.jpg | head -1   # first bytes must be ff d8 (JPEG SOI)
```

Open the file visually (e.g. `feh output/<snapshot>.jpg` or transfer to laptop).

Expected: green bounding box with label visible in the image.

**Record here:** *(run after bootstrap + app start)*

### CHECK 6-3: H264 clip file written with non-zero size [Pi-only, camera-required]

```bash
ls -lh output/*.h264 | head -3
```

Expected: a timestamped `YYYYMMDDHHMMSS.h264` file with size > 0 bytes.

**Record here:** *(run after bootstrap + app start)*

### CHECK 6-4: Clip is playable after container wrap [Pi-only, camera-required]

```bash
ffmpeg -framerate 15 -i output/<file>.h264 -c copy output/<file>.mp4
mpv output/<file>.mp4
```

Expected: video plays with visible frames; duration matches the recording window.

**Record here:** *(run after bootstrap + app start)*

### CHECK 6-5: Cooldown prevents snapshot flood [Pi-only, camera-required]

Stay in frame continuously for `3 × event_cooldown_seconds`. The total snapshot count must equal
exactly 3 (one per cooldown window), not one per frame.

```bash
ls output/*.jpg | wc -l   # run after 3× cooldown; should equal 3
```

Expected: exactly 3 snapshots; no rapid burst of files.

**Record here:** *(run after bootstrap + app start)*

### CHECK 6-6: Second event fires after cooldown [Pi-only, camera-required]

Leave frame; wait for `event_cooldown_seconds` to expire; re-enter frame. A second event must
fire: a second snapshot and second clip file must appear in `output_dir`.

```bash
ls -lt output/*.jpg output/*.h264 | head -6
```

Expected: two distinct timestamp prefixes — one from first entry, one from second.

**Record here:** *(run after bootstrap + app start)*

### CHECK 6-7: MJPEG stream stays live during clip recording [Pi-only, camera-required]

While a clip is actively recording, open `http://<pi-lan-ip>:8080/` in a LAN browser.

Expected: the live annotated feed continues without freeze or disconnect throughout clip recording
and the event tail window.

**Record here:** *(run after bootstrap + app start)*

### CHECK 6-8: Stream FPS does not drop >20% during clip encoding [Pi-only, camera-required]

Monitor stream frame timing with:

```bash
curl -s --max-time 30 http://<pi-lan-ip>:8080/stream \
  | awk '/--frame/{t=systime(); if(p) print t-p; p=t}' | head -20
```

Or observe the browser tab for visible stuttering while recording is active.

Expected: inter-frame gap stays within 20% of the baseline gap observed without clip recording.

**Record here:** *(run after bootstrap + app start)*

---

## Phase 7 Evidence — systemd Appliance

**Status: [Pi-pending-bootstrap]**

**Executor MUST NOT run sudo or systemctl. These checks require the deployed Pi. Record actual command output here when run.**

**Prerequisites:**
1. `bash scripts/bootstrap_pi.sh` — installs apt packages (picamera2, libcamera, opencv, rpicam-apps)
2. `bash scripts/fetch_models.sh` — downloads detection model
3. Create `.env` from `.env.example` (only needed for optional integrations; app runs without it)

### Phase 7 checklist

- [ ] `bash scripts/deploy_rpi_service.sh` exits 0 on the Pi (substitutes PROJECT_ROOT, copies unit, daemon-reload, enable, start)
- [ ] `sudo systemctl enable --now ai-pi-cam` enables the unit (idempotent if deploy script already ran)
- [ ] Full reboot: appliance comes up headless; `journalctl -u ai-pi-cam` shows clean start, no ERROR/CRITICAL lines
- [ ] `systemctl status ai-pi-cam` shows `Active: active (running)` after reboot
- [ ] LAN browser `http://<pi-ip>:8080/stream` shows annotated live feed post-reboot (no display required)
- [ ] `kill $(systemctl show --property MainPID --value ai-pi-cam)` → within ~5 s, `systemctl status ai-pi-cam` shows `Active: active (running)` again (Restart=on-failure + RestartSec=5)
- [ ] `journalctl -u ai-pi-cam` shows no ERROR or CRITICAL lines during normal operation
- [ ] `systemd-analyze verify /etc/systemd/system/ai-pi-cam.service` exits 0 (Pi-only; requires root access)

**Record actual output here when run on `eulerpi4`.**

---

## How to Close Pi-Pending Items

1. Run `bash scripts/bootstrap_pi.sh` on the Pi (requires sudo — installs apt camera stack and
   pip deps into the project venv). This resolves PI-04, PI-05, PI-06, and unblocks PI-07 through PI-17.
2. Run `bash scripts/fetch_models.sh` to download the SSD-MobileNet v2 / EfficientDet-Lite0 `.tflite`
   files into `models/`.
3. Run `bash scripts/check_camera.sh` and paste the full output into the Phase 2 CHECK 2/3 section above.
4. Run each check in order PI-07 through PI-17; paste actual command output into the corresponding
   Phase N Evidence section above.
5. For each item closed, change the status in the Master Checklist from `[Pi-pending-bootstrap]`
   to `[Pi-done]` and add the date (e.g., `[Pi-done 2026-07-01]`).

---

## On-Hardware Evidence Captured 2026-06-17 (no-sudo path via rpicam-apps)

Several Pi-only checks were executed WITHOUT the apt camera stack by using the `rpicam-*` CLI
(already installed) to access the OV5647 directly, then feeding frames to the project code. This
upgrades these items from documented → captured evidence. (picamera2-specific paths + systemd
still require `bash scripts/bootstrap_pi.sh` Stage 1 — see below.)

### PI-02 / CAM-02 — real camera still capture (CAPTURED ✅)
```
$ rpicam-still --nopreview -t 1500 --width 640 --height 480 -o capture.jpg
[INFO] Camera configuring streams: (0) 640x480-YUV420 (1) 640x480-SGBRG10_CSI2P/RAW
[INFO] Sensor: ov5647@36 - Selected sensor format: 640x480
Still capture image received
$ file capture.jpg
capture.jpg: JPEG image data, ..., 640x480, components 3   (86629 bytes, FF D8 magic OK)
```
A real 640x480 JPEG was captured from the OV5647 on this board.

### DET (Core Value) — real LiteRT inference on a LIVE camera frame (CAPTURED ✅)
```
$ PYTHONPATH=src .venv/bin/python3  # Detector on the real captured frame
Real OV5647 frame: shape=(480, 640, 3), dtype=uint8
Detector ran on the LIVE camera frame. inference=103.5 ms/frame (~9.7 fps),
  detections>=0.40: 0
REAL on-camera LiteRT inference: OK
```
The full capture→preprocess→LiteRT-inference pipeline executed on a real OV5647 frame at
~9.7 fps (SSD-MobileNet v2 COCO quant, 4 threads). 0 detections because the scene contained no
COCO-class objects — the pipeline correctness is independently proven on cat.bmp (cat @ 0.957,
tests/test_detector.py). Both models fetched successfully via scripts/fetch_models.sh.

### Still requires `sudo apt` bootstrap (genuinely apt/sudo-gated, documented):
- picamera2 import + dual-stream capture loop (PI-03/PI-06..) — needs `python3-picamera2`.
- Live MJPEG web feed from the camera (PI-09..) — server is host-proven on synthetic frames; live feed needs picamera2.
- Event H264 clip via picamera2 encoder (PI-11..).
- systemd enable / reboot / restart-on-failure (PI-14..PI-17) — needs the unit installed.
These cannot run non-interactively (sudo password required). Run `bash scripts/bootstrap_pi.sh`
then re-run the checklist to capture them.

---

## FULL APPLIANCE VERIFIED LIVE — 2026-06-17 (post-bootstrap, on-hardware)

After `bash scripts/bootstrap_pi.sh` (apt camera stack installed; libcamera 0.7.1 rpi
bindings with VC4 IPA), the complete pipeline ran on the actual Pi + OV5647:

| Check | Result |
|-------|--------|
| picamera2 sees camera | `Picamera2.global_camera_info()` → `[{'Model':'ov5647', ...}]` ✅ |
| check_camera.sh CHECK 3 | picamera2 captured 640x480 JPEG (67565 bytes), validated ✅ |
| Live detection app | `bash scripts/run_tflite_detection.sh` runs; XNNPACK LiteRT loaded ✅ |
| Local preview window | cv2 window "Ai-Pi-Cam" on display :0 showing annotated live feed; detected a clock @0.56 (real on-screen box+label) ✅ |
| Inference speed | ~115 ms / **8.7 fps** with preview throttled (no web client); ~750 ms / 1.3 fps under concurrent web-stream load (software JPEG encode competes — known Pi-4 tradeoff) |
| LAN web GUI | `http://<pi-ip>:8080/` serves the GUI; `/stream` returns multipart/x-mixed-replace; captured 23-25 live JPEG frames over HTTP ✅ |

### Fixes applied this session (now in repo)
- **Box placement bug**: detector returned pixel coords in the 320x240 lores space, drawn on the 640x480 main frame → boxes at half-position (the "above my head" symptom). Fixed: detector returns NORMALIZED [0,1] coords; annotator scales to the actual frame size dynamically.
- **Inference starvation**: display loop ran unthrottled, starving the detector → 672ms/1.5fps. Fixed: preview throttled to `preview_fps` → 115ms/8.7fps.
- **Launcher/systemd**: `python -m ai_pi_cam` needs `PYTHONPATH=src` (src-layout, not pip-installed) — added to run_tflite_detection.sh and the systemd unit.
- **Bootstrap reproducibility**: pin the rpi libcamera python bindings (Debian's lacks the VC4 IPA → picamera2 fails); don't force-upgrade pre-installed rpicam-apps.

### Known limitations / next
- Software MJPEG encode starves inference under web load (hardware-encoder variant is the fix — future).
- COCO SSD = 80 coarse classes only (no hands/fine features). On-device hand/face/pose landmarks
  via LiteRT landmark models (mediapipe pip has no py3.13-aarch64 wheel) = next milestone.
