# Camera Rev 1.3 / OV5647 — Working Configuration and Compatibility Reference

Created: 2026-06-17. Covers hardware identification, live detection evidence, boot configuration,
dtoverlay fallback, Bullseye vs Bookworm/trixie stack differences, and the Python capture API.

---

## Hardware

**Sensor:** OV5647 (Raspberry Pi Camera Module v1 / Rev 1.3)
**Connector:** 15-pin CSI-2 ribbon cable to the Pi's MIPI CSI camera port.
**Native resolution:** 2592x1944 (5 MP), 10-bit GBRG Bayer.
**Status on this board:** Fully supported by the modern libcamera/picamera2 stack on Debian 13
trixie. No legacy firmware camera interface required or available.

[Pi-required] — live detection confirmed on `eulerpi4` (see section below).

---

## Camera Detection (Live Evidence)

[Pi-required]

Command: `rpicam-hello --list-cameras`
Captured: 2026-06-17 on `eulerpi4` (Raspberry Pi 4 Model B, Debian 13 trixie, aarch64).

```
Available cameras
-----------------
0 : ov5647 [2592x1944 10-bit GBRG] (/base/soc/i2c0mux/i2c@1/ov5647@36)
    Modes: 'SGBRG10_CSI2P' : 640x480 [58.92 fps - (16, 0)/2560x1920 crop]
                             1296x972 [43.25 fps - (0, 0)/2592x1944 crop]
                             1920x1080 [30.62 fps - (348, 434)/1928x1080 crop]
                             2592x1944 [15.63 fps - (0, 0)/2592x1944 crop]
```

The sensor is at I2C address `0x36` on the i2c0mux bus. Four capture modes are available;
this project targets the `640x480` mode (58.92 fps) for detection and streaming.

See also `docs/PI_EVIDENCE.md` for the full cross-phase accumulating evidence record.

---

## Boot Configuration

[Pi-required]

The real boot configuration file on this board (Bookworm and trixie):

```
/boot/firmware/config.txt
```

The `/boot/config.txt` file at the root of the `/boot` partition is a 91-byte stub on trixie —
it is NOT the real file and must NOT be edited for camera configuration.

To verify the camera autodetect setting:

```bash
grep -i camera /boot/firmware/config.txt
```

Expected output (already present on this board):
```
camera_auto_detect=1
```

With `camera_auto_detect=1`, the kernel detects the OV5647 at boot without any manual overlay.
No further configuration change is needed on this board.

---

## dtoverlay Fallback

[Pi-required, manual]

If autodetect ever fails (e.g., after a kernel update that disables autodetect), add the
following line to `/boot/firmware/config.txt` and reboot:

```
dtoverlay=ov5647
```

If adding the manual overlay, you may also set `camera_auto_detect=0` to prevent conflicts.
Revert to `camera_auto_detect=1` (and remove `dtoverlay=ov5647`) to restore autodetect once it
works again.

**On this board, autodetect already works. This step is NOT needed — it is a documented fallback only.**

---

## Bullseye vs Bookworm/Trixie — Camera Stack Differences

[Compatibility reference]

| Topic | Bullseye | Bookworm / Trixie (this Pi) |
|---|---|---|
| Boot config file | `/boot/config.txt` | `/boot/firmware/config.txt` |
| Camera enable method | `camera_auto_detect=1` or `dtoverlay=ov5647` | `camera_auto_detect=1` (autodetect works for OV5647) |
| CLI capture tools | `libcamera-hello`, `libcamera-still`, `libcamera-vid` | `rpicam-hello`, `rpicam-still`, `rpicam-vid` (`libcamera-apps` is now a transitional → `rpicam-apps`) |
| Python capture library | `picamera2` (default since Bullseye) | `picamera2` only (legacy `picamera` v1 does NOT work) |
| Firmware camera interface | Present (legacy path, deprecated) | **Removed** — libcamera/picamera2 only |
| Legacy `picamera` (v1) | Worked only with deprecated firmware path | **Does not work** on Bookworm/trixie |
| `raspistill` / `raspivid` | Available (deprecated) | **Removed** — use `rpicam-still` / `rpicam-vid` |
| Python version (this board) | 3.9 / 3.11 (varies) | Python 3.13.5 (trixie) |
| TFLite runtime | `tflite-runtime` (≤Python 3.11 only) | `ai-edge-litert` (cp313 wheel, LiteRT 2.1.5) |

---

## Python Capture API

[Pi-required] for apt install; [implemented-here] for venv usage.

### Installation

picamera2 and its libcamera Python bindings are **apt-only** — there is no pip `libcamera`
package. Install via apt:

```bash
sudo apt-get install python3-picamera2 python3-libcamera python3-opencv rpicam-apps
```

Do NOT `pip install picamera2` inside the venv — it shadows the apt build and breaks against
the apt libcamera bindings.

### Python Virtual Environment

The project venv must inherit the apt-installed bindings:

```bash
python3 -m venv --system-site-packages .venv
```

A plain isolated venv (`python3 -m venv .venv`) cannot see the apt-installed picamera2/libcamera
modules and will fail with `ModuleNotFoundError: No module named 'picamera2'`.

### Import

```python
from picamera2 import Picamera2
```

### CLI tools (trixie)

| Use case | Command |
|---|---|
| List cameras | `rpicam-hello --list-cameras` |
| Capture still | `rpicam-still -o output.jpg` |
| Record video | `rpicam-vid -o output.h264 -t 5000` |

Do NOT use `libcamera-hello`, `raspistill`, or `raspivid` — these are removed on Bookworm/trixie.

---

## Verification Gate

[Pi-required]

Run `scripts/check_camera.sh` on the Pi (camera-required) to confirm the full stack:
- CHECK 1: `rpicam-hello` detects the OV5647 sensor
- CHECK 2: `picamera2` imports inside the project venv
- CHECK 3: `picamera2` captures a valid 640x480 JPEG and asserts JPEG magic bytes + size > 4096

See `docs/PI_EVIDENCE.md` for captured command output across phases.
