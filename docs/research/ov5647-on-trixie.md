---
topic: OV5647 (Camera Rev 1.3) on Debian trixie / Raspberry Pi OS modern stack
checked: 2026-06-17
confidence: HIGH
requirement: DOC-04
---

<!-- [DOC-04] -->

## Summary

The OV5647 (Raspberry Pi Camera Rev 1.3) autodetects successfully on Debian 13 trixie with
`camera_auto_detect=1` in `/boot/firmware/config.txt`. This was verified live on eulerpi4
(Raspberry Pi 4 Model B Rev 1.4) on 2026-06-17: `rpicam-hello --list-cameras` reports the sensor
at I2C address 0x36 with four capture modes. All legacy camera-stack knobs (`start_x=1`,
`gpu_mem=128`, `raspistill`) are absent or no-ops on this OS version.

## Key Findings

- **Config file path**: `/boot/firmware/config.txt` is the real file on Bookworm/trixie.
  `/boot/config.txt` is a 91-byte stub — do not edit it. Legacy tutorials that say
  "edit `/boot/config.txt`" are silently wrong on this OS.
- **Autodetect**: `camera_auto_detect=1` in `/boot/firmware/config.txt` — already set on this board.
  No `dtoverlay=ov5647` line needed (autodetect works for OV5647 on this hardware).
- **Fallback** (if `rpicam-hello --list-cameras` shows "No cameras available"):
  Add `dtoverlay=ov5647` under `[all]` in `/boot/firmware/config.txt`, set `camera_auto_detect=0`,
  reboot, re-run `--list-cameras`. This is the documented fix for autodetect failures.
- **CLI tools**: `rpicam-hello`, `rpicam-still`, `rpicam-vid` are the current commands on Bookworm/trixie.
  `libcamera-hello`, `libcamera-still`, `libcamera-vid` are transitional symlinks (deprecated — may
  disappear in a future release). Scripts must use `rpicam-*`.
- **Verified live output** (eulerpi4, 2026-06-17):
  ```
  $ rpicam-hello --list-cameras
  0 : ov5647 [2592x1944 10-bit GBRG] (/base/soc/i2c0mux/i2c@1/ov5647@36)
      Modes: 'SGBRG10_CSI2P' : 640x480 [58.92 fps - (16,0)/2560x1920 crop]
                               1296x972 [43.25 fps]
                               1920x1080 [30.62 fps]
                               2592x1944 [15.63 fps]
  ```
- **Project capture mode**: 640×480 at 58.92 fps — used for detection and streaming.
- **Legacy knobs to strip**: `start_x=1` and `gpu_mem=128` are firmware-camera-stack artifacts.
  Left in `/boot/firmware/config.txt`, they are harmless but misleading — remove from scripts to
  avoid confusion.
- **Physical failure mode**: cable orientation and seating are the #1 hardware cause of
  "No cameras available" for the OV5647. Reseat/replace the ribbon before debugging software.

## Sources

- eulerpi4 live `rpicam-hello --list-cameras` output, 2026-06-17 (HIGH)
- `raspberrypi/libcamera` GitHub issue #203 — OV5647 autodetect / `dtoverlay=ov5647` fallback (HIGH)
- RPi Forums thread t=361495, t=375701 — OV5647 not detected on Bookworm, dtoverlay fix (HIGH)
- Raspberry Pi camera_software docs / `rpicam_apps_intro` — `libcamera-*` → `rpicam-*` rename, config at `/boot/firmware/config.txt` (HIGH)
- Arducam OV5647-on-Bookworm notes — dtoverlay fallback confirmation (HIGH)
