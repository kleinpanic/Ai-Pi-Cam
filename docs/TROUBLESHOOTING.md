# Troubleshooting

Real pitfalls encountered on Raspberry Pi 4 with trixie, OV5647, and the `picamera2` / `ai-edge-litert` stack.

Each entry follows the format: **Symptom → Cause → Fix**.

---

## 1. `picamera2` ImportError / `ModuleNotFoundError: No module named 'picamera2'`

[Pi-required]

**Symptom**

```
ModuleNotFoundError: No module named 'picamera2'
```

Appears when running the app or `check_camera.sh` inside a venv.

**Cause**

Either the apt package is not installed, or the venv was created without `--system-site-packages`. A plain isolated venv cannot see apt-installed packages.

**Fix**

Run the full bootstrap (Stage 1 installs the apt package; Stage 2 creates the correct venv):

```bash
bash scripts/bootstrap_pi.sh
```

If the venv already exists but was created without `--system-site-packages`, delete it and re-run:

```bash
rm -rf .venv
bash scripts/bootstrap_pi.sh
```

Verify:

```bash
.venv/bin/python3 -c "from picamera2 import Picamera2; print('picamera2 ok')"
```

**Never run `pip install picamera2`** inside the venv — this shadows the apt build with one compiled against different libcamera headers and will break capture. See [docs/SETUP_RPI4.md](SETUP_RPI4.md) for the full venv strategy.

---

## 2. BGR/RGB: detection quality is poor with no error thrown

[implemented-here]

**Symptom**

Object detection runs without errors but confidence scores are low or detection is inconsistent even for clearly visible objects (e.g., a cat in frame returns < 0.3 confidence).

**Cause**

Model inference expects RGB input. If frames are fed as BGR (OpenCV default for `cv2.imread` / `cv2.VideoCapture`) the color channels are swapped — the model sees blue as red and vice versa, silently degrading detection. picamera2's lores stream is YUV420 and requires explicit conversion to RGB.

The correct conversion for the picamera2 lores YUV420 stream is:

```python
rgb = cv2.cvtColor(yuv_frame, cv2.COLOR_YUV2RGB_I420)
```

Not `COLOR_YUV2BGR_I420`, not `cvtColor(frame, COLOR_BGR2RGB)` after a BGR read.

**Fix**

Pin the channel conversion explicitly in the detector's preprocess step. Smoke-test by capturing a frame of a known object and asserting confidence > 0.5:

```python
interpreter.set_tensor(input_details[0]['index'], np.expand_dims(rgb_frame, axis=0))
interpreter.invoke()
scores = interpreter.get_tensor(output_details[2]['index'])[0]
assert max(scores) > 0.5, f"Low confidence: {max(scores):.2f} — check color channel order"
```

---

## 3. Camera configuration — wrong file (`/boot/config.txt` vs `/boot/firmware/config.txt`)

[Pi-required]

**Symptom**

`rpicam-hello --list-cameras` returns no cameras or the OV5647 is not detected, even though the ribbon cable is seated correctly. Or: camera-related `dtoverlay` changes have no effect.

**Cause**

On Raspberry Pi OS Bookworm and trixie, the real boot configuration is at `/boot/firmware/config.txt`. The file `/boot/config.txt` is a 91-byte stub that does nothing — it exists for backwards compatibility but is not read by the bootloader.

```bash
wc -c /boot/config.txt          # → ~91 (stub)
wc -c /boot/firmware/config.txt # → much larger (real file)
```

**Fix**

Edit `/boot/firmware/config.txt`, not `/boot/config.txt`.

Verify that camera autodetect is enabled:

```bash
grep -i camera /boot/firmware/config.txt
```

Expected output: `camera_auto_detect=1`

If `camera_auto_detect=1` is absent, add it and reboot. The OV5647 is autodetected on this stack — no manual `dtoverlay=ov5647` is needed.

---

## 4. `rpicam-hello: command not found` (or trying to use `libcamera-hello` on trixie)

[Pi-required]

**Symptom**

```
bash: rpicam-hello: command not found
```

Or: `libcamera-hello` runs but prints a deprecation warning, or is missing entirely.

**Cause**

On trixie (and Bookworm), `libcamera-apps` is now a transitional meta-package that installs `rpicam-apps`. The command names changed from `libcamera-*` to `rpicam-*`. If `rpicam-apps` is not installed, the commands are absent. `raspistill` and `raspivid` (legacy firmware camera stack) were removed entirely — they will not work.

**Fix**

`bootstrap_pi.sh` Stage 1 installs `rpicam-apps` via apt:

```bash
sudo apt-get install rpicam-apps
```

Or re-run the full bootstrap which is idempotent:

```bash
bash scripts/bootstrap_pi.sh
```

Use these command names on trixie/Bookworm:

| Use this | Not this |
|----------|----------|
| `rpicam-hello` | `libcamera-hello` |
| `rpicam-still` | `libcamera-still` / `raspistill` |
| `rpicam-vid` | `libcamera-vid` / `raspivid` |

---

## 5. SD card flooding from event snapshots

[implemented-here]

**Symptom**

The `output/` directory fills with hundreds of snapshot JPEGs and video clips in a short period, rapidly consuming SD card space.

**Cause**

Event debounce is not configured, or `detect.every_n` is too low. Without a cooldown, every inference-positive frame triggers a new event, writing a new file per frame.

**Fix**

Set the debounce and minimum-frame gate in your config:

```yaml
events:
  cooldown_seconds: 30     # Suppress re-triggering for 30 seconds after each event
  min_frames: 3            # Require 3 consecutive detection frames before firing an event
  tail_seconds: 5          # Continue recording 5 seconds after detection ends

detect:
  every_n: 3               # Run inference on every 3rd frame (~10 fps effective)
```

These are the defaults in `config/examples/config.example.yaml`. If you copied and modified the config, ensure these keys are present. Verify the debounce is working by running a sustained detection test (hold an object in frame for > 60 seconds) and confirming that at most `60 / cooldown_seconds = 2` snapshots are written.

---

## 6. systemd service fails to start (network not ready / display error in headless mode)

[Pi-required]

**Symptom A — Network not ready:**

```
journalctl -u ai-pi-cam | grep ERROR
# → Flask bind error / "Address already in use" / immediate restart loop
```

Service starts, fails, and restarts in a loop. The MJPEG web server cannot bind because the network interface is not yet up.

**Symptom B — Display error in headless mode:**

```
qt.qpa.xcb: could not connect to display
# or
SDL_Init failed: No available video device
```

The app attempts to open a local preview window but there is no display (SSH-only Pi, no monitor).

**Cause A:** The service started before `network-online.target`. The unit file requires `After=network-online.target` and `Wants=network-online.target` to gate on network availability.

**Cause B:** `runtime.headless` is not set to `true` in the config, so the app tries to open a preview window.

**Fix A:**

Verify the unit file has the correct ordering:

```bash
grep -i network /etc/systemd/system/ai-pi-cam.service
# Expected:
# After=network-online.target
# Wants=network-online.target
```

If these lines are missing, re-run `bash scripts/deploy_rpi_service.sh` (which renders them from `config/ai-pi-cam.service`).

**Fix B:**

Set `runtime.headless: true` in your config file and restart the service:

```bash
# In your config YAML:
runtime:
  headless: true

sudo systemctl restart ai-pi-cam
```

**Diagnosing both:**

```bash
journalctl -u ai-pi-cam | grep -E 'ERROR|start|stop|Failed'
```

---

## 7. Animal detection limitations (small objects, extreme angles)

[implemented-here]

**Symptom**

ANIMALS mode misses a cat that is very small in the frame (occupying less than ~5% of frame area) or detects it as an unrelated label (e.g., "toothbrush"). Lowering the detection threshold does not help — no cat score appears at all.

Alternatively: cat detected only at "a very specific angle", e.g., reliably frontal but misses lying/sideways orientations.

**Cause**

Two distinct failure modes:

1. **Extreme distance / tiny subject (top-quarter case).** The SSD-MobileNet v2 COCO model at 300×300 input cannot reliably detect objects that shrink to a handful of pixels at model-input scale. A cat occupying a 128×85-pixel crop at camera resolution maps to roughly 13×9 pixels at 300×300 model input — too small for the COCO-trained SSD anchor grid. The model hallucinates high-confidence wrong-class labels instead of a low-confidence cat score. Measured: `toothbrush:0.67` at both 320×240 and 640×480 for the top-quarter crop. Lowering the threshold does not recover these misses because the cat score is literally 0 — the wrong label wins entirely.

2. **Orientation sensitivity at lores (rot90/sideways case).** At 320×240 input, the SSD model misclassifies a 90°-rotated cat as `person:0.50`. The cat score is 0 at this resolution and orientation — again, a wrong-class win, not a sub-threshold miss. Phase 22 fixes this by switching animal mode from the lores 320×240 frame to the 640×480 main frame, where the same rotated cat scores `cat:0.62` and passes threshold 0.5.

**Fix**

Phase 22 fix (switching to the 640×480 main frame) recovers orientation-sensitive misses. The sideways/lying-cat case is now detected reliably.

The extreme-distance case (subject < ~5% of frame area) is not recoverable within this model family at any resolution — both SSD-MobileNet v2 and EfficientDet-Lite0 miss the top-quarter crop and hallucinate `toothbrush:0.67`. This is a genuine model-capability floor.

For reliable ANIMALS detection the subject should occupy at least 10–15% of frame area:

- Move the camera closer, or move closer to the subject.
- If the cat is at the far end of a room, neither a threshold change nor a higher resolution will recover detection.
- Switching to EfficientDet-Lite0 (`models/efficientdet_lite0_320_ptq.tflite`) handles the rot90 case even at 320×240 input, but does not recover the extreme-distance case either.

**Measured evidence (Phase 22 research, 2026-06-17):**

| Crop variant | 320×240 input | 640×480 input |
|---|---|---|
| Frontal cat | cat:0.96 HIT | cat:0.96 HIT |
| Rotated 90° (sideways) | person:0.50 MISS | cat:0.62 HIT ← Phase 22 fix |
| Top quarter (tiny, ~5% area) | toothbrush:0.67 MISS | MISS (same) |

---

## 8. Blue color cast on the native preview / MJPEG stream

[implemented-here]

**Symptom**

The preview or browser stream shows a strong blue tint — human skin appears blue/purple, whites look blue. Detection still works.

**Cause**

picamera2 `RGB888` format stores pixel data in **BGR byte order** in memory despite the name. The display path previously treated this frame as RGB and applied `cv2.cvtColor(frame, COLOR_RGB2BGR)`, which swapped R↔B — making skin blue. The fix (Phase 21) uses `frame.copy()` in the camera-view path, since the frame is already BGR-ordered for OpenCV annotation.

In the model-view path, the filtered lores frame IS true RGB (converted from YUV420 via `COLOR_YUV2RGB_I420` in the inference loop); that path correctly applies `COLOR_RGB2BGR` before annotation.

**Fix (already applied in Phase 21)**

The display loop no longer performs an erroneous `COLOR_RGB2BGR` conversion on the main frame. If you fork or copy the display loop code, do **not** apply `cvtColor(frame, COLOR_RGB2BGR)` to the raw picamera2 main stream — it is already BGR.

**Evidence**

The hand-detection path had the correct pattern all along (committed in Phase 12): `cv2.cvtColor(main_bgr, cv2.COLOR_BGR2RGB)` — naming the frame `main_bgr` confirms the picamera2 frame is BGR in memory.

---

## 9. OV5647 (Camera Rev 1.3) — fixed-focus hardware limit

[Pi-required]

**Symptom**

"Focus on the subject" or "autofocus" features do not work. The image stays at a fixed focus distance regardless of software configuration.

**Cause**

The OV5647 sensor used in the original Raspberry Pi Camera Rev 1.3 has **no autofocus motor**. The lens is fixed at the factory. There is no optical autofocus and no software command that can change the focal plane. This is a hardware limit, not a firmware or driver issue.

**What you CAN do (software substitutes)**

1. **AE metering on the subject region**: The app uses centre-weighted AE (`AeMeteringModeEnum.CentreWeighted`), which meters exposure on the centre of the frame where a person is most likely to be. This prevents a bright window behind the subject from crushing the subject to darkness. No optical focus change; purely an exposure improvement.

2. **ExposureValue offset**: `exposure_ev` (default 0.7 in settings) nudges exposure brighter for backlit foregrounds. Adjust in your `config.yaml`:

   ```yaml
   camera:
     exposure_ev: 1.0   # nudge up for darker backlit scenes; lower for bright outdoor
   ```

3. **AWB (Auto White Balance)**: `AwbEnable: True` is set explicitly in Phase 21. This ensures the camera adapts color temperature to the scene, reducing blue/warm casts under mixed lighting.

4. **Digital crop-zoom**: libcamera supports a `ScalerCrop` control that crops the sensor readout to a sub-region, effectively zooming in on the subject. This does not sharpen an out-of-focus subject but can frame it more tightly.

**What you CANNOT do**

- Changing focus distance via software
- Autofocus on a moving subject
- Macro (very close) focus — the fixed lens has a minimum focus distance of ~50 cm

**Physical workaround**

The lens on Camera Rev 1.3 is glued but can be carefully rotated to re-focus at a specific fixed distance (e.g., 30 cm for close-up use). This is a one-time manual adjustment, not reversible easily, and voids any warranty. Use a lens spanner or rubber grip — do not use pliers.
