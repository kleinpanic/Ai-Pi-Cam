# TFLite Object Detection

[implemented-here] This document covers the model files, inference runtime, I/O specification, fetch/run workflow, tuning guide, and performance expectations. Source: Phase-4 research verified on eulerpi4, 2026-06-17. [REF: docs/research/tflite-rpi-object-detection.md]

---

## Models

[upstream-reference] Both models are downloaded from `google-coral/test_data` — a stable mirror of quantized TFLite models for edge devices.

| Model file | Input | Size | Measured fps (Pi 4, 4 threads) |
|-----------|-------|------|-------------------------------|
| `ssd_mobilenet_v2_coco_quant_postprocess.tflite` | 300×300, uint8, RGB | ~6.2 MB | ~14 fps (70.9 ms latency) |
| `efficientdet_lite0_320_ptq.tflite` | 320×320, uint8, RGB | ~4.6 MB | ~9 fps (110.5 ms latency) |

Download both with:

[implemented-here]

```bash
bash scripts/fetch_models.sh
```

Files are saved to `models/`. The script is idempotent — it skips files already present.

The default model used by `run_tflite_detection.sh` is `ssd_mobilenet_v2_coco_quant_postprocess.tflite`. Switch to EfficientDet-Lite0 by setting `model.path` in your config (see Tuning below).

---

## Inference Runtime

[implemented-here] This project uses `ai-edge-litert` 2.1.5 — the successor to the frozen `tflite-runtime` package.

```python
from ai_edge_litert.interpreter import Interpreter
```

**Why not `tflite-runtime`?** `tflite-runtime` is frozen at 2.14.0 (October 2023) with no Python 3.12 or 3.13 wheel. It cannot be installed on this Pi's Python 3.13. `ai-edge-litert` is a drop-in replacement: same `.tflite` model format, same `Interpreter` API (`allocate_tensors`, `get_input_details`, `set_tensor`, `invoke`, `get_tensor`, `get_output_details`). [upstream-reference REF: https://developers.google.com/edge/litert/migration]

---

## Model I/O

[implemented-here] Verified by direct inference on eulerpi4, 2026-06-17.

**Input tensor:**

```
shape: [1, H, W, 3]
dtype: numpy.uint8  (quantized — do NOT normalize to float)
color: RGB
```

SSD-MobileNet v2: H=W=300. EfficientDet-Lite0: H=W=320.

picamera2's lores stream delivers YUV420; convert before feeding the interpreter:

```python
rgb = cv2.cvtColor(yuv_frame, cv2.COLOR_YUV2RGB_I420)
```

**Output tensors (4-tensor layout, identical for both models):**

| `get_output_details()` index | Shape | Content |
|------------------------------|-------|---------|
| 0 | `[1, N, 4]` | Bounding boxes `[ymin, xmin, ymax, xmax]` normalized to `[0, 1]` |
| 1 | `[1, N]` | Class indices (integer-valued float32) |
| 2 | `[1, N]` | Confidence scores `[0, 1]` |
| 3 | `[1]` | Count of valid detections |

N = 10 (SSD) or 25 (EfficientDet).

Always fetch output via `get_tensor(get_output_details()[i]['index'])`, not by positional integer `i`. NMS is applied internally by the `TFLite_Detection_PostProcess` op — do not apply a second NMS pass.

---

## Labelmap

[upstream-reference] `coco_labels.txt` from google-coral/test_data contains 80+ entries for the COCO 2017 classes plus filler `n/a` slots.

- Index 0 = `person`, index 1 = `bicycle`, index 16 = `cat`, index 62 = `tv`
- No background class at index 0 (unlike some labelmap variants)
- `n/a` entries occupy unused COCO gap slots (indices 11, 25, 28, 29, 44, 65, 67, 68, 70, 82) — skip detections whose resolved label is `n/a`

The labelmap is downloaded alongside the models by `fetch_models.sh` and saved as `models/coco_labels.txt`.

---

## Running Detection

[Pi-required] [implemented-here]

Prerequisites:

1. `bash scripts/bootstrap_pi.sh` — venv and apt stack must be in place
2. `bash scripts/fetch_models.sh` — default model must be present

Run:

```bash
bash scripts/run_tflite_detection.sh
```

The script gates on the venv and default model existing, then launches `python3 -m ai_pi_cam` with `AIPICAM_CONFIG` set to `config/examples/config.example.yaml` if not already set.

To use a custom config:

```bash
AIPICAM_CONFIG=/path/to/custom.yaml bash scripts/run_tflite_detection.sh
```

The MJPEG annotated stream is available at `http://<pi-ip>:8080/` once the app starts.

---

## Tuning

[implemented-here] All keys live in your YAML config file (`AIPICAM_CONFIG`).

| Config key | `Settings` field | Default | Effect |
|-----------|-----------------|---------|--------|
| `model.path` | `model_path` | `models/efficientdet_lite0.tflite` | Path to the `.tflite` model; change to SSD or EfficientDet file |
| `detect.threshold` | `detect_threshold` | `0.5` | Confidence cutoff; lower = more detections, more false positives |
| `detect.every_n` | `detect_every_n` | `3` | Run inference every Nth frame (~10 fps at 30 fps camera) |
| `detect.classes` | `detect_classes` | `[]` (all) | Allowlist of COCO class names; e.g. `[person, cat, dog]` |
| `camera.resolution_lores` | `resolution_lores` | `[320, 240]` | Inference input frame size — smaller = faster, less accurate |
| `runtime.headless` | `headless` | `false` | Set `true` to suppress the local preview window |

The `detect.every_n` limiter is the primary fps control: every_n=1 runs inference on every frame (maximum load); every_n=3 runs at ~30/3=10 inferences/sec regardless of camera fps.

---

## Expected Performance (Pi 4, CPU-only)

[upstream-reference] Measured on eulerpi4 (Raspberry Pi 4, Debian 13 trixie, 4 inference threads), 2026-06-17.

| Model | fps | Latency |
|-------|-----|---------|
| SSD-MobileNet v2 (300×300) | ~14 fps | ~71 ms |
| EfficientDet-Lite0 (320×320) | ~9 fps | ~110 ms |

These are single-run benchmarks on a warm Pi 4. Actual fps depends on: class allowlist size, `resolution_lores` setting, Pi thermal state (throttling), and background processes. A Coral USB Accelerator can increase fps significantly but is not required for v1. [upstream-reference]
