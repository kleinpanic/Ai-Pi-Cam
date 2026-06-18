---
topic: TFLite / LiteRT object detection on Raspberry Pi
checked: 2026-06-17
confidence: HIGH
requirement: DOC-04
---

<!-- [DOC-04] -->

## Summary

The tensorflow/examples repository provides the canonical object-detection blueprint for Raspberry Pi
(EdjeElectronics pattern, `lite/examples/object_detection/raspberry_pi/`). This project follows that
loop shape but replaces the OpenCV V4L2 capture with picamera2 and swaps `tflite-runtime` for
`ai-edge-litert` (LiteRT). Both SSD-MobileNet v2 and EfficientDet-Lite0 were verified by running
actual inference on the target Pi on 2026-06-17; all I/O shapes, dtypes, output-tensor ordering, and
fps figures below are measured on this hardware.

## Key Findings

- **Import**: `from ai_edge_litert.interpreter import Interpreter` — one-line drop-in for the old
  `from tflite_runtime.interpreter import Interpreter`.
- **Model sources**:
  - SSD-MobileNet v2 COCO quant: `https://raw.githubusercontent.com/google-coral/test_data/master/ssd_mobilenet_v2_coco_quant_postprocess.tflite` (6.2 MB, HTTP 200 verified 2026-06-17)
  - EfficientDet-Lite0 ptq: `https://raw.githubusercontent.com/google-coral/test_data/master/efficientdet_lite0_320_ptq.tflite` (4.6 MB, HTTP 200 verified 2026-06-17)
  - Labelmap: `https://raw.githubusercontent.com/google-coral/test_data/master/coco_labels.txt` (661 bytes, 90 entries, HTTP 200 verified 2026-06-17)
- **Labelmap convention** (google-coral/test_data `coco_labels.txt`): index 0 = `person`, index 16 = `cat`; **no background class** at index 0. `n/a` entries occupy unused COCO gap slots (11, 25, 28, 29, 44, 65, 67, 68, 70, 82). Skip detections whose label is `n/a`.
- **Input dtype**: both models are `numpy.uint8` quantized — do NOT normalize. Branch on `get_input_details()[0]['dtype']` to handle future float32 models.
- **Color order**: RGB (both models trained on RGB). picamera2 lores YUV420 → `cv2.COLOR_YUV2RGB_I420` → RGB array for inference.
- **Output-tensor layout** (same positional order for both models):
  - `get_output_details()[0]` → boxes `[ymin, xmin, ymax, xmax]` in `[0,1]` range
  - `get_output_details()[1]` → class indices (integer-valued float32)
  - `get_output_details()[2]` → scores `[0,1]`
  - `get_output_details()[3]` → count
  - Always use `get_output_details()[i]['index']` as the argument to `get_tensor()`, not the positional integer `i`.
- **NMS**: applied internally by `TFLite_Detection_PostProcess` / `StatefulPartitionedCall` ops. Do not add a second NMS pass.
- **Measured fps on eulerpi4 (Pi 4, 4 threads, 2026-06-17)**:
  - SSD-MobileNet v2 300×300: 14.1 fps (70.9 ms latency)
  - EfficientDet-Lite0 320×320: 9.1 fps (110.5 ms latency)
- **Recommended default**: SSD-MobileNet v2 (faster, easier download); EfficientDet-Lite0 as config-switchable alt.
- **lores constraint**: picamera2 enforces YUV for the lores stream on VC4 hardware — cannot configure lores as RGB888. Convert with `cv2.COLOR_YUV2RGB_I420` in the Detector preprocess step.

## Sources

- `https://github.com/tensorflow/examples/tree/master/lite/examples/object_detection/raspberry_pi` — EdjeElectronics detection-loop blueprint, setup.sh, model downloads
- `https://github.com/EdjeElectronics/TensorFlow-Lite-Object-Detection-on-Android-and-Raspberry-Pi` — detection-loop argparse surface, float32 normalization pattern, labelmap loading
- `https://github.com/google-coral/test_data` — model files and coco_labels.txt (SSD-MobileNet v2, EfficientDet-Lite0, cat.bmp test fixture)
- `https://developers.google.com/edge/litert/migration` — LiteRT Interpreter API compatibility, one-line import swap
- Direct inference verification on eulerpi4, 2026-06-17: `get_input_details()`, `get_output_details()`, `invoke()` on cat.bmp — scores/shapes/ordering confirmed
