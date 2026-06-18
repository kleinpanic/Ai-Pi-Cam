# Research: On-device Hand Landmarks via ai-edge-litert (no mediapipe pip)

**Checked:** 2026-06-17 on the target Pi 4 (Debian 13 trixie, Py3.13.5, ai-edge-litert 2.1.5, XNNPACK 4 threads). All URLs verified HTTP 200; all tensor shapes + fps MEASURED on-device.

## Why not the `mediapipe` pip package
No Python 3.13 aarch64 wheel exists (`pip install mediapipe` → "No matching distribution"). Run MediaPipe's underlying `.tflite` models directly via the LiteRT Interpreter API we already use.

## Models (verified URLs)
| File | URL | Size |
|---|---|---|
| `.task` bundle (ZIP of the two below) | https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task | 7.82 MB |
| palm detect (full / lite) | https://storage.googleapis.com/mediapipe-assets/palm_detection_full.tflite (and `_lite`) | 2.34 / 1.99 MB |
| hand landmark (full / lite) | https://storage.googleapis.com/mediapipe-assets/hand_landmark_full.tflite (and `_lite`) | 5.48 / 2.07 MB |

`.task` is a plain ZIP: `python3 -c "import zipfile; zipfile.ZipFile('hand_landmarker.task').extractall('out/')"`.

## Model I/O (measured)
- **Palm detector**: input `[1,192,192,3]` float32, **/255.0** (NOT the COCO −127.5/127.5). Outputs: `Identity [1,2016,18]` (per-anchor box+7 keypoints regressors), `Identity_1 [1,2016,1]` (sigmoid → score). **2016 SSD anchors, NO built-in NMS** — decode + NMS by hand.
- **Hand landmark**: input `[1,224,224,3]` float32 /255.0. Outputs: `Identity [1,63]` (21×(x,y,z) in 0..224 → ÷224), `Identity_1 [1,1]` presence, `Identity_2 [1,1]` handedness, `Identity_3 [1,63]` world coords.
- Always read tensors via `out[i]['index']`.

## Performance (MEASURED, 4 threads)
| Stage | full | lite |
|---|---|---|
| palm detection | 321 ms | 203 ms |
| hand landmark | 102 ms | 62 ms |
| palm + 1 landmark every frame | 2.4 fps | 3.8 fps |
| **landmark-only (tracked frames)** | **~9.8 fps** | **~16 fps** |

**Real-time needs TRACKING**: run palm detection only when no hand is tracked; otherwise landmark-only. Mirror the existing `detect.every_n` rate-limit idea. Budget against the COCO Detector if both run — consider mutually-exclusive modes.

## Pipeline glue (2-stage)
1. Resize frame → 192², /255. 2. Generate 2016 BlazePalm SSD anchors once (offsets 0.5, min_scale≈0.1484, max_scale≈0.75, aspect 1.0, fixed_anchor_size). 3. Decode per-anchor boxes; score=sigmoid; threshold ~0.5. 4. NMS (IoU~0.3; cv2.dnn.NMSBoxes ok). 5. Crop+rotate palm region → 224² (rotation from palm keypoints 0→2, expand ~2.6×; cv2.getRotationMatrix2D + warpAffine; MVP may skip rotation = axis-aligned crop). 6. Run landmark model → ÷224. 7. Invert affine (cv2.invertAffineTransform) → full-frame → normalize [0,1] (project convention).

## Recommended build (staged)
- **Step A (MVP):** palm/hand DETECTOR only — boxes, no landmarks. Returns existing `Detection` (normalized box) → zero annotator change. Shows hands working fast.
- **Step B:** add 21-landmark stage with tracking + a new `HandLandmarks` dataclass (21 normalized points, score, handedness) and `draw_hands()` (cv2.circle/line skeleton, HAND_CONNECTIONS).

## Integration
New `src/ai_pi_cam/detect/hand_detector.py` (`HandDetector`, same `detect(rgb_frame)` contract, float32 /255 normalization — do NOT reuse COCO Detector's). Extend `render/annotator.py` with `draw_hands`. Keep anchor-decode + back-transform as pure-numpy (host-unit-testable); defer cv2 imports.

## Face / Pose (future, structure known, bytes unverified)
Same detector→landmark ZIP pattern at `storage.googleapis.com/mediapipe-models/...`: BlazeFace (128²) + face_landmarker (478 pts); BlazePose pose_landmarker (256², 33 pts). Verify URLs before that phase.

## Sources + confidence
- On-Pi direct measurement (HTTP 200, Interpreter I/O dump, latency bench) — HIGH
- developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker — HIGH
- MediaPipe graph internals (anchor constants, rotation crop, weighted NMS) — MEDIUM (confirm anchor constants against palm_detection pbtxt during planning)
- /255 normalization — MEDIUM
