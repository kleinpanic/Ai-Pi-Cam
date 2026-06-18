# Research: Hand-Tracking Optimization + Face/Pose Models via ai-edge-litert

**Checked:** 2026-06-17. Target: Pi 4 CPU, Python 3.13.5 aarch64, `ai-edge-litert` 2.1.5, XNNPACK 4 threads. No `mediapipe` pip wheel for py3.13-aarch64 — we run `.tflite` directly via the LiteRT Interpreter API. Builds on `docs/research/hand-landmark-litert.md`.

All Part B URLs HTTP-verified (HTTP/2 206 + real byte sizes) on-device this date.

---

## Key Findings

1. **Real-time hand tracking is a state machine, not per-frame palm detection.** MediaPipe runs the palm detector ONLY when no hand is currently tracked (or tracking is lost). Between detections it runs landmark-only on an ROI derived from the *previous frame's* 21 landmarks. This is the entire difference between our measured ~2.4–3.8 fps (palm+landmark every frame) and ~9.8–16 fps (landmark-only). [REF: hand_landmark_tracking_cpu.pbtxt; developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker]

2. **Two re-trigger conditions** (both default threshold 0.5): hand-presence confidence from the landmark model drops below `min_hand_presence_confidence`, OR frame-to-frame tracking fails (`min_tracking_confidence` = bounding-box IoU between current and last frame). Either → re-run palm detection next frame. [REF: hand_landmarker guide]

3. **ROI rotation uses wrist (landmark 0) → middle-finger PIP (landmark 6)**, NOT middle-MCP (9) as commonly assumed. The MediaPipe C++ averages three PIP joints (index PIP=4, middle PIP=6, ring PIP=8) for a stable "up" vector and rotates so that vector points to `kTargetAngle = π/2` (vertical). For an MVP, wrist(0)→middle-MCP(9) is a defensible cheaper approximation, but the canonical indices are 0 and 6. [REF: hand_landmarks_to_rect_calculator.cc]

4. **ROI box expansion: scale_x = 2.0, scale_y = 2.0, square_long = true, shift_y = -0.1.** The landmark bbox is squared to its long side, scaled 2x, and shifted up 10% of height (toward fingers) before becoming the next-frame crop. [REF: hand_landmark_landmarks_to_roi.pbtxt → RectTransformationCalculator]

5. **Face and Pose follow the identical detector→landmark 2-stage pattern** with the same `min_*_detection_confidence` / `min_*_presence_confidence` / `min_tracking_confidence` = 0.5 gating. Same tracking state machine applies — the algorithm in Part A is reusable verbatim for a future face/pose milestone.

6. **`.task` files are plain ZIPs of `.tflite` + metadata** (already established for hands). Face/pose `.task` bundles extract the same way: `zipfile.ZipFile(p).extractall()`.

---

## Part B — Verified Face + Pose model URLs

HEAD/ranged-GET confirmed HTTP/2 206 with `content-range: bytes 0-0/<size>` this date.

| Model | URL | Size (bytes) | Confidence |
|---|---|---|---|
| Hand bundle (baseline ref) | `storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task` | 7,819,105 | HIGH |
| **BlazeFace short-range** (face detector, standalone) | `storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/latest/blaze_face_short_range.tflite` | 229,746 | HIGH |
| **Face landmarker bundle** (detector + mesh + blendshape) | `storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task` | 3,758,596 | HIGH |
| **Pose landmarker lite** (detector + landmark) | `storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task` | 5,777,746 | HIGH |
| Pose landmarker full | `storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task` | 9,398,198 | HIGH |
| Pose landmarker heavy | `storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task` | 30,664,242 | HIGH (avoid on Pi 4 — 30 MB, slow) |

(All prefixed `https://`.)

### Face I/O (per MediaPipe docs; exact tensor shapes to dump on-device before the face phase)

- **Face detector (BlazeFace short-range):** input `[1,192,192,3]` float32. Normalization expected **/255.0** then BlazeFace anchor decode (SSD-style, ~896 anchors short-range, NO built-in NMS — decode + NMS by hand, same as palm). Outputs: regressors box+6 keypoints, and per-anchor score (sigmoid). Short-range = within ~2 m, fine for a desk camera.
- **Face mesh (face_landmarker):** input `[1,256,256,3]` float32 /255.0. Output: **478 3D landmarks** (x,y,z) — note 478, the newer iris-augmented mesh (older FaceMesh was 468). Plus a face-presence/score tensor.
- **Blendshapes:** optional 52-score head, `output_face_blendshapes=False` by default; blendshape input tensor `[1,146,2]`. Skip for v1.
- [REF: developers.google.com/edge/mediapipe/solutions/vision/face_landmarker]

### Pose I/O (per MediaPipe docs; dump exact shapes on-device before the pose phase)

- **Pose detector (BlazePose detector):** input `[1,224,224,3]` float32 /255.0, SSD-anchor decode (no built-in NMS).
- **Pose landmarker:** input `[1,256,256,3]` float32 /255.0. Output: **33 landmarks** as (x,y,z,visibility,presence) per point + a world-landmarks tensor + segmentation mask (optional). 33 pts = nose → foot-index.
- `min_pose_detection_confidence` / `min_pose_presence_confidence` / `min_tracking_confidence` all default 0.5.
- [REF: developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker]

### Estimated Pi-4 CPU fps (NOT measured — extrapolated from measured hand numbers)

Inputs are 192–256² float32, same class as palm(192²)/hand(224²) we benchmarked (palm 203–321 ms, landmark 62–102 ms @ 4 threads). Estimates assume the SAME tracking state machine (detector only on (re)acquire):

| Stage | Est. latency | Est. tracked fps | Confidence |
|---|---|---|---|
| Face detect (192²) | ~200–320 ms | — | MEDIUM |
| Face mesh 478 (256²) | ~90–140 ms | ~7–11 fps tracked | MEDIUM |
| Pose detect (224²) | ~220–340 ms | — | LOW-MEDIUM |
| Pose landmark lite (256²) | ~110–170 ms | ~6–9 fps tracked | LOW-MEDIUM |
| Pose landmark full (256²) | ~200–320 ms | ~3–5 fps tracked | LOW |

Measure on-device before committing the milestone. Heavy pose model is out of scope on Pi 4 CPU.

---

## Part A — Hand-tracking state machine (concrete algorithm)

### The transform: 21 landmarks → next-frame ROI

Given the current frame's 21 landmarks in normalized image coords `lm[i] = (x_i, y_i)`:

1. **Bounding box** over all 21 points: `(xmin, ymin, xmax, ymax)`; center `c = ((xmin+xmax)/2, (ymin+ymax)/2)`, width `w`, height `h`.
2. **Rotation angle** — canonical MediaPipe:
   - `ref = mean(lm[4], lm[6], lm[8])`  (index-PIP, middle-PIP, ring-PIP) [REF: hand_landmarks_to_rect_calculator.cc]
   - `theta = (π/2) - atan2(-(ref.y - lm[0].y), ref.x - lm[0].x)` where `lm[0]` = wrist; target angle `π/2` aligns wrist→PIP-mean vertically.
   - MVP shortcut: use `atan2` of wrist(0)→middle-MCP(9) instead; axis-aligned (theta=0) is acceptable for a first cut but degrades on rotated hands.
3. **Expand to square + scale** (RectTransformationCalculator constants): make the box square on its long side, then `scale_x = scale_y = 2.0`, `shift_y = -0.1` (shift center up by 10% of height toward fingers). [REF: hand_landmark_landmarks_to_roi.pbtxt]
4. **Crop+rotate** that rotated rect from the full frame → resize to `224×224` → feed the landmark model. Keep the inverse affine (`cv2.invertAffineTransform`) to map output landmarks back to full-frame normalized coords (existing project convention).

This ROI is the input for the NEXT frame's landmark-only pass — palm detection is skipped.

### Re-trigger palm detection when

- `presence = sigmoid(landmark_model.Identity_1)` `< MIN_HAND_PRESENCE` (default 0.5), OR
- tracking IoU between this frame's landmark bbox and last frame's ROI `< MIN_TRACKING` (default 0.5; MediaPipe's `min_tracking_confidence` is literally an IoU gate), OR
- no hand currently tracked (cold start / after a loss).
[REF: hand_landmarker guide — "if the hand presence confidence ... is below this threshold ... triggers the palm detection model"; "if the tracking fails ... triggers hand detection"]

### State machine

```
States: SEARCHING, TRACKING

SEARCHING:
  run palm_detector(full_frame_192)        # expensive, ~203-321 ms
  decode anchors + NMS -> palm boxes
  if no palm:  stay SEARCHING (optionally skip N frames to save CPU)
  else:
    roi = palm_box -> square -> scale ~2.6x (palm->hand ROI, BlazePalm convention)
    crop+rotate -> landmark(224)
    if presence >= MIN_HAND_PRESENCE:
        roi_next = landmarks_to_roi(landmarks)   # transform above
        -> TRACKING
    else: stay SEARCHING

TRACKING (landmark-only, ~62-102 ms):
  crop+rotate(roi_next) -> landmark(224)
  if presence < MIN_HAND_PRESENCE:  -> SEARCHING (re-detect next frame)
  else:
    bbox = landmark_bbox(landmarks)
    if IoU(bbox, roi_next) < MIN_TRACKING:  -> SEARCHING
    else:
        roi_next = landmarks_to_roi(landmarks)
        stay TRACKING
```

Note the two ROI expansions differ: palm-box→hand-ROI uses ~2.6x (BlazePalm, in the existing hand-landmark research), whereas landmarks→next-ROI uses the 2.0x / shift_y -0.1 / square_long constants above.

[REF: hand_landmark_tracking_cpu.pbtxt — palm detection gated by "Drops the incoming image if enough hands have already been identified from the previous image"; HandLandmarkLandmarksToRoi reuses ROI on subsequent runs]

---

## Integration notes (HandPipeline)

- Add a tracking state to the hand pipeline: a small class holding `state ∈ {SEARCHING, TRACKING}`, `roi_next` (rotated rect: cx, cy, w, h, theta), and last landmark bbox. Per-frame `step(frame)` switches on state per the machine above.
- `landmarks_to_roi(landmarks)` and the IoU gate are **pure numpy → host-unit-testable** without Pi hardware (matches the existing `hand_detector.py` design rule: defer cv2, keep geometry pure). The cv2 crop+rotate+warpAffine stays in the on-device capture path.
- Reuse the existing palm anchor-decode + NMS from `hand_detector.py`; tracking only changes *when* it runs, not *how*.
- Rate-limit interaction: when TRACKING the per-frame cost is just landmark (~62–102 ms → 10–16 fps), so `detect.every_n` can drop toward 1 in TRACKING and rise in SEARCHING. Keep hand vs COCO detector mutually-exclusive modes to stay in the CPU budget.
- Face/pose milestone: same `state machine` class generalizes — only the model I/O (192/224 detector, 256 landmark) and landmark count (478 / 33) change. Defer until the hand tracking is verified.

---

## Sources + confidence

- On-Pi HTTP verification of all 6 face/pose/hand URLs (HTTP/2 206 + content-range byte sizes), this date — **HIGH**
- developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker (re-trigger conditions, thresholds, video-mode ROI reuse) — **HIGH**
- github google-ai-edge/mediapipe `hand_landmark/hand_landmark_landmarks_to_roi.pbtxt` (scale_x/y 2.0, shift_y -0.1, square_long) — **HIGH**
- github google-ai-edge/mediapipe `hand_landmark/calculators/hand_landmarks_to_rect_calculator.cc` (wrist=0, PIP joints 4/6/8, kTargetAngle π/2) — **HIGH**
- github google-ai-edge/mediapipe `hand_landmark/hand_landmark_tracking_cpu.pbtxt` (state machine: palm-detect gating, HandLandmarkLandmarksToRoi) — **HIGH**
- developers.google.com/edge/mediapipe/solutions/vision/face_landmarker (478 pts, 192 detector / 256 mesh, blendshapes off by default) — **HIGH**
- developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker (33 pts, 224 detector / 256 landmark) — **HIGH**
- arxiv 2006.10214 MediaPipe Hands (per-frame-skip tracking rationale, presence scalar) — **MEDIUM**
- Pi-4 fps for face/pose — **MEDIUM/LOW** (extrapolated from measured hand latencies; MUST measure on-device before the milestone)
- BlazeFace/BlazePose exact /255 normalization + anchor counts — **MEDIUM** (dump Interpreter I/O on-device to confirm before coding decode)
