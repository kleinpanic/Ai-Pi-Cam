# Face Tracker: Non-Biometric Scope and Design Rationale

**Date:** 2026-06-17  
**Phase:** 15 — Multi-Person Identity Tracking  
**Component:** `src/ai_pi_cam/detect/face_tracker.py`

---

## Non-Biometric Scope Statement

### What this tracker IS

- A per-session ordinal label assigner: "face-1", "face-2", etc.
- A tool for distinguishing N distinct individuals present in the same camera view.
- An in-memory state machine that lives only for the duration of the process.

### What this tracker IS NOT

- A face recognition system. It cannot identify who a person is.
- A biometric system. Descriptors cannot reconstruct a face or link to external identity.
- A persistent identity database. No data is written to disk.
- An enrollment system. There is no "add person" interface.

### Why the distinction matters

The 16x16 pixel-patch descriptor is a 768-dimensional float32 vector produced by
downscaling a face crop to 16x16 pixels. This is a coarse appearance cue — it captures
skin tone, hair color, and approximate face shape at low resolution. It is architecturally
incapable of distinguishing two people who look similar in coarse features. It is explicitly
not a face embedding model and has not been trained on face identity.

---

## Design Decisions

### Per-frame assignment: greedy IoU

Consecutive detection frames (~200 ms apart at detect_every_n=3) produce boxes that
shift by less than 10% of frame width for normal head movement. Greedy IoU assignment
(threshold 0.25, normalized box space) matches incoming detections to live tracks
reliably at N=2-4 faces with no appearance model.

**Measured cost on Pi 4 aarch64, Python 3.13.5:** 0.019 ms for 3x3 greedy assignment.
Hungarian assignment (scipy.optimize.linear_sum_assignment) produces identical results
at N≤4 and is not used.

### Re-acquisition: 16x16 patch descriptor

When a tracked face leaves the frame and returns, position alone is unreliable (the
person may return to a different position, or two people may swap positions while one
is off-screen). A 16x16 RGB patch descriptor enables appearance-based re-acquisition:

- **Cost per face, crop+resize:** 0.24–0.88 ms (Pi 4 measured, 50x50 face crop)
- **Cost per cosine similarity (768-dim):** 0.04 ms (Pi 4 measured)
- **Threshold:** 0.75 cosine similarity for re-acquisition match

Descriptor is computed once on first appearance and stored. It is never recomputed
during steady-state per-frame tracking (IoU-matched frames). A positional IoU fallback
covers degenerate cases where the descriptor is zero-norm (very small crops).

### Why not a .tflite face embedder

The authoritative MediaPipe face embedder model (`storage.googleapis.com/mediapipe-models/face_embedder/*`)
returns HTTP 404 as of 2026-06-17. The only verified embedder on GCS is
`image_embedder/mobilenet_v3_small` (4.1 MB, general ImageNet embedder, NOT face-specific).
Measured cost on this board: **18.3 ms per face** at 4 threads — 90x the cost of the
16x16 patch and not face-specific. Community MobileFaceNet `.tflite` models exist
(github.com/sirius-ai/MobileFaceNet_TF) but have no authoritative upstream URL with
reproducible provenance. Neither is appropriate for a non-biometric use case.

---

## Measured Costs (Pi 4, aarch64, Python 3.13.5)

| Operation | Cost |
|-----------|------|
| Greedy IoU assignment, 3 faces | 0.019 ms |
| 16x16 descriptor compute (50x50 crop) | 0.24–0.88 ms |
| Cosine similarity, 768-dim | 0.04 ms |
| Total tracker overhead per frame (4 established faces) | < 0.5 ms |
| MobileNetV3-small embedder (rejected) | 18.3 ms/face |

---

## Configuration

Two Settings fields control tracker behavior (YAML path: `detect:` section):

| Field | Default | Description |
|-------|---------|-------------|
| `face_id_ttl_seconds` | 30.0 | Seconds a lost track holds its ID in the TTL pool |
| `face_id_cap` | 8 | Maximum simultaneous tracked identities; bounds memory |

YAML example:
```yaml
detect:
  face_id_ttl_seconds: 30.0
  face_id_cap: 8
```

Memory upper bound: `id_cap=8` → at most 16 track dicts (8 active + 8 pool),
each holding a 768-float32 vector (~3 KB). Total ≤ 48 KB regardless of session length.

---

## Data Flow

```
FaceDetector.detect(rgb) → list[Detection(label="face")]
FaceTracker.update(raw, rgb) → list[Detection(label="face-N")]
AppState.publish(detections, ...) → web UI / annotator / HUD
```

No annotator, HUD, or web state changes required: `d.label` flows through all three
unchanged. `"face-1"` is 6 chars; HUD truncates at 14 chars — no clipping.

---

## Sources

- Pi 4 direct measurement, 2026-06-17: IoU 0.019ms, descriptor 0.88ms, cosine 0.04ms, MobileNetV3-small 18.3ms
- GCS HTTP verification: `face_embedder/*` = 404, `image_embedder/mobilenet_v3_small` = 200
- hand_pipeline.py `_roi_iou` pattern (project-verified IoU implementation)
- face_detector.py PIL resize pattern (project-standard descriptor crop path)
