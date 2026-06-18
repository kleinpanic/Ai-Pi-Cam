# What's New — Ai-Pi-Cam Release Notes

Per-milestone summary of what each version added. Honest about limitations; hardware claims reference real on-device evidence in [PI_EVIDENCE.md](PI_EVIDENCE.md).

---

## v1.4 — Fidelity, Identity Persistence & Operator Controls

*Phases 16–17, 21 complete (host-side); Phases 18–20 in progress.*

**Five detection modes.** ANIMALS mode (Phase 16) filters the existing COCO detector to 10 animal classes (cat, dog, bird, horse, sheep, cow, elephant, bear, zebra, giraffe) — no new model, no extra CPU, just a class filter mirroring the PEOPLE mode pattern.

**Adaptive color preprocessing** (Phase 17). The inference input path now applies configurable gamma brightening/darkening or CLAHE contrast enhancement before the detector sees the frame. Mode `auto` picks the filter from scene luma statistics (mean green channel). Modes: `none`, `auto`, `gamma_brighten`, `gamma_darken`, `clahe_l`, `grayscale`. Selectable live from the web panel or native HUD.

**Switchable HUD themes** (Phase 17). Three palettes: `phosphor` (green-on-black), `amber`, `mono`. Set in config or toggled live.

**View pipeline + operator HUD controls** (Phase 21). The stream and native HUD now default to a clean color camera view (no preprocessing applied to the display path by default). A view-toggle button switches between the camera view and the model view (the 320×240 preprocessed frame upscaled to 640×480 with a "MODEL VIEW" badge). The native HUD was reorganized into two button rows to make room for the gradient selector (AUTO / NONE / BRIGHT / DARK). Fixed: TARGETS panel label truncation (replaced fixed `[:14]` slice with `getTextSize`-based loop). Fixed: blue color cast on the main stream (the BGR-in-memory picamera2 frame was being double-converted).

**Identity persistence across mode switches** (Phase 20, in progress). The goal: face-2 stays face-2 after switching face→animal→face; person-1 stays person-1 across PEOPLE↔other mode switches. A shared `IdentityTracker` with split active/long-session TTLs (30s active, 600s pool) replaces the per-mode FaceTracker. [host-side implementation; live Pi verification pending]

**Hand fidelity improvements** (Phase 19, in progress). 21-pt skeleton geometry benchmark, IoU gate tuning (0.5→0.3 to handle fast-motion), and per-handedness ordinal labels (RIGHT HAND 1/2, LEFT HAND 1/2) with re-acquisition. [in progress]

**Known CPU-only limits in v1.4.** Animal detection is angle-sensitive at 320×240 lores input (Phase 21 switches ANIMALS to the 640×480 main frame, which recovers the sideways-cat case). Subjects occupying < ~10% of frame area are not recoverable at any resolution — this is a genuine model-capability floor for the COCO SSD/EfficientDet model family. Hand skeleton alignment quality varies with pose; Phase 19 is targeting benchmark improvement.

---

## v1.3 — Adaptive Vision & More Modes

*Phases 14–17.*

**Mode isolation** (Phase 14). Switching detect mode now atomically clears stale detections and hands from the prior mode. A `person` box no longer lingers in the HUD after switching to HANDS. The TOCTOU guard in `AppState.publish()` drops any inference tick that finished after a mode switch.

**Handedness mirror correction** (Phase 14). Geometric L/R handedness is mirror-corrected for the forward-facing OV5647 camera. A chirality sign-flip is applied post-landmark so "Right" labels real right hands.

**Per-session face identity tracking** (Phase 15). FACE mode now assigns stable per-session labels (face-1, face-2, …) to distinct individuals and re-acquires their ID when they leave and return (within a 30s TTL). Re-identification uses a lightweight 16×16 descriptor comparison affordable on Pi 4 CPU. Non-biometric: no identity claims, in-memory only, no enrollment database written to disk by default.

**ANIMALS mode** (Phase 16). See v1.4 above.

**Adaptive preprocessing + HUD themes** (Phase 17). See v1.4 above.

---

## v1.2 — Multi-Person Awareness + Process Isolation

*Phases 13–15.*

**Face detection** (Phase 13). BlazeFace short-range (128×128 input) via `ai-edge-litert` — same pure-numpy SSD anchor decode pattern as BlazePalm. A 4th `detect.mode` value `face` with its own mode button in the web and native HUD.

**Mode isolation + handedness fix** (Phase 14). See v1.3 above.

**Multi-person face identity** (Phase 15). See v1.3 above.

---

## v1.1 — Fine-Grained Recognition (Hands)

*Phases 9, 10, 12.*

**Hand detection MVP** (Phase 9). BlazePalm (`palm_detection_lite.tflite`) via `ai-edge-litert` — pure-numpy SSD 2016-anchor decode + NMS, no mediapipe dependency (mediapipe pip has no Python 3.13 aarch64 wheel). Validated on a real hand image: 0.976 confidence.

**21-point hand skeleton + multi-hand** (Phase 10). `hand_landmark_lite.tflite` crops each detected palm and returns 21 normalized landmarks + presence score + handedness. False-positive guard: crops with low presence score are dropped. Multi-hand: each palm box is processed independently. Wired into the app behind `detect.mode = hand`.

**Rotation-corrected tracking** (Phase 12). The palm crop is now rotation-corrected (aligned to the hand's wrist-to-middle-finger axis) before landmarking, eliminating the skeleton misalignment caused by feeding an un-rotated crop. A DETECT/TRACK state machine runs the 356ms palm sweep only on re-acquire and switches to landmark-only on tracked ROIs: ~2.6x speedup (52ms/19fps tracked). Phantom-hand presence revalidation guard. Multi-hand with per-hand state.

**Inference runtime note.** `mediapipe` has no Python 3.13 aarch64 wheel. This project runs BlazePalm, hand landmark, and BlazeFace models directly through `ai-edge-litert` with pure-numpy pre/post-processing. This gives identical results to the MediaPipe graph for the detection + landmark steps used here, without the mediapipe dependency.

---

## v1.0 — Appliance Foundation

*Phases 1–8.*

**Bootstrap environment** (Phase 1). `scripts/bootstrap_pi.sh` installs the apt camera stack (`python3-picamera2`, `python3-libcamera`, `python3-opencv`, `rpicam-apps`) and creates a `--system-site-packages` venv that inherits them, then pip-installs `ai-edge-litert 2.1.5` (the only TFLite runtime with a Python 3.13 aarch64 wheel — `tflite-runtime` is stuck at Python ≤3.11). Config-driven runtime via `Settings` frozen dataclass + `config.example.yaml`.

**Camera bring-up** (Phase 2). OV5647 on Raspberry Pi OS trixie via `rpicam-hello --list-cameras` (replaces deprecated `libcamera-hello`). Boot config at `/boot/firmware/config.txt` (not the 91-byte stub at `/boot/config.txt`). `camera_auto_detect=1` works without manual `dtoverlay=ov5647`.

**Capture loop** (Phase 3). Single `CameraSource` owns the one Picamera2 instance. Dual-stream: 640×480 RGB888 `main` for display/recording + 320×240 YUV420 `lores` for inference. `LatestFrame` Condition-guarded single-slot buffer fans to multiple consumers.

**Live detection** (Phase 4). TFLite/LiteRT inference on the `lores` stream; EfficientDet-Lite0 or SSD-MobileNet v2 (COCO 80 classes). Config-driven threshold, class allowlist, and inference rate (`every_n`). Boxes + labels + confidence overlay drawn via OpenCV. FPS/inference-ms overlay. Core Value gate: live detection on this exact hardware confirmed with Pi evidence.

**LAN web live-view** (Phase 5). Annotated MJPEG stream via Flask `multipart/x-mixed-replace`. Inference fps decoupled from stream fps. Binds to the LAN only; no auth, no cloud.

**Event recording** (Phase 6). Qualifying detections write a timestamped JPEG snapshot + short H.264 video clip to a configurable local directory. Mandatory debounce: configurable `min_frames`, `cooldown_seconds`, and `tail_seconds` prevent SD card flooding.

**systemd appliance** (Phase 7). `deploy_rpi_service.sh` installs and enables `ai-pi-cam.service`. `Restart=on-failure`, `After=network-online.target`. Notification, cloud, and GPIO feature flags present but disabled by default — require explicit `.env` opt-in.

**Documentation** (Phase 8). Full doc set tagged `[implemented-here]` / `[Pi-required]` / `[upstream-reference]` / `[optional]`. Pi-only evidence checklist in `PI_EVIDENCE.md`. Dated research notes in `docs/research/`.

---

## Versioning note

These version labels (v1.0–v1.4) map to the GSD milestone boundaries in `.planning/ROADMAP.md`. They are development milestones, not published semver releases. The repo does not currently publish versioned packages.
