---
topic: Qengineering/YoloCam appliance-style AI camera reference
checked: 2026-06-16
confidence: MEDIUM
requirement: DOC-04
---

<!-- [DOC-04] -->

## Summary

Qengineering/YoloCam is an appliance-style AI camera image for Raspberry Pi. This project draws on
its *concepts* — event detection, cooldown/debounce, post-event tail recording, and a browser
live-view — but inverts its privacy/cloud defaults and modernizes the stack. YoloCam ships as a
pre-flashed binary image, not a pip-installable library; its internals (C++/Nginx/HLS) are inferred
from the wiki and documentation, not directly inspectable. Confidence on internal detection params
is therefore MEDIUM.

## Key Findings

- **YoloCam is a binary appliance image**, not a Python package. It cannot be pip-installed or
  directly imported. Reuse is conceptual: event recording pattern, cooldown, post-event prolong,
  browser live-view.
- **Stack modernization in this project**: replaces YoloCam's C++/Nginx/HLS pipeline with
  Python/Flask/MJPEG; replaces the legacy camera stack with picamera2 + libcamera.
- **Privacy defaults inverted**: YoloCam defaults email notifications, Google Drive upload, and GPIO
  triggers ON. This project defaults all to OFF (disabled behind feature flags in config). Opt-in
  only after explicit user configuration.
- **Risky features disabled by default**:
  - Email/Telegram notifications — no credentials committed
  - Google Drive / cloud upload — no OAuth flow
  - GPIO triggering — no hardware pins actuated
  - Public/internet-facing web serving — LAN bind only
- **Appliance concepts adopted**:
  - `EventDetector` FSM: IDLE → (N consecutive qualifying frames) → FIRING → COOLDOWN → IDLE
  - Configurable `event_cooldown_seconds` prevents SD-card flooding
  - Post-event tail recording (`event_tail_seconds`) keeps clip running after detection ends
  - Browser live-view via MJPEG (vs YoloCam's HLS + Nginx — simpler, lower latency for LAN)
- **YoloCam MJPEG/HLS streaming design**: based on wiki docs; YoloCam uses a lightweight Python HTTP
  server streaming `multipart/x-mixed-replace` JPEG frames. This project uses Flask for the same
  purpose (MEDIUM confidence — inferred from documented behavior, not source inspection).
- **Threshold/resolution internal params**: not publicly documented (ships as a flashed image). This
  project sets its own thresholds via config; YoloCam concept mapping only, no internal param reuse.
- **Third-party reference**: external clone path is documented in `third_party/README.md`.
  YoloCam is not vendored into this repo.

## Sources

- `https://github.com/Qengineering/YoloCam` — main repo, README, release notes (appliance binary image, install instructions)
- `https://github.com/Qengineering/YoloCam/wiki` — Settings, Autostart, Triggers, email/Drive/GPIO defaults
- `third_party/README.md` — this project's external-clone path convention for YoloCam reference material
