# YoloCam — Upstream Reference and Feature Mapping

[Qengineering/YoloCam](https://github.com/Qengineering/YoloCam) is an appliance-style AI camera
reference for the Raspberry Pi that ships as a pre-flashed Raspberry Pi OS image running a
C++ / nginx / HLS pipeline. [upstream-reference] This project treats YoloCam as a concept
reference — we adopt its appliance-layer ideas (event detection, cooldown, post-event tail,
browser live-view) but replace the implementation stack with Python + Flask MJPEG and invert
its privacy defaults. [implemented-here]

> **Confidence note:** YoloCam ships as a binary image, not as inspectable source. The feature
> descriptions below are drawn from the YoloCam wiki, README, and release notes. Internal
> detection thresholds and exact pipeline parameters are MEDIUM confidence (inferred, not
> source-verified). See `docs/research/yolocam-reference.md` for full sourcing.

---

## What YoloCam Provides (Conceptual)

These features are described as they exist in the YoloCam upstream reference. None of the
YoloCam code runs in this project. [upstream-reference]

| Feature | Description |
|---------|-------------|
| Event-triggered recording | Qualifying detections write snapshots and clips to disk |
| Post-event recording tail (`rec_prolong`) | Recording continues for N seconds after detection ends |
| Cooldown / debounce | Suppresses re-triggering during a quiet window after an event |
| Browser live-view | Annotated stream watchable in a browser on the LAN |
| Email / Telegram notifications | Triggered on detection event; default-on in YoloCam |
| Google Drive upload | Clips and snapshots sent to cloud; default-on in YoloCam |
| GPIO triggering | Hardware pin actuated on detection; default-on in YoloCam |
| Class-based event filtering | Detection threshold per-label (details inferred from wiki; MEDIUM confidence) |

---

## What We Changed / Inverted

[implemented-here]

| YoloCam | This Project |
|---------|--------------|
| C++ / nginx / HLS streaming pipeline | Python + Flask MJPEG (lower latency, no nginx, LAN-only) |
| Legacy firmware camera stack | libcamera / picamera2 (modern; Bookworm / trixie) |
| Notifications / cloud / GPIO default-ON | Disabled by default; opt-in via feature flags in config |
| Pre-flashed binary image distribution | Open Python source; reproducible from docs and scripts |
| OpenCV V4L2 direct capture | picamera2 dual-stream (main + lores) — single CSI instance |
| `tflite-runtime` (frozen at Python ≤3.11) | `ai-edge-litert` 2.1.5 (Python 3.13 aarch64 support) |
| Internet-reachable or public defaults | LAN-only bind; no public web serving |

---

## Feature Mapping

Where each YoloCam concept lands in this project's source. [implemented-here]

| YoloCam Concept | This Project's Implementation |
|-----------------|-------------------------------|
| Event-triggered recording | `src/ai_pi_cam/events/recorder.py` — `EventRecorder` class |
| Post-event recording tail | `events.tail_seconds` in config (default 5 s) |
| Cooldown / debounce | `src/ai_pi_cam/events/detector.py` — `EventDetector` FSM: IDLE → FIRING → COOLDOWN → IDLE |
| Configurable cooldown window | `events.cooldown_seconds` in config |
| Browser live-view | `src/ai_pi_cam/web/server.py` — Flask MJPEG server; `http://<pi-ip>:8080/` |
| Notifications (disabled by default) | `src/ai_pi_cam/integrations/notify.py` stub; `features.notifications_enabled: false` [optional-credentialed] |
| Cloud / Google Drive upload (disabled) | `src/ai_pi_cam/integrations/cloud.py` stub; `features.cloud_enabled: false` [optional-credentialed] |
| GPIO triggering (disabled) | `src/ai_pi_cam/integrations/gpio.py` stub; `features.gpio_enabled: false` [optional-credentialed] |

To opt into any disabled feature, edit `config/examples/config.example.yaml` and follow the
instructions in `docs/DEPLOYMENT.md`. No credentials are committed to this repo.

---

## What Was NOT Adopted

These YoloCam capabilities are deliberately out of scope for this project. [out-of-scope]

- **Cloud / Google Drive upload as a default** — violates the zero-cloud / zero-credential
  constraint. Opt-in only, and only after the user configures credentials outside the repo.
- **Default-on email / Telegram notifications** — requires external credentials and a
  privacy review outside the scope of v1.
- **HLS + nginx + FFmpeg pipeline** — heavy (~10 s latency), requires the old firmware camera
  stack, and is incompatible with the modern libcamera / picamera2 path used here.
- **Pre-flashed binary distribution model** — this project is source-controlled and
  reproducible from a documented script sequence; a binary image is the opposite of that goal.
- **GPIO triggers on by default** — hardware actuation without explicit configuration is
  a safety concern; GPIO remains a disabled-by-default opt-in stub.

---

## Running YoloCam (External Clone)

YoloCam is **not vendored** in this repository. It ships as a Raspberry Pi OS image, not as
a pip-installable package. Per `third_party/README.md`, upstream references are either used
as design blueprints (this case) or archived as named subdirectories with a recorded commit
hash. YoloCam is blueprint-only.

To explore YoloCam upstream:

```bash
# External reference — read their README for image-flash instructions
# https://github.com/Qengineering/YoloCam
```

For **this project's** live detection appliance:

```bash
bash scripts/run_tflite_detection.sh
```

For service / autostart deployment:

```bash
bash scripts/deploy_rpi_service.sh
```

---

## Sources

- `https://github.com/Qengineering/YoloCam` — main repo, README, wiki (Settings, Autostart,
  Triggers, email/Drive/GPIO defaults). Checked 2026-06-16. [upstream-reference]
- `https://github.com/Qengineering/YoloCam/wiki` — appliance configuration and notification
  defaults. Checked 2026-06-16. [upstream-reference]
- `docs/research/yolocam-reference.md` — this project's internal research notes with
  confidence ratings and source citations.
- `third_party/README.md` — external-clone and vendoring policy for this project.
