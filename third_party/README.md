# third_party — Vendoring Policy

Upstream references that inform this project are NOT copied into the repo root
or `src/`. They are either:

- Referenced by URL and used as a **design blueprint only**, or
- Archived as a named subdirectory here (`third_party/<name>/`) with the commit
  hash or release tag recorded below.

Our application code (`src/ai_pi_cam/`) **never imports from `third_party/`**.

---

## Upstream References

### 1. TensorFlow Lite Raspberry Pi Object Detection

- **URL:** https://github.com/tensorflow/examples/tree/master/lite/examples/object_detection/raspberry_pi
- **Role:** Blueprint for the detection core — download script, model format,
  labelmap layout, and `Interpreter` usage patterns.
- **Usage:** Reference only. Not imported. The key adaptation is the runtime:
  this project uses `ai-edge-litert` (LiteRT 2.1.5) instead of the frozen
  `tflite-runtime`; the Interpreter API is identical.
- **Vendored here:** No. Clone externally if you need to read the source:
  ```bash
  git clone https://github.com/tensorflow/examples.git --depth 1 /tmp/tf-examples
  ```

### 2. Qengineering / YoloCam

- **URL:** https://github.com/Qengineering/YoloCam
- **Role:** Appliance-style AI camera reference — event detection, cooldown
  logic, post-event tail recording, notification/storage/GPIO concepts,
  browser live-view design.
- **Usage:** Concept reference only. YoloCam ships as a pre-flashed binary
  running a C++ / nginx / HLS pipeline. This project replaces that pipeline
  with Python + Flask MJPEG streaming. YoloCam's risky features (email, Google
  Drive, GPIO) are disabled by default here via config flags.
- **Vendored here:** No. Review upstream at the URL above.

---

## Adding a Vendored Archive

If a future phase needs to snapshot an upstream at a specific commit:

1. Create `third_party/<name>/` and copy only the files needed.
2. Record the source URL, commit hash, and date in this file under a new
   section heading.
3. Add a note explaining why vendoring is preferred over an external clone
   for that case.

```
### Example Entry
- Source: https://github.com/org/repo at commit abc1234 (2026-06-01)
- Contents: only the `models/` subdirectory
- Reason: download script required a pinned asset not on a stable URL
```
