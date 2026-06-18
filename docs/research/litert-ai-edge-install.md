---
topic: ai-edge-litert (LiteRT) install on Raspberry Pi 4 — tflite-runtime replacement
checked: 2026-06-16
confidence: HIGH
requirement: DOC-04
---

<!-- [DOC-04] -->

## Summary

TensorFlow Lite was renamed to LiteRT; the Python package is now `ai-edge-litert`, not
`tflite-runtime`. The old `tflite-runtime` is frozen at version 2.14.0 and has no Python 3.12/3.13
wheels — it cannot be installed on this Pi's Python 3.13.5. `ai-edge-litert` 2.1.5 ships
cp38–cp314 manylinux_2_27 aarch64 wheels; the cp313 aarch64 wheel was verified by direct download
on eulerpi4 (glibc 2.41, aarch64) on 2026-06-16. The Interpreter API is identical — migration is a
one-line import swap.

## Key Findings

- **Rename**: TensorFlow Lite → LiteRT (~2024). All future fixes and performance updates land in
  `ai-edge-litert` only; `tflite-runtime` is frozen.
- **Cannot install on Python 3.13**: `tflite-runtime` frozen at 2.14.0 (Oct 2023), Python 3.8–3.11
  only. Running `pip install tflite-runtime` on this Pi (Python 3.13.5) fails with
  "Could not find a version that satisfies the requirement".
- **`ai-edge-litert` 2.1.5** (May 2026): ships cp38–cp314 manylinux_2_27 aarch64 wheels.
  The `ai_edge_litert-2.1.5-cp313-cp313-manylinux_2_27_aarch64.whl` was directly downloaded on
  eulerpi4 (Python 3.13.5, glibc 2.41 ≫ manylinux_2_27 requirement), 2026-06-16.
- **Import swap** (one line):
  ```python
  # Old (frozen, unusable on Python 3.13):
  from tflite_runtime.interpreter import Interpreter
  # New (LiteRT, drop-in):
  from ai_edge_litert.interpreter import Interpreter
  ```
- **Identical Interpreter API**: `allocate_tensors()`, `get_input_details()`, `set_tensor()`,
  `invoke()`, `get_tensor()`, `get_output_details()` — all unchanged. Same `.tflite` model format.
- **Do NOT use full tensorflow** (`tf.lite`) for inference-only: multi-hundred-MB install, slow on
  Pi 4, unnecessary.
- **Verified working on eulerpi4** (2026-06-17):
  ```
  $ python -c "from ai_edge_litert.interpreter import Interpreter; print('litert import ok')"
  litert import ok
  ```
- **requirements.txt pin**: `ai-edge-litert==2.1.5` (installed alongside Flask==3.1.3 and
  python-dotenv==1.2.2 in the project venv).
- **Install command** (inside `--system-site-packages` venv on Pi):
  ```bash
  pip install ai-edge-litert
  ```

## Sources

- `https://pypi.org/project/ai-edge-litert/` — version 2.1.5, Python 3.8–3.14, aarch64 manylinux wheels (HIGH)
- `https://pypi.org/project/tflite-runtime/` — frozen at 2.14.0, Python ≤3.11 (HIGH)
- `https://developers.google.com/edge/litert/migration` — import swap, Interpreter API compatibility (HIGH)
- `https://developers.googleblog.com/tensorflow-lite-is-now-litert/` — TFLite→LiteRT rename, all future updates LiteRT-only (HIGH)
- eulerpi4 live `pip download ai-edge-litert` → cp313 aarch64 wheel, 2026-06-16 (HIGH)
- eulerpi4 live `python -c "from ai_edge_litert.interpreter import Interpreter; print('litert import ok')"`, 2026-06-17 (HIGH)
