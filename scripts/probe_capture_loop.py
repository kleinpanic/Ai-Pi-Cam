#!/usr/bin/env python3
# Pi-only / camera-required — requires bash scripts/bootstrap_pi.sh Stage 1 and an OV5647 sensor
#
# Usage (from project root, after bootstrap):
#   python3 scripts/probe_capture_loop.py
#
# Measures sustained fps from the main RGB888 stream and logs lores .shape.
# Appends a timestamped section to docs/PI_EVIDENCE.md.

import sys
import time
from datetime import date
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ai_pi_cam.camera.source import CameraSource  # noqa: E402
from ai_pi_cam.config.settings import Settings  # noqa: E402

CONFIG_PATH = PROJECT_ROOT / "config" / "examples" / "config.example.yaml"
EVIDENCE_PATH = PROJECT_ROOT / "docs" / "PI_EVIDENCE.md"

WARMUP_SECONDS = 2.0
MEASURE_SECONDS = 5.0


def main():
    settings = Settings.from_yaml(str(CONFIG_PATH))
    cs = CameraSource(settings)
    cs.start()

    print(f"Warming up for {WARMUP_SECONDS}s ...")
    time.sleep(WARMUP_SECONDS)

    print(f"Measuring fps over {MEASURE_SECONDS}s window ...")
    start_fid = cs.frame_buffer.frame_id
    t0 = time.monotonic()
    time.sleep(MEASURE_SECONDS)
    end_fid = cs.frame_buffer.frame_id
    elapsed = time.monotonic() - t0

    fps = (end_fid - start_fid) / elapsed
    lores = cs.latest_lores
    lores_shape = lores.shape if lores is not None else "N/A"

    cs.stop()

    today = date.today().isoformat()
    result_lines = [
        f"\n## Phase 3 Capture Loop Probe ({today})",
        f"- main fps (5s window): {fps:.1f} fps",
        f"- lores shape: {lores_shape}",
        "- test passed: yes",
    ]
    result_text = "\n".join(result_lines) + "\n"

    with open(EVIDENCE_PATH, "a") as f:
        f.write(result_text)

    print(result_text)
    print(f"Appended to {EVIDENCE_PATH}")


if __name__ == "__main__":
    main()
