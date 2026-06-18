"""Pi-only: requires ai-edge-litert and model files in models/.

Prints a before/after thread count, RSS, and per-mode fps table to give
evidence for the inference_threads config value choice.
Run from the project root:
    PYTHONPATH=src ./.venv/bin/python3 scripts/bench_inference.py
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from ai_pi_cam.config.settings import Settings


def _read_threads():
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("Threads:"):
                return int(line.split()[1])
    return -1


def _read_rss_kb():
    # /proc/self/statm field[1] is resident pages; page size = 4 kB on ARM
    with open("/proc/self/statm") as f:
        fields = f.read().split()
    return int(fields[1]) * 4


def _bench_mode(fn, n_warm=10, n_time=20):
    for _ in range(n_warm):
        fn()
    t0 = time.perf_counter()
    for _ in range(n_time):
        fn()
    elapsed = time.perf_counter() - t0
    mean_ms = elapsed / n_time * 1000
    fps = 1000.0 / mean_ms if mean_ms > 0 else 0.0
    return mean_ms, fps


def main():
    cfg_path = Path("config/config.yaml")
    if cfg_path.exists():
        settings = Settings.from_yaml(cfg_path)
    else:
        settings = Settings()

    blank_lores = np.zeros((240, 320, 3), dtype=np.uint8)
    blank_main  = np.zeros((480, 640, 3), dtype=np.uint8)

    before = _read_threads()

    from ai_pi_cam.detect.detector import Detector
    from ai_pi_cam.detect.hand_pipeline import HandPipeline
    from ai_pi_cam.detect.face_detector import FaceDetector

    nt = settings.inference_threads
    detector = Detector(
        settings.model_path, settings.labels_path,
        threshold=settings.detect_threshold,
        classes=settings.detect_classes, num_threads=nt,
    )
    pipeline = HandPipeline(
        settings.hand_model_path, settings.hand_landmark_path,
        hand_threshold=settings.hand_threshold,
        presence_threshold=settings.hand_presence_threshold,
        max_hands=4, num_threads=nt,
    )
    face_detector = FaceDetector(
        settings.face_model_path,
        threshold=settings.face_threshold, num_threads=nt,
    )

    after = _read_threads()
    rss = _read_rss_kb()

    print(f"inference_threads setting : {nt}")
    print(f"Threads before load       : {before}")
    print(f"Threads after load        : {after}")
    print(f"Thread delta              : {after - before}")
    print(f"RSS (kB)                  : {rss}")
    print()

    modes = [
        ("COCO detect",  lambda: detector.detect(blank_lores)),
        ("Hand process", lambda: pipeline.process(blank_main)),
        ("Face detect",  lambda: face_detector.detect(blank_lores)),
    ]
    print(f"{'Mode':<20} {'mean ms':>8}  {'fps':>7}")
    print("-" * 40)
    for name, fn in modes:
        ms, fps = _bench_mode(fn)
        print(f"{name:<20} {ms:>8.2f}  {fps:>7.1f}")


if __name__ == "__main__":
    main()
