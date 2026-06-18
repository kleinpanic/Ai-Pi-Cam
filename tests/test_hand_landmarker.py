"""
HandLandmarker host tests — real-hand 21-point run, range checks, import isolation.
Network test skipped when OFFLINE=1.
"""
import os
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pytest

_OFFLINE = os.environ.get("OFFLINE", "").strip() not in ("", "0")
network = pytest.mark.skipif(_OFFLINE, reason="OFFLINE=1 set — skipping network tests")

LANDMARK_MODEL_PATH = Path(__file__).parent.parent / "models" / "hand_landmark_lite.tflite"

# Single-hand gesture images: one hand filling most of the frame (what the
# landmark model expects after the palm crop). First reachable wins.
HAND_IMAGE_URLS = [
    "https://storage.googleapis.com/mediapipe-assets/victory.jpg",
    "https://storage.googleapis.com/mediapipe-assets/pointing_up.jpg",
    "https://storage.googleapis.com/mediapipe-assets/fist.jpg",
]


@pytest.fixture(scope="module")
def hand_image_rgb(tmp_path_factory):
    from PIL import Image
    dest = tmp_path_factory.mktemp("hand_img") / "hand.jpg"
    for url in HAND_IMAGE_URLS:
        try:
            urllib.request.urlretrieve(url, dest)
            return np.array(Image.open(dest).convert("RGB"))
        except Exception:
            continue
    return None


def test_import_no_picamera2():
    before = "picamera2" in sys.modules
    import ai_pi_cam.detect.hand_landmarker  # noqa: F401
    after = "picamera2" in sys.modules
    assert not after or before, "hand_landmarker.py must not import picamera2 at module level"


@network
def test_landmark_real_hand(hand_image_rgb):
    from ai_pi_cam.detect.hand_landmarker import HandLandmarker

    if hand_image_rgb is None:
        pytest.skip("No hand image reachable — skipping real-hand landmark run")

    assert LANDMARK_MODEL_PATH.exists(), f"Model not found: {LANDMARK_MODEL_PATH}"

    lm = HandLandmarker(str(LANDMARK_MODEL_PATH), num_threads=4)
    points, presence, handedness = lm.landmark(hand_image_rgb)

    print(f"\n[E2E] image shape: {hand_image_rgb.shape}")
    print(f"[E2E] presence={presence:.4f} handedness={handedness}")
    print(f"[E2E] points[0..3]={[tuple(round(c, 4) for c in p) for p in points[:4]]}")

    assert len(points) == 21, f"Expected 21 points, got {len(points)}"
    for (x, y) in points:
        assert 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0, f"point out of [0,1]: {(x, y)}"
    assert presence > 0.5, f"presence {presence:.4f} on a real hand should exceed 0.5"
    assert handedness in ("Left", "Right")
