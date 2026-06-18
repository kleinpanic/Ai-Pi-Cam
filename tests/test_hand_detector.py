"""
HandDetector host tests — pure-numpy anchor generation, decode correctness,
import isolation, and end-to-end validation on a real hand image.

Network tests are skipped when OFFLINE=1.
"""
import os
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pytest

_OFFLINE = os.environ.get("OFFLINE", "").strip() not in ("", "0")
network = pytest.mark.skipif(_OFFLINE, reason="OFFLINE=1 set — skipping network tests")

PALM_MODEL_PATH = Path(__file__).parent.parent / "models" / "palm_detection_lite.tflite"

# Hand image URLs tried in order; first successful download wins.
# These are single-hand gesture images (one hand filling most of the frame)
# which the palm detector was designed for.  The wide two-hand right_hands.jpg
# produces < 0.3 scores when down-sampled to 192x192 because the hands are too small.
HAND_IMAGE_URLS = [
    "https://storage.googleapis.com/mediapipe-assets/victory.jpg",
    "https://storage.googleapis.com/mediapipe-assets/pointing_up.jpg",
    "https://storage.googleapis.com/mediapipe-assets/fist.jpg",
    "https://upload.wikimedia.org/wikipedia/commons/thumb/6/6e/Open_hand.jpg/480px-Open_hand.jpg",
    "https://storage.googleapis.com/mediapipe-assets/right_hands.jpg",
]


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def hand_image_rgb(tmp_path_factory):
    """Download first reachable hand image; return (H,W,3) uint8 RGB array or None."""
    from PIL import Image
    dest = tmp_path_factory.mktemp("hand_img") / "hand.jpg"
    for url in HAND_IMAGE_URLS:
        try:
            urllib.request.urlretrieve(url, dest)
            return np.array(Image.open(dest).convert("RGB"))
        except Exception:
            continue
    return None


# ---------------------------------------------------------------------------
# Test 1: anchor generation produces exactly 2016 anchors, centers in [0,1]
# ---------------------------------------------------------------------------

def test_anchor_count_and_range():
    from ai_pi_cam.detect.hand_detector import _generate_anchors, _ANCHOR_CFG

    anchors = _generate_anchors(_ANCHOR_CFG)
    assert len(anchors) == 2016, f"Expected 2016 anchors, got {len(anchors)}"
    cx, cy = anchors[:, 0], anchors[:, 1]
    assert cx.min() >= 0.0 and cx.max() <= 1.0, "anchor cx out of [0,1]"
    assert cy.min() >= 0.0 and cy.max() <= 1.0, "anchor cy out of [0,1]"


# ---------------------------------------------------------------------------
# Test 2: decode on synthetic regressor+score arrays
# ---------------------------------------------------------------------------

def test_decode_high_score_anchor():
    from ai_pi_cam.detect.hand_detector import (
        _generate_anchors, _ANCHOR_CFG, _decode_boxes, _sigmoid
    )

    anchors = _generate_anchors(_ANCHOR_CFG)
    mid = 1008  # anchor near image center
    acx, acy = float(anchors[mid, 0]), float(anchors[mid, 1])

    # Build synthetic regressors: anchor mid has a box of size 0.3 * 192 centered at anchor
    # Decode formula: cx = regr[0]/192 * anchor_w + anchor_cx  (anchor_w=1.0)
    #                 w  = regr[2]/192 * anchor_w
    # So regr[0] = (target_cx - anchor_cx) * 192 / anchor_w
    # For target cx=anchor_cx, cy=anchor_cy, w=0.3, h=0.3:
    # regr[2] = 0.3 * 192 = 57.6
    regressors = np.zeros((2016, 18), dtype=np.float32)
    regressors[mid, 2] = 0.3 * 192  # w = 0.3 normalized
    regressors[mid, 3] = 0.3 * 192  # h = 0.3 normalized

    raw_scores = np.full((2016,), -10.0, dtype=np.float32)
    raw_scores[mid] = 5.0  # sigmoid(5.0) ≈ 0.9933

    scores = _sigmoid(raw_scores)
    mask = scores >= 0.5

    boxes = _decode_boxes(regressors, anchors, input_size=192)
    kept = boxes[mask]
    kept_scores = scores[mask]

    assert mask.sum() == 1, f"Expected exactly 1 high-score anchor, got {mask.sum()}"

    xmin, ymin, xmax, ymax = kept[0]
    assert xmin < xmax, f"xmin {xmin:.4f} >= xmax {xmax:.4f}"
    assert ymin < ymax, f"ymin {ymin:.4f} >= ymax {ymax:.4f}"
    # Box center should match anchor center (zero displacement regressors for cx/cy)
    cx_decoded = (xmin + xmax) / 2.0
    cy_decoded = (ymin + ymax) / 2.0
    assert abs(cx_decoded - acx) < 1e-4, f"decoded cx {cx_decoded:.4f} far from anchor {acx:.4f}"
    assert abs(cy_decoded - acy) < 1e-4, f"decoded cy {cy_decoded:.4f} far from anchor {acy:.4f}"
    # Box dimensions should be ~0.3
    assert abs((xmax - xmin) - 0.3) < 1e-4, f"decoded w {xmax-xmin:.4f} != 0.3"
    assert kept_scores[0] > 0.5


def test_decode_filters_low_scores():
    from ai_pi_cam.detect.hand_detector import _generate_anchors, _ANCHOR_CFG, _sigmoid

    anchors = _generate_anchors(_ANCHOR_CFG)
    raw_scores = np.full((2016,), -5.0, dtype=np.float32)  # sigmoid(-5) ≈ 0.0067
    scores = _sigmoid(raw_scores)
    mask = scores >= 0.5
    assert mask.sum() == 0, "Low scores should all be below threshold 0.5"


# ---------------------------------------------------------------------------
# Test 3: module imports without pulling in picamera2
# ---------------------------------------------------------------------------

def test_import_no_picamera2():
    before = "picamera2" in sys.modules
    import ai_pi_cam.detect.hand_detector  # noqa: F401
    after = "picamera2" in sys.modules
    assert not after or before, (
        "hand_detector.py must not import picamera2 at module level"
    )


# ---------------------------------------------------------------------------
# Test 4: end-to-end on real hand image (network; skipped if all URLs fail)
# ---------------------------------------------------------------------------

@network
def test_hand_detection_real_image(hand_image_rgb):
    from ai_pi_cam.detect.hand_detector import HandDetector

    if hand_image_rgb is None:
        pytest.skip("No hand image reachable and no rpicam-still available — skipping E2E")

    assert PALM_MODEL_PATH.exists(), f"Model not found: {PALM_MODEL_PATH}"

    det = HandDetector(str(PALM_MODEL_PATH), threshold=0.5, num_threads=4)
    detections = det.detect(hand_image_rgb)

    print(f"\n[E2E] Image shape: {hand_image_rgb.shape}")
    print(f"[E2E] Detections ({len(detections)}):")
    for d in detections:
        print(f"  label={d.label!r} score={d.score:.4f} box={tuple(f'{v:.4f}' for v in d.box)}")

    assert len(detections) >= 1, (
        f"Expected ≥1 hand on real hand image, got 0. "
        f"Check anchor math and score threshold."
    )

    for d in detections:
        x1, y1, x2, y2 = d.box
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        assert 0.0 <= x1 < x2 <= 1.0, f"box x out of [0,1]: {d.box}"
        assert 0.0 <= y1 < y2 <= 1.0, f"box y out of [0,1]: {d.box}"
        assert 0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0, "box center outside image"
        assert d.label == "hand", f"Expected label 'hand', got '{d.label}'"
