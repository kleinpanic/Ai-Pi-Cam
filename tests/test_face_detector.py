"""
FaceDetector host tests — pure-numpy anchor generation, decode correctness,
import isolation, and end-to-end validation on a real face image.

Network tests are skipped when OFFLINE=1. The anchor-count-vs-model assertion
runs whenever the model file is present (no network needed once fetched).
"""
import os
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pytest

_OFFLINE = os.environ.get("OFFLINE", "").strip() not in ("", "0")
network = pytest.mark.skipif(_OFFLINE, reason="OFFLINE=1 set — skipping network tests")

FACE_MODEL_PATH = Path(__file__).parent.parent / "models" / "blaze_face_short_range.tflite"

# Single clear-face portraits tried in order; first successful download wins.
FACE_IMAGE_URLS = [
    "https://storage.googleapis.com/download.tensorflow.org/example_images/grace_hopper.jpg",
    "https://storage.googleapis.com/mediapipe-assets/portrait.jpg",
    "https://upload.wikimedia.org/wikipedia/commons/thumb/3/37/Grace_Hopper.jpg/480px-Grace_Hopper.jpg",
]


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def face_image_rgb(tmp_path_factory):
    """Download first reachable face image; return (H,W,3) uint8 RGB array or None."""
    from PIL import Image
    dest = tmp_path_factory.mktemp("face_img") / "face.jpg"
    for url in FACE_IMAGE_URLS:
        try:
            urllib.request.urlretrieve(url, dest)
            return np.array(Image.open(dest).convert("RGB"))
        except Exception:
            continue
    return None


# ---------------------------------------------------------------------------
# Test 1: anchor generation — count matches the live model, centers in [0,1]
# ---------------------------------------------------------------------------

def test_anchor_count_matches_model():
    from ai_pi_cam.detect.face_detector import _generate_anchors, _FACE_ANCHOR_CFG

    anchors = _generate_anchors(_FACE_ANCHOR_CFG)
    assert len(anchors) > 0
    cx, cy = anchors[:, 0], anchors[:, 1]
    assert cx.min() >= 0.0 and cx.max() <= 1.0, "anchor cx out of [0,1]"
    assert cy.min() >= 0.0 and cy.max() <= 1.0, "anchor cy out of [0,1]"

    if not FACE_MODEL_PATH.exists():
        pytest.skip(f"Model not present ({FACE_MODEL_PATH}) — anchor-vs-model check skipped")

    from ai_edge_litert.interpreter import Interpreter
    it = Interpreter(model_path=str(FACE_MODEL_PATH), num_threads=4)
    it.allocate_tensors()
    out = it.get_output_details()
    model_anchors = int(out[0]["shape"][1])
    assert len(anchors) == model_anchors, (
        f"Generated {len(anchors)} anchors != model output dim {model_anchors}"
    )


# ---------------------------------------------------------------------------
# Test 2: decode on synthetic regressor+score arrays
# ---------------------------------------------------------------------------

def test_decode_high_score_anchor():
    from ai_pi_cam.detect.face_detector import (
        _generate_anchors, _FACE_ANCHOR_CFG, _decode_boxes, _sigmoid
    )

    anchors = _generate_anchors(_FACE_ANCHOR_CFG)
    n = len(anchors)
    mid = 238  # anchor near image center (cx,cy ≈ 0.469)
    acx, acy = float(anchors[mid, 0]), float(anchors[mid, 1])
    aw, ah = float(anchors[mid, 2]), float(anchors[mid, 3])
    s = _FACE_ANCHOR_CFG["input_size"]

    # regressors are [N,16]: cols 0-3 box deltas, cols 4-15 keypoints (ignored).
    # Nonzero cx/cy deltas (cols 0,1) so a dropped center-scaling term would fail
    # the test — col0/col1 scale by anchor w/h around the anchor center.
    dcx, dcy = 0.05 * s, -0.04 * s  # in input-pixel units; decoder divides by s
    regressors = np.zeros((n, 16), dtype=np.float32)
    regressors[mid, 0] = dcx
    regressors[mid, 1] = dcy
    regressors[mid, 2] = 0.3 * s  # w = 0.3 normalized
    regressors[mid, 3] = 0.3 * s  # h = 0.3 normalized

    raw_scores = np.full((n,), -10.0, dtype=np.float32)
    raw_scores[mid] = 5.0  # sigmoid(5.0) ≈ 0.9933

    scores = _sigmoid(raw_scores)
    mask = scores >= 0.5
    assert mask.sum() == 1, f"Expected exactly 1 high-score anchor, got {mask.sum()}"

    boxes = _decode_boxes(regressors, anchors, input_size=s)
    kept = boxes[mask]
    kept_scores = scores[mask]

    xmin, ymin, xmax, ymax = kept[0]
    assert xmin < xmax, f"xmin {xmin:.4f} >= xmax {xmax:.4f}"
    assert ymin < ymax, f"ymin {ymin:.4f} >= ymax {ymax:.4f}"
    cx_decoded = (xmin + xmax) / 2.0
    cy_decoded = (ymin + ymax) / 2.0
    # Expected center = anchor center + (delta/s)*anchor_dim. A regression that
    # drops the center-scaling term would leave the center at the bare anchor and
    # fail these assertions (delta is nonzero by construction).
    exp_cx = acx + (dcx / s) * aw
    exp_cy = acy + (dcy / s) * ah
    assert abs(cx_decoded - exp_cx) < 1e-4, f"decoded cx {cx_decoded:.4f} != expected {exp_cx:.4f}"
    assert abs(cy_decoded - exp_cy) < 1e-4, f"decoded cy {cy_decoded:.4f} != expected {exp_cy:.4f}"
    # The center must have MOVED off the bare anchor — guards against a regression
    # that ignores the cx/cy deltas entirely (would pass when deltas were zero).
    assert abs(cx_decoded - acx) > 1e-4, "decoded cx did not move with nonzero delta"
    assert abs(cy_decoded - acy) > 1e-4, "decoded cy did not move with nonzero delta"
    assert abs((xmax - xmin) - 0.3) < 1e-4, f"decoded w {xmax-xmin:.4f} != 0.3"
    assert kept_scores[0] > 0.5


def test_output_selection_handles_transposed_order():
    """L1: FaceDetector selects the box-regressor (shape[-1]==16) and score
    (shape[-1]==1) tensors by shape, not positional order. A model re-exported
    with the two outputs swapped must still decode boxes from the [.,.,16] tensor.

    Pure-numpy: we drive _select_output_indices via a fake interpreter holding
    the output details in REVERSED order (scores first, regressors second).
    """
    from ai_pi_cam.detect.face_detector import FaceDetector, _generate_anchors, _FACE_ANCHOR_CFG

    n = len(_generate_anchors(_FACE_ANCHOR_CFG))
    fd = FaceDetector.__new__(FaceDetector)  # bypass __init__/Interpreter
    # Reversed order: index 0 is the [.,.,1] score tensor, index 1 is [.,.,16].
    fd._out = [
        {"index": 7, "shape": [1, n, 1]},   # scores
        {"index": 9, "shape": [1, n, 16]},  # regressors
    ]
    reg_idx, score_idx = fd._select_output_indices()
    assert reg_idx == 9, f"box regressor tensor must be selected by shape[-1]==16, got index {reg_idx}"
    assert score_idx == 7, f"score tensor must be selected by shape[-1]==1, got index {score_idx}"


def test_decode_filters_low_scores():
    from ai_pi_cam.detect.face_detector import _generate_anchors, _FACE_ANCHOR_CFG, _sigmoid

    anchors = _generate_anchors(_FACE_ANCHOR_CFG)
    n = len(anchors)
    raw_scores = np.full((n,), -5.0, dtype=np.float32)  # sigmoid(-5) ≈ 0.0067
    scores = _sigmoid(raw_scores)
    mask = scores >= 0.5
    assert mask.sum() == 0, "Low scores should all be below threshold 0.5"


# ---------------------------------------------------------------------------
# Test 3: module imports without pulling in cv2 or picamera2 at module scope
# ---------------------------------------------------------------------------

def test_import_isolation():
    cv2_before = "cv2" in sys.modules
    pc2_before = "picamera2" in sys.modules
    import ai_pi_cam.detect.face_detector  # noqa: F401
    assert ("cv2" in sys.modules) == cv2_before or cv2_before, (
        "face_detector.py must not import cv2 at module level"
    )
    assert ("picamera2" in sys.modules) == pc2_before or pc2_before, (
        "face_detector.py must not import picamera2 at module level"
    )


# ---------------------------------------------------------------------------
# Test 4: end-to-end on real face image (network; skipped if all URLs fail)
# ---------------------------------------------------------------------------

@network
def test_face_detection_real_image(face_image_rgb):
    from ai_pi_cam.detect.face_detector import FaceDetector

    if face_image_rgb is None:
        pytest.skip("No face image reachable — skipping E2E")

    assert FACE_MODEL_PATH.exists(), f"Model not found: {FACE_MODEL_PATH}"

    det = FaceDetector(str(FACE_MODEL_PATH), threshold=0.5, num_threads=4)
    detections = det.detect(face_image_rgb)

    print(f"\n[E2E] Image shape: {face_image_rgb.shape}")
    print(f"[E2E] Detections ({len(detections)}):")
    for d in detections:
        print(f"  label={d.label!r} score={d.score:.4f} box={tuple(f'{v:.4f}' for v in d.box)}")

    assert len(detections) >= 1, (
        f"Expected ≥1 face on real face image, got 0. "
        f"Check anchor math and score threshold."
    )

    for d in detections:
        x1, y1, x2, y2 = d.box
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        assert 0.0 <= x1 < x2 <= 1.0, f"box x out of [0,1]: {d.box}"
        assert 0.0 <= y1 < y2 <= 1.0, f"box y out of [0,1]: {d.box}"
        assert 0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0, "box center outside image"
        assert d.label == "face", f"Expected label 'face', got '{d.label}'"
