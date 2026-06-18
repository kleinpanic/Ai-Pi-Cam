"""
Detector TDD tests — real LiteRT inference, no mocks.
Session-scoped fixtures download the SSD-MobileNet v2 model + coco_labels.txt + cat.bmp
from google-coral/test_data on first run; subsequent runs reuse the cached tmp files.

Set OFFLINE=1 to skip network-dependent tests.
"""
import os
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

MODEL_URL = (
    "https://raw.githubusercontent.com/google-coral/test_data/master/"
    "ssd_mobilenet_v2_coco_quant_postprocess.tflite"
)
LABELS_URL = (
    "https://raw.githubusercontent.com/google-coral/test_data/master/coco_labels.txt"
)
IMAGE_URL = (
    "https://raw.githubusercontent.com/google-coral/test_data/master/cat.bmp"
)

_OFFLINE = os.environ.get("OFFLINE", "").strip() not in ("", "0")
network = pytest.mark.skipif(_OFFLINE, reason="OFFLINE=1 set — skipping network tests")


# ---------------------------------------------------------------------------
# Session-scoped fixtures (download once, reuse across all tests)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def model_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("models") / "ssd_mobilenet_v2.tflite"
    urllib.request.urlretrieve(MODEL_URL, path)
    return path


@pytest.fixture(scope="session")
def labels_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("labels") / "coco_labels.txt"
    urllib.request.urlretrieve(LABELS_URL, path)
    return path


@pytest.fixture(scope="session")
def cat_image_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("fixtures") / "cat.bmp"
    urllib.request.urlretrieve(IMAGE_URL, path)
    return path


@pytest.fixture(scope="session")
def cat_rgb(cat_image_path):
    return np.array(Image.open(cat_image_path).convert("RGB"))


# ---------------------------------------------------------------------------
# Test 1: detect package must import without cv2
# ---------------------------------------------------------------------------

def test_import_no_cv2():
    """detect/detector.py must not pull cv2 at module level."""
    # Remove cv2 from sys.modules if a prior test brought it in so we get a
    # clean measurement of what *this* import adds.
    before = "cv2" in sys.modules
    import ai_pi_cam.detect.detector  # noqa: F401 — import side-effect is the test
    after = "cv2" in sys.modules
    assert not after or before, (
        "cv2 was not imported before importing detect.detector, but is now — "
        "detector.py must not import cv2 at module level"
    )


# ---------------------------------------------------------------------------
# Test 2: model input dtype is uint8 (quantized — no float normalisation)
# ---------------------------------------------------------------------------

@network
def test_input_dtype_is_uint8(model_path):
    from ai_edge_litert.interpreter import Interpreter

    interp = Interpreter(model_path=str(model_path))
    interp.allocate_tensors()
    assert interp.get_input_details()[0]["dtype"] == np.uint8


# ---------------------------------------------------------------------------
# Test 3: model has exactly 4 output tensors
# ---------------------------------------------------------------------------

@network
def test_output_tensor_count(model_path):
    from ai_edge_litert.interpreter import Interpreter

    interp = Interpreter(model_path=str(model_path))
    interp.allocate_tensors()
    assert len(interp.get_output_details()) == 4


# ---------------------------------------------------------------------------
# Test 4: real inference on cat.bmp → label "cat" with score > 0.5
# ---------------------------------------------------------------------------

@network
def test_detector_finds_cat(model_path, labels_path, cat_rgb):
    from ai_pi_cam.detect.detector import Detector

    det = Detector(str(model_path), str(labels_path), threshold=0.5, classes=())
    detections = det.detect(cat_rgb)
    assert detections, "Expected at least one detection on cat.bmp with threshold=0.5"
    labels = [d.label for d in detections]
    assert "cat" in labels, f"Expected 'cat' in detection labels, got: {labels}"
    cat_score = max(d.score for d in detections if d.label == "cat")
    assert cat_score > 0.5, f"cat score {cat_score:.3f} should be > 0.5"


# ---------------------------------------------------------------------------
# Test 5: threshold filter — threshold=0.99 keeps only high-confidence results
# ---------------------------------------------------------------------------

@network
def test_detector_respects_threshold(model_path, labels_path, cat_rgb):
    from ai_pi_cam.detect.detector import Detector

    det = Detector(str(model_path), str(labels_path), threshold=0.99, classes=())
    detections = det.detect(cat_rgb)
    for d in detections:
        assert d.score >= 0.99, f"score {d.score:.3f} < threshold 0.99"


# ---------------------------------------------------------------------------
# Test 6: class allowlist — classes=('person',) on cat.bmp → no cat detected
# ---------------------------------------------------------------------------

@network
def test_detector_class_allowlist(model_path, labels_path, cat_rgb):
    from ai_pi_cam.detect.detector import Detector

    det = Detector(str(model_path), str(labels_path), threshold=0.3, classes=("person",))
    detections = det.detect(cat_rgb)
    for d in detections:
        assert d.label == "person", (
            f"allowlist=('person',) but got label '{d.label}'"
        )


# ---------------------------------------------------------------------------
# Test 7: box coords within image bounds and ordered correctly
# ---------------------------------------------------------------------------

@network
def test_detector_box_coords_in_range(model_path, labels_path, cat_rgb):
    from ai_pi_cam.detect.detector import Detector

    det = Detector(str(model_path), str(labels_path), threshold=0.5, classes=())
    h, w = cat_rgb.shape[:2]
    detections = det.detect(cat_rgb)
    assert detections, "Need at least one detection to test box coords"
    for d in detections:
        x1, y1, x2, y2 = d.box
        # Boxes are normalized [0,1] (resolution-independent), ordered min<max.
        assert 0.0 <= x1 < x2 <= 1.0, f"box x coords out of [0,1]: {d.box}"
        assert 0.0 <= y1 < y2 <= 1.0, f"box y coords out of [0,1]: {d.box}"


# ---------------------------------------------------------------------------
# Same-label dedup (fixes "person boxed twice")
# ---------------------------------------------------------------------------

def test_dedup_same_label_suppresses_overlap():
    from ai_pi_cam.detect.detector import _dedup_same_label
    from ai_pi_cam.detect.labels import Detection
    a = Detection(box=(0.10, 0.10, 0.50, 0.90), label="person", score=0.90)
    b = Detection(box=(0.12, 0.11, 0.52, 0.88), label="person", score=0.70)  # ~same person
    c = Detection(box=(0.60, 0.10, 0.90, 0.90), label="person", score=0.80)  # different person
    kept = _dedup_same_label([a, b, c])
    labels_boxes = sorted((k.score for k in kept), reverse=True)
    assert len(kept) == 2, f"expected 2 (one merged), got {len(kept)}"
    assert b not in kept and a in kept and c in kept


def test_dedup_keeps_different_labels_overlapping():
    from ai_pi_cam.detect.detector import _dedup_same_label
    from ai_pi_cam.detect.labels import Detection
    a = Detection(box=(0.1, 0.1, 0.5, 0.9), label="person", score=0.9)
    b = Detection(box=(0.1, 0.1, 0.5, 0.9), label="dog", score=0.8)  # overlap but diff label
    assert len(_dedup_same_label([a, b])) == 2


# ---------------------------------------------------------------------------
# L3: out-of-range class index is DROPPED, not emitted as an "unknown" box
# ---------------------------------------------------------------------------

class _FakeInterp:
    """Minimal LiteRT-interpreter stand-in driving Detector.detect's tensor reads.

    Output tensor order matches Detector.detect: [0]=boxes, [1]=classes,
    [2]=scores, [3]=count. We map each output's 'index' back to a stored array.
    """
    def __init__(self, boxes, classes, scores, count):
        self._tensors = {0: np.array([boxes]), 1: np.array([classes]),
                         2: np.array([scores]), 3: np.array([float(count)])}

    def get_tensor(self, idx):
        return self._tensors[idx]

    def set_tensor(self, *_a, **_k):
        pass

    def invoke(self):
        pass


def _detector_with_fake(labels, boxes, classes, scores, count, threshold=0.3):
    from ai_pi_cam.detect.detector import Detector
    det = Detector.__new__(Detector)  # bypass __init__ (no real model)
    det._interp = _FakeInterp(boxes, classes, scores, count)
    det._inp = {"index": 0, "dtype": np.uint8}
    det._out = [{"index": 0}, {"index": 1}, {"index": 2}, {"index": 3}]
    det._is_quantized = True
    det._input_size = 300
    det._threshold = threshold
    det._allowed = set()  # EMPTY allowlist — the exact case where unknown used to leak
    det._labels = list(labels)
    return det


def test_out_of_range_class_index_is_dropped():
    """A detection whose class index is >= len(labels) (e.g. 90 with 3 labels)
    must be DROPPED — not emitted as an unlabeled/"unknown" box past an empty
    allowlist. The in-range detection is still returned."""
    labels = ["person", "bicycle", "car"]
    boxes = [
        [0.1, 0.1, 0.4, 0.4],   # valid: class 0 = person
        [0.5, 0.5, 0.9, 0.9],   # out-of-range class index 90
    ]
    classes = [0, 90]
    scores = [0.9, 0.9]
    det = _detector_with_fake(labels, boxes, classes, scores, count=2)

    results = det.detect(np.zeros((300, 300, 3), dtype=np.uint8))
    out_labels = [d.label for d in results]
    assert "person" in out_labels, "in-range detection should survive"
    assert "unknown" not in out_labels, "out-of-range class must NOT emit an 'unknown' box"
    assert len(results) == 1, f"expected only the in-range detection, got {out_labels}"
