"""Integration test suite for the three analysis modes — OBJECTS, PEOPLE, HANDS —
each run on a KNOWN real image with real LiteRT inference (no mocks), asserting the
mode actually works end-to-end. Tests the public APIs (stable across the hand-tracking
rework). Network-gated: set OFFLINE=1 to skip the image downloads.

Run: PYTHONPATH=src ./.venv/bin/python3 -m pytest tests/test_modes_integration.py -q
"""
import os
import urllib.request
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

_OFFLINE = os.environ.get("OFFLINE", "").strip() not in ("", "0")
network = pytest.mark.skipif(_OFFLINE, reason="OFFLINE=1 — skipping network image tests")

_ROOT = Path(__file__).resolve().parents[1]
SSD = str(_ROOT / "models" / "ssd_mobilenet_v2_coco_quant_postprocess.tflite")
LABELS = str(_ROOT / "models" / "coco_labels.txt")
PALM = str(_ROOT / "models" / "palm_detection_lite.tflite")
HAND_LM = str(_ROOT / "models" / "hand_landmark_lite.tflite")

# Known test images (verified resolvable):
CAT_URL = "https://raw.githubusercontent.com/google-coral/test_data/master/cat.bmp"
PERSON_URL = "https://storage.googleapis.com/download.tensorflow.org/example_images/grace_hopper.jpg"
HAND_URL = "https://storage.googleapis.com/mediapipe-assets/victory.jpg"
TWO_HANDS_URL = "https://storage.googleapis.com/mediapipe-assets/right_hands.jpg"


def _img(url, name, tmp_path_factory):
    p = tmp_path_factory.mktemp("imgs") / name
    urllib.request.urlretrieve(url, p)
    return np.array(Image.open(p).convert("RGB"))


@pytest.fixture(scope="session")
def cat_rgb(tmp_path_factory):
    return _img(CAT_URL, "cat.bmp", tmp_path_factory)


@pytest.fixture(scope="session")
def person_rgb(tmp_path_factory):
    return _img(PERSON_URL, "person.jpg", tmp_path_factory)


@pytest.fixture(scope="session")
def hand_rgb(tmp_path_factory):
    return _img(HAND_URL, "hand.jpg", tmp_path_factory)


@pytest.fixture(scope="session")
def two_hands_rgb(tmp_path_factory):
    return _img(TWO_HANDS_URL, "two_hands.jpg", tmp_path_factory)


# --------------------------------------------------------------------------
# OBJECTS mode — COCO detector finds the right class on a known image
# --------------------------------------------------------------------------
@network
def test_objects_mode_detects_cat(cat_rgb):
    from ai_pi_cam.detect.detector import Detector
    det = Detector(SSD, LABELS, threshold=0.4, classes=())
    labels = [d.label for d in det.detect(cat_rgb)]
    assert "cat" in labels, f"OBJECTS mode should find a cat; got {labels}"


@network
def test_objects_mode_detects_person(person_rgb):
    from ai_pi_cam.detect.detector import Detector
    det = Detector(SSD, LABELS, threshold=0.4, classes=())
    labels = [d.label for d in det.detect(person_rgb)]
    assert "person" in labels, f"OBJECTS mode should find a person; got {labels}"


# --------------------------------------------------------------------------
# PEOPLE mode — person-class filter keeps person, drops non-person
# --------------------------------------------------------------------------
@network
def test_people_mode_keeps_person(person_rgb):
    from ai_pi_cam.detect.detector import Detector
    det = Detector(SSD, LABELS, threshold=0.4, classes=())
    people = [d for d in det.detect(person_rgb) if d.label == "person"]
    assert people, "PEOPLE mode should detect at least one person"
    assert all(d.label == "person" for d in people)


@network
def test_people_mode_drops_non_person(cat_rgb):
    from ai_pi_cam.detect.detector import Detector
    det = Detector(SSD, LABELS, threshold=0.4, classes=())
    people = [d for d in det.detect(cat_rgb) if d.label == "person"]
    assert not people, f"PEOPLE mode should report no person on a cat image; got {people}"


# --------------------------------------------------------------------------
# HANDS mode — pipeline returns a hand with 21 normalized landmarks
# (tests the public process() contract preserved across the tracking rework)
# --------------------------------------------------------------------------
@network
def test_hands_mode_detects_hand_with_21_landmarks(hand_rgb):
    from ai_pi_cam.detect.hand_pipeline import HandPipeline
    pipe = HandPipeline(PALM, HAND_LM, hand_threshold=0.3, presence_threshold=0.3, max_hands=4)
    hands = pipe.process(hand_rgb)
    assert hands, "HANDS mode should detect at least one hand on victory.jpg"
    h = hands[0]
    assert len(h.landmarks) == 21, f"expected 21 landmarks, got {len(h.landmarks)}"
    for (x, y) in h.landmarks:
        assert 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0, f"landmark out of [0,1]: {(x, y)}"
    assert h.handedness in ("Left", "Right")
    assert 0.0 <= h.score <= 1.0


@network
def test_hands_landmarks_inside_palm_box(hand_rgb):
    """Sanity: the landmark centroid should fall near/inside the detected hand box —
    catches gross back-transform misalignment (the live 'off-center' symptom)."""
    from ai_pi_cam.detect.hand_pipeline import HandPipeline
    pipe = HandPipeline(PALM, HAND_LM, hand_threshold=0.3, presence_threshold=0.3, max_hands=4)
    hands = pipe.process(hand_rgb)
    assert hands, "need a hand to check alignment"
    h = hands[0]
    cx = sum(x for x, _ in h.landmarks) / 21.0
    cy = sum(y for _, y in h.landmarks) / 21.0
    x1, y1, x2, y2 = h.box
    # landmark centroid should be within the box expanded by a margin (not off in a corner)
    mx, my = 0.25 * (x2 - x1), 0.25 * (y2 - y1)
    assert (x1 - mx) <= cx <= (x2 + mx), f"landmark centroid x={cx:.3f} far from box {h.box}"
    assert (y1 - my) <= cy <= (y2 + my), f"landmark centroid y={cy:.3f} far from box {h.box}"


@network
def test_hands_mode_resolves_two_spread_hands(two_hands_rgb):
    """Two spread hands must both resolve via the multi-region palm sweep
    (full-frame-only detect yields 0 on this wide image — that was the bug)."""
    from ai_pi_cam.detect.hand_pipeline import HandPipeline
    pipe = HandPipeline(PALM, HAND_LM, hand_threshold=0.3, presence_threshold=0.3, max_hands=4)
    hands = pipe.process(two_hands_rgb)
    assert len(hands) >= 2, f"expected >=2 hands on a two-hand image, got {len(hands)}"
    for h in hands:
        assert len(h.landmarks) == 21
        assert h.handedness in ("Left", "Right")


# --------------------------------------------------------------------------
# Mode isolation — AppState.set_mode must clear both artifact lists atomically
# on a real mode change, preventing stale detections/hands from prior mode.
# --------------------------------------------------------------------------

class _FakeSettings:
    detect_mode = "coco"
    detect_threshold = 0.5
    hand_threshold = 0.5
    preprocess_mode = "auto"
    hud_theme = "phosphor"


def _fake_detection():
    from ai_pi_cam.detect.labels import Detection
    return Detection(box=(0.1, 0.1, 0.5, 0.5), label="person", score=0.72)


def _fake_hand():
    from types import SimpleNamespace
    return SimpleNamespace(
        handedness="Left",
        score=0.85,
        landmarks=[(0.5, 0.5)] * 21,
        box=(0.1, 0.1, 0.5, 0.5),
    )


def test_mode_switch_clears_stale_detections_and_hands():
    """Switching from one mode to another must atomically empty both lists so the
    very next display frame draws zero artifacts from the prior mode."""
    from ai_pi_cam.web.state import AppState

    state = AppState(_FakeSettings())
    state.publish([_fake_detection()], [_fake_hand()], 10.0, mode="coco")
    assert state.detections != []
    assert state.hands != []

    state.set_mode("hand")
    assert state.detections == [], "set_mode must clear detections on mode change"
    assert state.hands == [], "set_mode must clear hands on mode change"

    # Same-mode call must NOT clear (no spurious wipe of a publish just done)
    state.publish([_fake_detection()], None, 10.0, mode="hand")
    assert state.detections != []
    state.set_mode("hand")  # same mode — no change
    assert state.detections != [], "same-mode set_mode must not clear detections"


def test_mode_switch_publish_none_does_not_resurrect_stale():
    """After a mode switch clears both lists, a publish(None, None, ms) must not
    restore them — the None-skip semantics must not undo the clear."""
    from ai_pi_cam.web.state import AppState

    state = AppState(_FakeSettings())
    state.publish([_fake_detection()], [_fake_hand()], 10.0, mode="coco")
    state.set_mode("hand")
    assert state.detections == []
    assert state.hands == []

    state.publish(None, None, 5.0, mode="hand")
    assert state.detections == [], "publish(None,None) must not restore cleared detections"
    assert state.hands == [], "publish(None,None) must not restore cleared hands"


# --------------------------------------------------------------------------
# ANIMALS mode — COCO animal-class filter
# --------------------------------------------------------------------------

def test_animal_filter_keeps_animals():
    """Pure-Python unit test: the animal filter must pass cat and dog, drop person and car."""
    from ai_pi_cam.detect.detector import COCO_ANIMAL_CLASSES
    from ai_pi_cam.detect.labels import Detection

    dets = [
        Detection(box=(0.0, 0.0, 0.5, 0.5), label="cat",    score=0.9),
        Detection(box=(0.0, 0.0, 0.5, 0.5), label="person", score=0.8),
        Detection(box=(0.0, 0.0, 0.5, 0.5), label="dog",    score=0.7),
        Detection(box=(0.0, 0.0, 0.5, 0.5), label="car",    score=0.6),
    ]
    filtered = [d for d in dets if d.label in COCO_ANIMAL_CLASSES]
    labels = [d.label for d in filtered]
    assert "cat" in labels, f"animal filter should keep cat; got {labels}"
    assert "dog" in labels, f"animal filter should keep dog; got {labels}"
    assert "person" not in labels, f"animal filter should drop person; got {labels}"
    assert "car" not in labels, f"animal filter should drop car; got {labels}"
    assert len(filtered) == 2


def test_animal_filter_drops_non_animals():
    """Pure-Python unit test: filter applied to a list with no animal classes yields empty."""
    from ai_pi_cam.detect.detector import COCO_ANIMAL_CLASSES
    from ai_pi_cam.detect.labels import Detection

    dets = [
        Detection(box=(0.0, 0.0, 0.5, 0.5), label="person", score=0.8),
        Detection(box=(0.0, 0.0, 0.5, 0.5), label="car",    score=0.7),
        Detection(box=(0.0, 0.0, 0.5, 0.5), label="bus",    score=0.6),
    ]
    filtered = [d for d in dets if d.label in COCO_ANIMAL_CLASSES]
    assert filtered == [], f"animal filter on non-animals should be empty; got {filtered}"


@network
def test_animals_mode_keeps_animals(cat_rgb):
    """Network test: detector on cat.bmp → animal filter must include 'cat', exclude 'person'."""
    from ai_pi_cam.detect.detector import COCO_ANIMAL_CLASSES, Detector
    det = Detector(SSD, LABELS, threshold=0.4, classes=())
    animals = [d for d in det.detect(cat_rgb) if d.label in COCO_ANIMAL_CLASSES]
    labels = [d.label for d in animals]
    assert "cat" in labels, f"ANIMALS mode should find a cat in cat.bmp; got {labels}"
    assert "person" not in labels, f"ANIMALS mode should not include person; got {labels}"


@network
def test_animals_mode_drops_non_animals(person_rgb):
    """Network test: detector on Grace Hopper image → animal filter must yield empty list."""
    from ai_pi_cam.detect.detector import COCO_ANIMAL_CLASSES, Detector
    det = Detector(SSD, LABELS, threshold=0.4, classes=())
    animals = [d for d in det.detect(person_rgb) if d.label in COCO_ANIMAL_CLASSES]
    assert not animals, f"ANIMALS mode on person image should yield no animals; got {animals}"


@network
def test_animal_main_frame_recall(cat_rgb):
    """Network test: rot90 cat (lying/sideways) must score cat >= 0.5 at 640x480 input.

    Per ANI-RES: animal mode must recover the rot90/sideways case — requires 640x480
    input per research measurement (cat:0.62 at 640x480 vs person:0.50 at 320x240).
    This test drives the app.py change: run Detector directly on a rot90 cat at the
    same resolution as latest_main (640x480), not the lores 320x240 downscale.
    """
    from ai_pi_cam.detect.detector import COCO_ANIMAL_CLASSES, Detector

    rotated = np.rot90(cat_rgb, k=1)
    det = Detector(SSD, LABELS, threshold=0.5, classes=())
    animals = [d for d in det.detect(rotated) if d.label in COCO_ANIMAL_CLASSES]
    labels = [d.label for d in animals]
    assert "cat" in labels, (
        f"per ANI-RES: rot90 cat must score cat >= 0.5 at 640x480 input; got {labels}"
    )


def test_appstate_accepts_animal_mode():
    """AppState.set_mode('animal') must be accepted, stored, and clear stale artifacts.

    Publishes a fake detection and hand, switches to 'animal' mode, then asserts both
    artifact lists are cleared (proving the stale-clear fires for animal mode, not just
    that the mode string is accepted).
    """
    from ai_pi_cam.web.state import AppState

    state = AppState(_FakeSettings())

    # Publish stale artifacts from a previous (non-animal) run
    state.publish([_fake_detection()], [_fake_hand()], 10.0, mode="coco")
    assert state.detections != [], "pre-condition: detections not empty before mode switch"
    assert state.hands != [], "pre-condition: hands not empty before mode switch"

    result = state.set_mode("animal")
    assert result is True, "set_mode('animal') should return True"
    assert state.mode == "animal", f"state.mode should be 'animal', got {state.mode!r}"
    assert state.detections == [], (
        "set_mode('animal') must clear detections so prior-mode artifacts don't show"
    )
    assert state.hands == [], (
        "set_mode('animal') must clear hands so prior-mode artifacts don't show"
    )
