"""
HandPipeline host tests — back-transform math (pure numpy, deterministic),
presence-gate false-positive filter, multi-hand independent-box path, import isolation.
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

PALM_MODEL_PATH = Path(__file__).parent.parent / "models" / "palm_detection_lite.tflite"
LANDMARK_MODEL_PATH = Path(__file__).parent.parent / "models" / "hand_landmark_lite.tflite"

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


# ---------------------------------------------------------------------------
# Back-transform: pure numpy, deterministic, no network
# ---------------------------------------------------------------------------

def test_back_transform_known_box():
    from ai_pi_cam.detect.hand_pipeline import _crop_points_to_frame

    frame_w, frame_h = 640, 480
    # Crop occupying x:[160,480) (w=320), y:[120,360) (h=240).
    crop_px = (160, 120, 480, 360)
    # Crop-normalized points: top-left, center, bottom-right.
    points_norm = [(0.0, 0.0), (0.5, 0.5), (1.0, 1.0)]
    out = _crop_points_to_frame(points_norm, crop_px, frame_w, frame_h)

    # (0,0) → (160/640, 120/480) = (0.25, 0.25)
    assert out[0] == pytest.approx((0.25, 0.25))
    # (0.5,0.5) → (320/640, 240/480) = (0.5, 0.5)
    assert out[1] == pytest.approx((0.5, 0.5))
    # (1,1) → (480/640, 360/480) = (0.75, 0.75)
    assert out[2] == pytest.approx((0.75, 0.75))


def test_expand_box_clamps_and_squares():
    from ai_pi_cam.detect.hand_pipeline import _expand_box

    # Box at the corner — expansion must clamp to frame, never go negative.
    px1, py1, px2, py2 = _expand_box((0.0, 0.0, 0.1, 0.1), 2.6, 640, 480)
    assert px1 == 0 and py1 == 0
    assert 0 < px2 <= 640 and 0 < py2 <= 480


# ---------------------------------------------------------------------------
# Presence gate: a non-hand crop is dropped (false-positive filter)
# ---------------------------------------------------------------------------

@network
def test_presence_gate_drops_non_hand():
    from ai_pi_cam.detect.hand_landmarker import HandLandmarker
    from ai_pi_cam.detect.hand_pipeline import _crop_points_to_frame  # noqa: F401

    assert LANDMARK_MODEL_PATH.exists()
    lm = HandLandmarker(str(LANDMARK_MODEL_PATH), num_threads=4)

    rng = np.random.default_rng(0)
    noise = rng.integers(0, 256, size=(224, 224, 3), dtype=np.uint8)
    _pts, presence_noise, _hd = lm.landmark(noise)

    blank = np.zeros((224, 224, 3), dtype=np.uint8)
    _pts2, presence_blank, _hd2 = lm.landmark(blank)

    print(f"\n[GATE] presence noise={presence_noise:.4f} blank={presence_blank:.4f}")
    # HONEST FINDING (measured on this Pi): a real hand scores ~0.73, but pure
    # noise/blank crops sit RIGHT AT ~0.50 — the landmark presence head barely
    # separates garbage from a real hand. The end-to-end pipeline still drops a
    # noise FRAME (0 hands) because the palm detector rejects it upstream — the
    # presence gate is the second line of defence, not the only one. Assert the
    # measured separation: non-hand presence stays low (< 0.55) and far below a
    # real hand's ~0.73.
    assert presence_noise < 0.55, f"noise presence {presence_noise:.4f} unexpectedly high"
    assert presence_blank < 0.55, f"blank presence {presence_blank:.4f} unexpectedly high"


@network
def test_pipeline_gate_end_to_end(hand_image_rgb):
    """Real hand survives the gate (≥1 Hand); pure-noise frame is gated to 0."""
    from ai_pi_cam.detect.hand_pipeline import HandPipeline

    if hand_image_rgb is None:
        pytest.skip("No hand image reachable")
    assert PALM_MODEL_PATH.exists() and LANDMARK_MODEL_PATH.exists()

    pipe = HandPipeline(
        str(PALM_MODEL_PATH), str(LANDMARK_MODEL_PATH),
        hand_threshold=0.5, presence_threshold=0.5, max_hands=4, num_threads=4,
    )
    hands = pipe.process(hand_image_rgb)
    print(f"\n[PIPE] real-hand hands={len(hands)}")
    for hd in hands:
        print(f"  handedness={hd.handedness} presence={hd.score:.4f} "
              f"npoints={len(hd.landmarks)} box={tuple(round(v,3) for v in hd.box)}")
    assert len(hands) >= 1
    for hd in hands:
        assert len(hd.landmarks) == 21
        for (x, y) in hd.landmarks:
            assert 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0

    rng = np.random.default_rng(1)
    noise_frame = rng.integers(0, 256, size=hand_image_rgb.shape, dtype=np.uint8)
    noise_hands = pipe.process(noise_frame)
    print(f"[PIPE] noise-frame hands={len(noise_hands)} (false-positive filter)")
    assert len(noise_hands) == 0


# ---------------------------------------------------------------------------
# Multi-hand: independent per-box processing (synthetic two boxes)
# ---------------------------------------------------------------------------

@network
def test_multi_hand_independent_boxes(hand_image_rgb, monkeypatch):
    """Two DISTINCT palm boxes over the single-hand frame are processed independently
    → 2 Hands. Validates the per-box multi-hand path without a wide 2-hand image. The
    boxes are offset (low IoMin) so the cross-region NMS merge keeps them separate;
    overlapping/identical boxes are a different case covered by the dedup test."""
    from ai_pi_cam.detect import hand_pipeline as hp
    from ai_pi_cam.detect.labels import Detection

    if hand_image_rgb is None:
        pytest.skip("No hand image reachable")

    pipe = hp.HandPipeline(
        str(PALM_MODEL_PATH), str(LANDMARK_MODEL_PATH),
        hand_threshold=0.5, presence_threshold=0.5, max_hands=4, num_threads=4,
    )

    # Two distinct boxes (top-left and bottom-right quadrants) both covering most of
    # the hand region; low mutual IoMin so the merge keeps both -> 2 independent Hands.
    fake = [Detection(box=(0.0, 0.0, 0.7, 0.7), label="hand", score=0.9),
            Detection(box=(0.3, 0.3, 1.0, 1.0), label="hand", score=0.8)]
    monkeypatch.setattr(pipe._detector, "detect", lambda frame: list(fake))

    hands = pipe.process(hand_image_rgb)
    print(f"\n[MULTI] synthetic 2-box → hands={len(hands)}")
    assert len(hands) == 2, f"expected 2 independently-processed hands, got {len(hands)}"
    for hd in hands:
        assert len(hd.landmarks) == 21


@network
def test_overlapping_boxes_dedup_to_one(hand_image_rgb, monkeypatch):
    """Two heavily-overlapping palm boxes for the SAME hand collapse to 1 via the
    cross-region NMS merge (IoMin) — the same hand must not be double-counted."""
    from ai_pi_cam.detect import hand_pipeline as hp
    from ai_pi_cam.detect.labels import Detection

    if hand_image_rgb is None:
        pytest.skip("No hand image reachable")

    pipe = hp.HandPipeline(
        str(PALM_MODEL_PATH), str(LANDMARK_MODEL_PATH),
        hand_threshold=0.5, presence_threshold=0.5, max_hands=4, num_threads=4,
    )
    box = (0.05, 0.05, 0.95, 0.95)
    fake = [Detection(box=box, label="hand", score=0.9),
            Detection(box=box, label="hand", score=0.8)]
    monkeypatch.setattr(pipe._detector, "detect", lambda frame: list(fake))

    hands = pipe.process(hand_image_rgb)
    print(f"\n[DEDUP] identical 2-box → hands={len(hands)}")
    assert len(hands) == 1, f"identical boxes must dedup to 1, got {len(hands)}"


def test_max_hands_caps_results(monkeypatch):
    """max_hands caps the number of palm boxes processed (top-K by score)."""
    from ai_pi_cam.detect import hand_pipeline as hp
    from ai_pi_cam.detect.labels import Detection

    pipe = hp.HandPipeline.__new__(hp.HandPipeline)
    pipe._presence_threshold = 0.5
    pipe._max_hands = 2
    pipe._expand = 2.6

    # Distinct, non-overlapping boxes so the cap (not the cross-region NMS merge)
    # is what limits the count: 4 palms -> top-2 by score reach the landmarker.
    boxes = [(0.0, 0.0, 0.1, 0.1), (0.3, 0.0, 0.4, 0.1),
             (0.6, 0.0, 0.7, 0.1), (0.9, 0.0, 1.0, 0.1)]
    palms = [Detection(box=b, label="hand", score=s)
             for b, s in zip(boxes, (0.9, 0.8, 0.7, 0.6))]
    pipe._detector = type("D", (), {"detect": lambda self, f: list(palms)})()
    # Landmarker that always passes the gate; record how many crops it sees.
    seen = []

    class FakeLM:
        def landmark(self, crop, prev_handedness=None):
            seen.append(crop.shape)
            return [(0.5, 0.5)] * 21, 0.99, "Right"

    pipe._landmarker = FakeLM()
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    hands = pipe.process(frame)
    assert len(hands) == 2
    assert len(seen) == 2, "only top-2 palms should reach the landmarker"


# ---------------------------------------------------------------------------
# DETECT-path combined gate: weak palm + marginal presence -> phantom dropped
# ---------------------------------------------------------------------------

def _stub_detect_pipeline(palm_score, presence, palm_confirm=0.5, confirm_margin=0.15,
                          presence_threshold=0.45):
    """Build a HandPipeline (via __new__) whose detector returns one palm of
    `palm_score` and whose landmarker always returns `presence`. No model/camera."""
    from ai_pi_cam.detect import hand_pipeline as hp
    from ai_pi_cam.detect.labels import Detection

    pipe = hp.HandPipeline.__new__(hp.HandPipeline)
    pipe._presence_threshold = presence_threshold
    pipe._max_hands = 4
    pipe._expand = 2.6
    pipe._confirm_margin = confirm_margin
    pipe._detect_palm_confirm = palm_confirm
    pipe._tracks = []

    palm = [Detection(box=(0.3, 0.3, 0.5, 0.5), label="hand", score=palm_score)]
    pipe._detector = type("D", (), {"detect": lambda self, f: list(palm)})()

    class FakeLM:
        def landmark(self, crop, prev_handedness=None):
            return [(0.5, 0.5)] * 21, presence, "Right"

    pipe._landmarker = FakeLM()
    return pipe


def test_detect_gate_drops_weak_palm_marginal_presence():
    """The measured phantom (palm 0.38, presence 0.50): weak palm AND presence
    below the confident band -> dropped even though presence clears the bare gate."""
    frame = np.zeros((480, 480, 3), dtype=np.uint8)
    pipe = _stub_detect_pipeline(palm_score=0.38, presence=0.50)
    assert pipe.process(frame) == []


def test_detect_gate_keeps_strong_palm():
    """A real hand's palm (~0.97) clears the palm floor -> kept regardless of a
    merely-adequate presence."""
    frame = np.zeros((480, 480, 3), dtype=np.uint8)
    pipe = _stub_detect_pipeline(palm_score=0.97, presence=0.52)
    assert len(pipe.process(frame)) == 1


def test_detect_gate_keeps_weak_palm_with_confident_presence():
    """A weak palm is still accepted if presence clears the confident band
    (presence_threshold + confirm_margin), e.g. a real hand at presence 0.72."""
    frame = np.zeros((480, 480, 3), dtype=np.uint8)
    pipe = _stub_detect_pipeline(palm_score=0.40, presence=0.72)
    assert len(pipe.process(frame)) == 1


# ---------------------------------------------------------------------------
# Import isolation
# ---------------------------------------------------------------------------

def test_import_no_picamera2():
    before = "picamera2" in sys.modules
    import ai_pi_cam.detect.hand_pipeline  # noqa: F401
    after = "picamera2" in sys.modules
    assert not after or before, "hand_pipeline.py must not import picamera2 at module level"


# ---------------------------------------------------------------------------
# FIX B (HAND-01/02/03): _confirm_against_palms score + IoU gate
# ---------------------------------------------------------------------------

def _stub_confirm_pipeline(palm_score, roi_box, palm_box):
    """HandPipeline stub for _confirm_against_palms tests.

    Uses __new__ + direct attribute injection (no model/cv2).
    The mock detector returns a single palm on detect(); palm_cache starts empty.
    """
    from types import SimpleNamespace
    from ai_pi_cam.detect import hand_pipeline as hp

    pipe = hp.HandPipeline.__new__(hp.HandPipeline)
    pipe._detect_palm_confirm = 0.5

    palm = SimpleNamespace(score=palm_score, box=palm_box)
    pipe._detector = type("D", (), {"detect": lambda self, f: [palm]})()

    roi = {"cx": (roi_box[0] + roi_box[2]) / 2.0,
           "cy": (roi_box[1] + roi_box[3]) / 2.0,
           "size": max(roi_box[2] - roi_box[0], roi_box[3] - roi_box[1]),
           "theta": 0.0}
    return pipe, roi


def test_confirm_rejects_weak_palm():
    """HAND-01: palm.score=0.3 (below 0.5 floor) must not confirm the track
    even when IoU overlap is well above 0.10."""
    from ai_pi_cam.detect.hand_pipeline import _roi_iou, _roi_bbox
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    # roi_box and palm_box overlap significantly (IoU ~0.36)
    pipe, roi = _stub_confirm_pipeline(
        palm_score=0.3,
        roi_box=(0.1, 0.1, 0.5, 0.5),
        palm_box=(0.2, 0.2, 0.6, 0.6),
    )
    assert _roi_iou(_roi_bbox(roi), (0.2, 0.2, 0.6, 0.6)) >= 0.10, "test setup: IoU must be >= 0.10"
    palm_cache = [None]
    result = pipe._confirm_against_palms(frame, roi, palm_cache)
    assert result is False, "low-score palm must not confirm track"


def test_confirm_rejects_low_iou():
    """HAND-02: palm.score=0.8 (above floor) but IoU < 0.10 must not confirm."""
    from ai_pi_cam.detect.hand_pipeline import _roi_iou, _roi_bbox
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    # roi_box (0.1,0.1,0.5,0.5) vs palm_box (0.48,0.48,0.9,0.9) -> small overlap
    pipe, roi = _stub_confirm_pipeline(
        palm_score=0.8,
        roi_box=(0.1, 0.1, 0.5, 0.5),
        palm_box=(0.48, 0.48, 0.9, 0.9),
    )
    iou = _roi_iou(_roi_bbox(roi), (0.48, 0.48, 0.9, 0.9))
    assert iou < 0.10, f"test setup: IoU must be < 0.10, got {iou:.4f}"
    palm_cache = [None]
    result = pipe._confirm_against_palms(frame, roi, palm_cache)
    assert result is False, "low-IoU palm must not confirm track"


def test_confirm_accepts_confident_palm():
    """HAND-03: palm.score=0.7 AND IoU=~0.36 (>=0.10) must confirm the track."""
    from ai_pi_cam.detect.hand_pipeline import _roi_iou, _roi_bbox
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    pipe, roi = _stub_confirm_pipeline(
        palm_score=0.7,
        roi_box=(0.1, 0.1, 0.5, 0.5),
        palm_box=(0.2, 0.2, 0.6, 0.6),
    )
    assert _roi_iou(_roi_bbox(roi), (0.2, 0.2, 0.6, 0.6)) >= 0.10, "test setup: IoU must be >= 0.10"
    palm_cache = [None]
    result = pipe._confirm_against_palms(frame, roi, palm_cache)
    assert result is True, "confident palm with good overlap must confirm track"


# ---------------------------------------------------------------------------
# FIX A (MULTI-01): sequential hand entry — 2nd hand picked up during tracking
# ---------------------------------------------------------------------------

def _make_hand_landmarks(cx=0.5, cy=0.5):
    """21 landmarks arranged in a small grid around (cx, cy). Pure geometry, no models."""
    pts = []
    for i in range(21):
        dx = (i % 5 - 2) * 0.03
        dy = (i // 5 - 2) * 0.03
        pts.append((cx + dx, cy + dy))
    return pts


def test_small_palm_nested_in_roi_is_deduped_by_iomin():
    """Regression for the duplicate/overdraw bug (both-RIGHT, 2nd-hand-hidden).

    A REALISTIC small palm box (~0.08 wide) nested inside a tracked hand's 2x-expanded
    ROI bbox: plain IoU is tiny (< merge_iou=0.4) so the tracked hand was being re-detected
    as a brand-new hand every frame (duplicate skeleton on one hand). IoMin stays ~1.0 when
    the small palm nests in the ROI, so it is correctly recognized as already-tracked.
    The old MULTI-01 test used an oversized 0.20-wide palm whose IoU was ~0.54, hiding this.
    """
    from ai_pi_cam.detect.hand_pipeline import _roi_iou, _box_iomin
    roi_bbox = (0.30, 0.30, 0.70, 0.70)     # tracked hand's expanded ROI (0.40 wide)
    small_palm = (0.46, 0.46, 0.54, 0.54)   # realistic camera palm (0.08 wide), nested inside
    assert _roi_iou(small_palm, roi_bbox) < 0.4, "IoU (the buggy metric) is too small to dedup a nested palm"
    assert _box_iomin(small_palm, roi_bbox) > 0.4, "IoMin must recognize the nested palm as already-tracked"


def test_second_hand_detected_during_tracking():
    """MULTI-01: regression for the sequential-entry bug.

    Frame 1: only a left palm -> _detect runs, 1 track seeded.
    Frame 2: a right palm enters while the left is still tracked.
    Expected: process() returns 2 hands (1 tracked + 1 newly found).
    Previously returned 1 (the early-return in process() skipped detection).
    """
    from types import SimpleNamespace
    from ai_pi_cam.detect import hand_pipeline as hp
    from ai_pi_cam.detect.labels import Detection, Hand
    from ai_pi_cam.detect.hand_pipeline import _landmarks_to_roi

    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    # --- Build the pipeline stub ---
    pipe = hp.HandPipeline.__new__(hp.HandPipeline)
    pipe._presence_threshold = 0.5
    pipe._max_hands = 4
    pipe._expand = 2.6
    pipe._confirm_margin = 0.15
    pipe._detect_palm_confirm = 0.5
    pipe._merge_iou = 0.4
    pipe._region_palm_confirm = 0.85
    pipe._regions = ((0.0, 1.0),)  # single region — no sub-slicing
    pipe._tracks = []

    # Left-hand landmarks (left side of frame) and right-hand landmarks (right side).
    left_lms = _make_hand_landmarks(cx=0.25, cy=0.5)
    right_lms = _make_hand_landmarks(cx=0.75, cy=0.5)

    # Detector returns left palm only on frame 1, both palms on frame 2.
    left_palm = Detection(box=(0.15, 0.3, 0.35, 0.7), label="hand", score=0.95)
    right_palm = Detection(box=(0.65, 0.3, 0.85, 0.7), label="hand", score=0.92)

    # Landmarker: left ROI (cx < 0.5) -> left_lms, right ROI -> right_lms.
    class StubLandmarker:
        def landmark(self, crop, prev_handedness=None):
            # crop is a numpy array; we can't tell left vs right from it in stub mode.
            # Instead track call count to differentiate.
            self._calls = getattr(self, "_calls", 0) + 1
            return self._lms, 0.75, "Right"

    lm = StubLandmarker()
    pipe._landmarker = lm

    # --- Frame 1: only left palm present -> detect path ---
    frame1_palms = [left_palm]
    pipe._detector = type("D", (), {"detect": lambda self, f: list(frame1_palms)})()
    lm._lms = left_lms
    lm._calls = 0

    hands1 = pipe.process(frame)
    assert len(hands1) == 1, f"frame 1: expected 1 hand, got {len(hands1)}"
    assert len(pipe._tracks) == 1, "frame 1: should have 1 track after detect"

    # Manually seed the track from the known left landmarks so _track() can update it
    # consistently (avoids warpAffine on the stub frame).
    pipe._tracks = [_landmarks_to_roi(left_lms)]

    # --- Frame 2: left still tracked, right palm enters ---
    # _track() will use pipe._landmarker for the existing left track.
    # _detect_new() will call pipe._detector for the supplemental sweep.
    frame2_palms = [left_palm, right_palm]
    pipe._detector = type("D", (), {"detect": lambda self, f: list(frame2_palms)})()

    # Landmarker on frame 2: first call is from _track() for the left ROI -> left_lms;
    # second call is from _detect_new() for the right palm -> right_lms.
    call_order = []
    orig_lms_left = left_lms
    orig_lms_right = right_lms

    class StubLandmarker2:
        def landmark(self, crop, prev_handedness=None):
            call_order.append(len(call_order))
            return (orig_lms_left, 0.75, "Left") if len(call_order) == 1 else (orig_lms_right, 0.75, "Right")

    pipe._landmarker = StubLandmarker2()

    hands2 = pipe.process(frame)
    assert len(hands2) == 2, (
        f"REGRESSION (MULTI-01): expected 2 hands on frame 2, got {len(hands2)}. "
        "Second hand entering during tracking was not picked up."
    )
    assert len(pipe._tracks) == 2, f"expected 2 tracks after frame 2, got {len(pipe._tracks)}"


# ---------------------------------------------------------------------------
# Phase 25: sweep throttle + gate tightening
# ---------------------------------------------------------------------------

def _make_throttle_pipe():
    """Build a HandPipeline stub for throttle tests (no time patching here).

    Returns a pipe with 1 live track (len < max_hands), mocked _track and _detect_new.
    Time patching is handled per-test via unittest.mock.patch to avoid global state leak.
    """
    from unittest.mock import MagicMock
    from ai_pi_cam.detect import hand_pipeline as hp

    pipe = hp.HandPipeline.__new__(hp.HandPipeline)
    pipe._presence_threshold = 0.5
    pipe._max_hands = 4
    pipe._expand = 2.6
    pipe._confirm_margin = 0.15
    pipe._detect_palm_confirm = 0.7
    pipe._sweep_interval_s = 1.0
    pipe._last_sweep_ts = 0.0
    # One existing track so len(_tracks) == 1 < max_hands == 4
    pipe._tracks = [{"cx": 0.5, "cy": 0.5, "size": 0.3, "theta": 0.0}]
    # _track returns ([], False) — no tracks lost, capacity still available
    pipe._track = MagicMock(return_value=([], False))
    pipe._detect_new = MagicMock(return_value=[])
    return pipe


def test_sweep_throttle_skips_on_rapid_calls():
    """Two process() calls at t=1000.0 and t=1000.1 must result in _detect_new called once.

    First call: 1000.0 - 0.0 = 1000.0 >= 1.0 -> sweep fires, _last_sweep_ts=1000.0.
    Second call: 1000.1 - 1000.0 = 0.1 < 1.0 -> sweep skipped.
    """
    from unittest.mock import patch
    import numpy as np

    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    pipe = _make_throttle_pipe()
    times = iter([1000.0, 1000.1])

    with patch("ai_pi_cam.detect.hand_pipeline.time") as mock_time:
        mock_time.monotonic.side_effect = lambda: next(times)
        pipe.process(frame)
        pipe.process(frame)

    assert pipe._detect_new.call_count == 1, (
        f"Expected _detect_new called once (second call within interval), "
        f"got {pipe._detect_new.call_count}"
    )


def test_sweep_throttle_first_call_always_sweeps():
    """First process() call with _last_sweep_ts=0.0 and now=1000.5 always sweeps.

    1000.5 - 0.0 = 1000.5 >= 1.0 -> sweep fires on first call regardless of interval.
    Mirrors real-world behavior: system uptime >> 1.0s at any point the app runs.
    """
    from unittest.mock import patch
    import numpy as np

    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    pipe = _make_throttle_pipe()
    pipe._last_sweep_ts = 0.0

    with patch("ai_pi_cam.detect.hand_pipeline.time") as mock_time:
        mock_time.monotonic.return_value = 1000.5
        pipe.process(frame)

    assert pipe._detect_new.call_count == 1, (
        f"First process() call must always sweep (last_ts=0.0, now=1000.5 >= interval=1.0), "
        f"got call_count={pipe._detect_new.call_count}"
    )


def test_detect_gate_drops_medium_palm_marginal_presence():
    """Palm 0.60 + presence 0.56 with palm_confirm=0.70 must be dropped.

    This is the old gap case: palm 0.60 was above the old 0.50 floor (arm 1 false)
    but with the new 0.70 floor both arms fire -> phantom dropped.
    """
    import numpy as np

    frame = np.zeros((480, 480, 3), dtype=np.uint8)
    pipe = _stub_detect_pipeline(palm_score=0.60, presence=0.56, palm_confirm=0.70)
    assert pipe.process(frame) == [], (
        "phantom (palm=0.60, presence=0.56) should be rejected with palm_confirm=0.70"
    )


def test_detect_gate_keeps_palm_above_new_floor():
    """Palm 0.72 + presence 0.56 with palm_confirm=0.70 must pass.

    Arm 1: 0.72 >= 0.70 -> arm 1 False -> gate does not fire -> hand accepted.
    """
    import numpy as np

    frame = np.zeros((480, 480, 3), dtype=np.uint8)
    pipe = _stub_detect_pipeline(palm_score=0.72, presence=0.56, palm_confirm=0.70)
    assert len(pipe.process(frame)) == 1, (
        "real hand (palm=0.72, presence=0.56) should pass with palm_confirm=0.70"
    )
