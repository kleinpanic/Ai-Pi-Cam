"""
Hand-tracking host tests — pure-numpy ROI/IoU/affine geometry and the
detect-vs-track state machine. Deterministic, OFFLINE-safe: no camera, no model,
no network. cv2 is only exercised through the real (installed) warpAffine in the
state-machine tests; the geometry tests are pure-numpy.
"""
import math
import sys

import numpy as np
import pytest


# ---------------------------------------------------------------------------
# _landmarks_to_roi: rotated-rect from 21 landmarks (pure numpy)
# ---------------------------------------------------------------------------

def _flat_hand(cx, cy, span=0.1):
    """21 landmarks: wrist at bottom, fingers straight up (vertical hand).
    Returns normalized [0,1] points. Index 0 = wrist; 4,6,8 = PIP joints used
    for the rotation reference (placed above the wrist)."""
    pts = [(cx, cy)] * 21  # default everything at center-ish
    pts[0] = (cx, cy + span)          # wrist (lower in image)
    for i in (4, 6, 8):
        pts[i] = (cx, cy - span)      # PIP joints above wrist -> +up
    # spread a couple points to give the bbox real width/height
    pts[12] = (cx, cy - 2 * span)     # middle fingertip (top)
    pts[20] = (cx + span, cy)         # pinky tip (right)
    return pts


def test_landmarks_to_roi_centered_and_squared():
    from ai_pi_cam.detect.hand_pipeline import _landmarks_to_roi

    pts = _flat_hand(0.5, 0.5, span=0.1)
    roi = _landmarks_to_roi(pts)
    # bbox x: {0.5, pinky 0.6} -> [0.5,0.6] (w=0.1); y: wrist 0.6, tip 0.3 -> [0.3,0.6]
    # (h=0.3). Long side 0.3, scale 2.0 -> size 0.6. bbox center (0.55, 0.45).
    assert roi["size"] == pytest.approx(0.3 * 2.0, abs=1e-9)
    # Vertical hand -> wrist->PIP points straight up -> theta ~ 0 (already vertical).
    assert abs(roi["theta"]) < 1e-6
    # shift_y -0.1 along +up (image -y) moves center UP (cy decreases below 0.45).
    assert roi["cy"] < 0.45
    assert roi["cx"] == pytest.approx(0.55, abs=1e-9)


def test_landmarks_to_roi_follows_translation():
    from ai_pi_cam.detect.hand_pipeline import _landmarks_to_roi

    base = _flat_hand(0.4, 0.4)
    moved = [(x + 0.2, y + 0.1) for (x, y) in base]
    r0 = _landmarks_to_roi(base)
    r1 = _landmarks_to_roi(moved)
    assert r1["cx"] - r0["cx"] == pytest.approx(0.2, abs=1e-9)
    assert r1["cy"] - r0["cy"] == pytest.approx(0.1, abs=1e-9)
    assert r1["size"] == pytest.approx(r0["size"], abs=1e-9)


def test_landmarks_to_roi_rotation_angle():
    from ai_pi_cam.detect.hand_pipeline import _landmarks_to_roi

    # Hand pointing RIGHT: wrist left of PIP mean, same row -> vector +x.
    # theta = pi/2 - atan2(-0, +dx>0) = pi/2 - 0 = pi/2.
    pts = [(0.5, 0.5)] * 21
    pts[0] = (0.4, 0.5)
    for i in (4, 6, 8):
        pts[i] = (0.6, 0.5)
    pts[12] = (0.7, 0.5)
    roi = _landmarks_to_roi(pts)
    assert roi["theta"] == pytest.approx(math.pi / 2.0, abs=1e-9)


# ---------------------------------------------------------------------------
# _roi_iou: axis-aligned IoU
# ---------------------------------------------------------------------------

def test_roi_iou_identical_and_disjoint():
    from ai_pi_cam.detect.hand_pipeline import _roi_iou

    a = (0.0, 0.0, 0.5, 0.5)
    assert _roi_iou(a, a) == pytest.approx(1.0)
    assert _roi_iou(a, (0.6, 0.6, 1.0, 1.0)) == 0.0


def test_roi_iou_half_overlap():
    from ai_pi_cam.detect.hand_pipeline import _roi_iou

    a = (0.0, 0.0, 0.4, 0.4)            # area 0.16
    b = (0.2, 0.0, 0.6, 0.4)            # area 0.16, overlap x[0.2,0.4] y[0,0.4]=0.08
    # IoU = 0.08 / (0.16+0.16-0.08) = 0.08/0.24 = 1/3
    assert _roi_iou(a, b) == pytest.approx(1.0 / 3.0)


# ---------------------------------------------------------------------------
# Inverse-affine back-transform (pure numpy, matches the cv2 path numerically)
# ---------------------------------------------------------------------------

def test_inverse_affine_round_trips_identity_roi():
    from ai_pi_cam.detect.hand_pipeline import (
        _affine_from_triangles,
        _crop_points_through_inverse,
        _invert_affine,
        _roi_src_triangle,
    )

    frame_w, frame_h = 640, 480
    # Axis-aligned ROI covering the central square, no rotation.
    roi = {"cx": 0.5, "cy": 0.5, "size": 0.5, "theta": 0.0}
    out = 224
    src = _roi_src_triangle(roi, frame_w, frame_h)
    dst = np.array([[0, 0], [out, 0], [0, out]], dtype=np.float64)
    affine = _affine_from_triangles(src, dst)
    inv = _invert_affine(affine)

    # Landmark at the crop center (0.5,0.5) must map to ROI center in frame-norm.
    pts = [(0.5, 0.5), (0.0, 0.0), (1.0, 1.0)]
    frame_pts = _crop_points_through_inverse(pts, inv, out, frame_w, frame_h)
    assert frame_pts[0] == pytest.approx((0.5, 0.5), abs=1e-6)
    # Pixel-square fix: half_px = 0.25 * min(640,480) = 120px
    # Top-left = (cx - half_px/fw, cy - half_px/fh) = (200/640, 120/480)
    #           = (0.3125, 0.25)
    # Bottom-right = (cx + half_px/fw, cy + half_px/fh) = (440/640, 360/480)
    #              = (0.6875, 0.75)
    half_px = 0.25 * min(frame_w, frame_h)
    tl_x = (0.5 * frame_w - half_px) / frame_w
    tl_y = (0.5 * frame_h - half_px) / frame_h
    br_x = (0.5 * frame_w + half_px) / frame_w
    br_y = (0.5 * frame_h + half_px) / frame_h
    assert frame_pts[1] == pytest.approx((tl_x, tl_y), abs=1e-6)
    assert frame_pts[2] == pytest.approx((br_x, br_y), abs=1e-6)


def test_inverse_affine_recovers_rotation():
    from ai_pi_cam.detect.hand_pipeline import (
        _affine_from_triangles,
        _crop_points_through_inverse,
        _invert_affine,
        _roi_src_triangle,
    )

    frame_w = frame_h = 480
    roi = {"cx": 0.5, "cy": 0.5, "size": 0.4, "theta": math.pi / 2.0}
    out = 224
    src = _roi_src_triangle(roi, frame_w, frame_h)
    dst = np.array([[0, 0], [out, 0], [0, out]], dtype=np.float64)
    inv = _invert_affine(_affine_from_triangles(src, dst))
    # Crop center still maps to ROI center under any rotation.
    fp = _crop_points_through_inverse([(0.5, 0.5)], inv, out, frame_w, frame_h)
    assert fp[0] == pytest.approx((0.5, 0.5), abs=1e-6)


# ---------------------------------------------------------------------------
# State machine: detect -> track -> re-detect (stub detector + landmarker)
# ---------------------------------------------------------------------------

class _StubDetector:
    """Returns a fixed palm box; counts how many times detect() is called."""

    def __init__(self, box=(0.3, 0.3, 0.7, 0.7)):
        from ai_pi_cam.detect.labels import Detection
        self.calls = 0
        self._dets = [Detection(box=box, label="hand", score=0.9)]

    def detect(self, frame):
        self.calls += 1
        return list(self._dets)


class _StubLandmarker:
    """Programmable per-call landmark output. `script` is a list of
    (points_norm, presence, handedness); the last entry repeats."""

    def __init__(self, script):
        self.script = list(script)
        self.calls = 0

    def landmark(self, crop, prev_handedness=None):
        i = min(self.calls, len(self.script) - 1)
        self.calls += 1
        return self.script[i]


def _vertical_points(cx=0.5, cy=0.5, span=0.15):
    """Crop-normalized 21 points forming a vertical hand (good rotation ref)."""
    pts = [(cx, cy)] * 21
    pts[0] = (cx, cy + span)
    for i in (4, 6, 8):
        pts[i] = (cx, cy - span)
    pts[12] = (cx, cy - 2 * span)
    pts[20] = (cx + span, cy)
    return pts


def _make_pipeline(detector, landmarker, max_hands=2, presence_threshold=0.5, expand=2.6):
    from ai_pi_cam.detect import hand_pipeline as hp
    pipe = hp.HandPipeline.__new__(hp.HandPipeline)
    pipe._detector = detector
    pipe._landmarker = landmarker
    pipe._presence_threshold = presence_threshold
    pipe._max_hands = max_hands
    pipe._expand = expand
    pipe._confirm_margin = 0.15
    pipe._tracks = []
    return pipe


def test_frame1_detects_then_frame2_tracks():
    det = _StubDetector()
    lm = _StubLandmarker([(_vertical_points(), 0.9, "Right")])
    # max_hands=1 so capacity is full after frame 1; _detect_new() is skipped.
    # This verifies the at-capacity TRACK path uses landmark-only (no palm detector).
    pipe = _make_pipeline(det, lm, max_hands=1)
    frame = np.zeros((240, 320, 3), dtype=np.uint8)

    h1 = pipe.process(frame)
    assert len(h1) == 1
    assert det.calls == 1          # DETECT path on frame 1
    assert len(pipe._tracks) == 1  # seeded a track

    h2 = pipe.process(frame)
    assert len(h2) == 1
    assert det.calls == 1          # at capacity -> no supplemental sweep -> palm detector not called
    assert len(pipe._tracks) == 1


def test_track_roi_follows_moving_hand():
    det = _StubDetector()
    lm = _StubLandmarker([
        (_vertical_points(0.5, 0.5), 0.9, "Right"),   # frame 1 detect
        (_vertical_points(0.7, 0.5), 0.9, "Right"),   # frame 2 track: shifted right
    ])
    pipe = _make_pipeline(det, lm)
    frame = np.zeros((480, 480, 3), dtype=np.uint8)

    pipe.process(frame)
    cx_before = pipe._tracks[0]["cx"]
    pipe.process(frame)
    cx_after = pipe._tracks[0]["cx"]
    # Hand moved right in crop space -> frame-space ROI center moves right too.
    assert cx_after > cx_before


def test_presence_drop_triggers_redetect_same_frame():
    det = _StubDetector()
    # frame1 detect: good. frame2 track: presence below gate -> drop track ->
    # re-detect on same frame, which (detect call) lands the good frame-1 script
    # entry again because script repeats its last good... so use explicit script:
    lm = _StubLandmarker([
        (_vertical_points(), 0.9, "Right"),   # call 1: detect frame1 -> ok
        (_vertical_points(), 0.2, "Right"),   # call 2: track frame2 -> presence fail
        (_vertical_points(), 0.9, "Right"),   # call 3: re-detect frame2 -> ok
    ])
    pipe = _make_pipeline(det, lm)
    frame = np.zeros((240, 320, 3), dtype=np.uint8)

    pipe.process(frame)
    assert det.calls == 1
    h2 = pipe.process(frame)
    # Track dropped on presence fail, DETECT ran again on the same frame.
    assert det.calls == 2
    assert len(h2) == 1            # re-acquired, no dead frame
    assert len(pipe._tracks) == 1


def test_tracking_iou_gate_drops_jumped_hand():
    det = _StubDetector()
    lm = _StubLandmarker([
        (_vertical_points(0.3, 0.3, span=0.05), 0.9, "Right"),  # detect: small ROI top-left
        (_vertical_points(0.9, 0.9, span=0.05), 0.9, "Right"),  # track: jumped far -> IoU~0
        (_vertical_points(0.9, 0.9, span=0.05), 0.9, "Right"),  # re-detect same frame
    ])
    pipe = _make_pipeline(det, lm)
    frame = np.zeros((480, 480, 3), dtype=np.uint8)

    pipe.process(frame)
    assert det.calls == 1
    pipe.process(frame)
    # Big jump -> IoU below gate -> track dropped -> re-detect.
    assert det.calls == 2


def test_marginal_track_confirmed_by_palm_else_dropped():
    """A tracked hand with MARGINAL presence (just above the gate) is re-validated
    against the palm detector. No overlapping palm -> phantom -> dropped."""
    from ai_pi_cam.detect.labels import Detection

    class NoPalmAfterFirst:
        """Detect returns a palm on the FIRST call (frame-1 acquire), then nothing
        (simulating the hand being gone on the noise frame)."""
        def __init__(self):
            self.calls = 0

        def detect(self, frame):
            self.calls += 1
            if self.calls == 1:
                return [Detection(box=(0.3, 0.3, 0.7, 0.7), label="hand", score=0.9)]
            return []

    det = NoPalmAfterFirst()
    lm = _StubLandmarker([
        (_vertical_points(), 0.9, "Right"),    # frame1 detect: confident -> track seeded
        (_vertical_points(), 0.52, "Right"),   # frame2 track: marginal (>0.5, <0.65)
        # after track drop -> re-detect frame2 returns [] -> 0 hands
    ])
    pipe = _make_pipeline(det, lm)
    frame = np.zeros((480, 480, 3), dtype=np.uint8)

    pipe.process(frame)
    assert det.calls == 1
    h2 = pipe.process(frame)
    # Marginal track triggered palm confirmation (call 2 = confirm) which found no
    # palm -> track dropped -> re-detect (call 3) also empty -> 0 hands.
    assert len(h2) == 0
    assert det.calls >= 2
    assert len(pipe._tracks) == 0


def test_confident_track_skips_palm_confirmation():
    """A confident track (presence well above gate+margin) must NOT trigger the
    phantom-guard palm confirmation path. max_hands=1 keeps capacity full so
    _detect_new() is also skipped — isolating the phantom-guard invariant."""
    det = _StubDetector()
    lm = _StubLandmarker([(_vertical_points(), 0.9, "Right")])
    pipe = _make_pipeline(det, lm, max_hands=1)
    frame = np.zeros((480, 480, 3), dtype=np.uint8)
    pipe.process(frame)
    assert det.calls == 1
    pipe.process(frame)   # confident track + at capacity -> no detector call
    assert det.calls == 1


def test_max_hands_caps_tracks():
    from ai_pi_cam.detect.labels import Detection

    class MultiDetector:
        def __init__(self):
            self.calls = 0
            self._dets = [Detection(box=(0.1, 0.1, 0.3, 0.3), label="hand", score=0.9),
                          Detection(box=(0.5, 0.5, 0.7, 0.7), label="hand", score=0.8),
                          Detection(box=(0.7, 0.1, 0.9, 0.3), label="hand", score=0.7)]

        def detect(self, frame):
            self.calls += 1
            return list(self._dets)

    lm = _StubLandmarker([(_vertical_points(), 0.9, "Right")])
    pipe = _make_pipeline(MultiDetector(), lm, max_hands=2)
    frame = np.zeros((480, 480, 3), dtype=np.uint8)
    hands = pipe.process(frame)
    assert len(hands) == 2          # capped at max_hands
    assert len(pipe._tracks) == 2


# ---------------------------------------------------------------------------
# Multi-region re-acquire sweep: merge + dedup (pure-numpy helpers)
# ---------------------------------------------------------------------------

def test_region_box_to_frame_maps_into_strip():
    from ai_pi_cam.detect.hand_pipeline import _region_box_to_frame

    # A box at the right edge of the LEFT 55% region (region x in [0,0.55]).
    # In-region (1.0) -> frame 0.55; in-region 0.0 -> frame 0.0.
    fb = _region_box_to_frame((0.0, 0.2, 1.0, 0.8), (0.0, 0.55))
    assert fb == pytest.approx((0.0, 0.2, 0.55, 0.8))
    # Right region [0.45,1.0]: in-region 0.0 -> 0.45, 1.0 -> 1.0; y untouched.
    fb2 = _region_box_to_frame((0.0, 0.1, 1.0, 0.9), (0.45, 1.0))
    assert fb2 == pytest.approx((0.45, 0.1, 1.0, 0.9))


def test_nms_merge_dedups_overlapping_keeps_distinct():
    from ai_pi_cam.detect.hand_pipeline import _nms_merge
    from ai_pi_cam.detect.labels import Detection

    a = Detection(box=(0.0, 0.0, 0.4, 0.4), label="hand", score=0.9)
    a_dup = Detection(box=(0.02, 0.02, 0.42, 0.42), label="hand", score=0.7)  # ~same
    b = Detection(box=(0.6, 0.6, 1.0, 1.0), label="hand", score=0.8)         # distinct
    kept = _nms_merge([a_dup, a, b], iou_thresh=0.4)
    assert len(kept) == 2                       # dup collapsed, distinct survives
    assert kept[0].score == pytest.approx(0.9)  # highest-score winner kept


def test_nms_merge_keeps_small_hand_nested_in_big_hand():
    """CR-02 regression: a real far/small hand nested inside a near/big hand's box
    has IoMin ≈ 1.0 (it sits fully inside) but a SMALL size ratio. IoMin-only merge
    dropped it as a duplicate; the size-ratio guard keeps BOTH hands.

    big:   (0.10,0.10,0.90,0.90) area 0.64  (near hand)
    small: (0.40,0.40,0.55,0.55) area 0.0225 (far hand, fully inside big)
      IoMin = 1.0 (small fully nested) -> old code collapsed -> 1 hand (BUG)
      size ratio = 0.0225/0.64 ≈ 0.035 < 0.45 -> NOT same hand -> both kept
    """
    from ai_pi_cam.detect.hand_pipeline import _nms_merge, _box_iomin, _box_area_ratio
    from ai_pi_cam.detect.labels import Detection

    big = (0.10, 0.10, 0.90, 0.90)
    small = (0.40, 0.40, 0.55, 0.55)
    # Confirm the trap: IoMin alone would collapse these.
    assert _box_iomin(small, big) > 0.4, "fixture: nested box must have high IoMin"
    assert _box_area_ratio(small, big) < 0.45, "fixture: sizes must be dissimilar"

    near = Detection(box=big, label="hand", score=0.95)
    far = Detection(box=small, label="hand", score=0.90)
    kept = _nms_merge([near, far], iou_thresh=0.4)
    assert len(kept) == 2, (
        f"CR-02 REGRESSION: small hand nested in big hand was merged away, got {len(kept)}"
    )


def test_nms_merge_still_collapses_similar_size_duplicate():
    """CR-02 must NOT regress the genuine-duplicate case: a hand seen full-frame AND
    in a sub-region produces two SIMILAR-size, heavily-overlapping boxes -> still 1."""
    from ai_pi_cam.detect.hand_pipeline import _nms_merge
    from ai_pi_cam.detect.labels import Detection

    full = Detection(box=(0.30, 0.30, 0.55, 0.70), label="hand", score=0.95)
    region = Detection(box=(0.31, 0.29, 0.56, 0.71), label="hand", score=0.90)  # ~same
    kept = _nms_merge([full, region], iou_thresh=0.4)
    assert len(kept) == 1, f"genuine duplicate must still collapse, got {len(kept)}"


# ---------------------------------------------------------------------------
# HI-01: letterbox sub-region strips so the palm detector sees an undistorted square
# ---------------------------------------------------------------------------

def test_letterbox_square_pads_narrow_strip_without_distortion():
    """A full-height narrow strip is padded symmetrically in width to a square; the
    original pixels are centered and unscaled (no distortion)."""
    from ai_pi_cam.detect.hand_pipeline import _letterbox_square

    strip = np.ones((382, 200, 3), dtype=np.uint8) * 7   # h=382 > w=200
    square, (pad_left, pad_top, side) = _letterbox_square(strip)
    assert square.shape == (382, 382, 3)
    assert side == 382 and pad_top == 0
    assert pad_left == (382 - 200) // 2
    # Original strip preserved verbatim (no resize) inside the square.
    assert np.array_equal(square[:, pad_left:pad_left + 200], strip)
    # Padding is zero.
    assert square[:, :pad_left].sum() == 0


def test_unletterbox_box_inverts_letterbox_geometry():
    """A box covering the strip's true extent in SQUARE-normalized coords maps back to
    ~(0,0,1,1) of the strip — the padding is removed exactly."""
    from ai_pi_cam.detect.hand_pipeline import _letterbox_square, _unletterbox_box

    strip_w, strip_h = 200, 382
    strip = np.zeros((strip_h, strip_w, 3), dtype=np.uint8)
    _square, pad = _letterbox_square(strip)
    pad_left, pad_top, side = pad
    # The strip occupies square-pixels x in [pad_left, pad_left+strip_w], full height.
    sq_box = (pad_left / side, pad_top / side,
              (pad_left + strip_w) / side, (pad_top + strip_h) / side)
    ub = _unletterbox_box(sq_box, pad, strip_w, strip_h)
    assert ub == pytest.approx((0.0, 0.0, 1.0, 1.0), abs=1e-9)


def test_palm_sweep_undistorts_region_box_end_to_end():
    """HI-01 end-to-end: a stub detector returns a box in the CENTER of whatever
    square it is fed. Because the strip is letterboxed (not stretched), that center
    box maps back to the strip center, which maps to the region center in the frame —
    NOT a horizontally-squashed box. We assert the recovered box is ~square in aspect.

    Pre-fix (_detector.detect fed the raw non-square strip) the detector's square
    output box, mapped straight back through the stretched strip, came out
    horizontally compressed in frame coords. Post-fix the aspect is preserved.
    """
    from ai_pi_cam.detect import hand_pipeline as hp
    from ai_pi_cam.detect.labels import Detection

    class CenterSquareDetector:
        """Returns one centered square box in the [0,1] coords of the array it sees."""
        def detect(self, frame):
            return [Detection(box=(0.4, 0.4, 0.6, 0.6), label="hand", score=0.95)]

    pipe = hp.HandPipeline.__new__(hp.HandPipeline)
    pipe._detector = CenterSquareDetector()
    pipe._merge_iou = 0.4
    # Only the left narrow region (full-frame would also fire; isolate the strip math).
    pipe._regions = ((0.0, 0.5),)

    # Wide, short frame so the half-width strip is markedly non-square (strip
    # 480x240): a stretched-strip detection comes back badly squashed (aspect ~0.5),
    # a letterbox-corrected detection stays ~square (aspect ~1).
    frame_w, frame_h = 960, 240
    frame = np.zeros((frame_h, frame_w, 3), dtype=np.uint8)
    dets = pipe._palm_sweep(frame, frame_w)
    assert len(dets) == 1
    x1, y1, x2, y2 = dets[0].box
    box_w_px = (x2 - x1) * frame_w
    box_h_px = (y2 - y1) * frame_h
    # The detector emitted a square (0.2 of a square side). After letterbox-correct
    # unmapping the recovered box must be ~square in PIXELS (aspect ~1), not squashed.
    aspect = box_w_px / box_h_px
    assert aspect == pytest.approx(1.0, abs=0.05), (
        f"region box aspect {aspect:.3f} not ~1.0 — strip was distorted (HI-01)"
    )


class _RegionOnlyDetector:
    """Returns a palm ONLY when fed a NARROW sub-region (width < full), simulating a
    spread hand the full-frame palm detector misses but a region resolves. Counts
    calls. The returned box is region-LOCAL normalized (the pipeline maps it back)."""

    def __init__(self, full_w):
        from ai_pi_cam.detect.labels import Detection
        self._Detection = Detection
        self._full_w = full_w
        self.calls = 0

    def detect(self, frame):
        self.calls += 1
        w = frame.shape[1]
        if w >= self._full_w:
            return []  # full frame -> hands too small -> nothing (the bug)
        # A centered palm inside this region.
        return [self._Detection(box=(0.3, 0.3, 0.7, 0.7), label="hand", score=0.95)]


def test_multi_region_sweep_resolves_two_spread_hands():
    """End-to-end DETECT path with a stub detector that only fires on sub-regions:
    full frame -> 0, left+right regions -> 1 each, mapped back + NMS-merged ->
    2 distinct hands. No camera/model/network; cv2 warpAffine on a real array."""
    from ai_pi_cam.detect import hand_pipeline as hp

    full_w = 720
    det = _RegionOnlyDetector(full_w)
    lm = _StubLandmarker([(_vertical_points(), 0.9, "Right")])
    pipe = hp.HandPipeline.__new__(hp.HandPipeline)
    pipe._detector = det
    pipe._landmarker = lm
    pipe._presence_threshold = 0.5
    pipe._max_hands = 4
    pipe._expand = 2.6
    pipe._confirm_margin = 0.15
    pipe._detect_palm_confirm = 0.5
    pipe._regions = ((0.0, 1.0), (0.0, 0.55), (0.45, 1.0))
    pipe._merge_iou = 0.4
    pipe._tracks = []

    frame = np.zeros((382, full_w, 3), dtype=np.uint8)
    hands = pipe.process(frame)
    # Full-frame region: 0. Left region palm at local center -> frame x~[0.165,0.385].
    # Right region palm -> frame x~[0.615,0.835]. Distinct boxes survive NMS -> 2.
    assert len(hands) == 2, f"expected 2 spread hands resolved, got {len(hands)}"
    assert det.calls == 3   # full + left + right
    assert len(pipe._tracks) == 2


# ---------------------------------------------------------------------------
# Geometric handedness chirality — sign corrected for mirrored camera
# ---------------------------------------------------------------------------

def test_geometric_handedness_right_hand():
    """Right hand in the mirrored camera feed: index finger is RIGHT of pinky
    (from camera's perspective), giving cross < 0.

    Fixture: wx=0.5,wy=0.7  ix=0.6,iy=0.3  px=0.4,py=0.3
      cross = (ix-wx)*(py-wy) - (iy-wy)*(px-wx)
            = (0.1)*(-0.4) - (-0.4)*(-0.1)
            = -0.04 - 0.04 = -0.08  (< 0)
    After sign-flip fix: cross < 0 → "Right"
    """
    from ai_pi_cam.detect.hand_landmarker import _geometric_handedness
    pts = [(0.0, 0.0)] * 21
    pts[0]  = (0.5, 0.7)   # wrist
    pts[5]  = (0.6, 0.3)   # index-MCP
    pts[17] = (0.4, 0.3)   # pinky-MCP
    cross = (0.6 - 0.5) * (0.3 - 0.7) - (0.3 - 0.7) * (0.4 - 0.5)
    assert cross == pytest.approx(-0.08, abs=1e-9), f"fixture cross={cross} — check fixture"
    result = _geometric_handedness(pts)
    assert result == "Right", f"got {result!r}; expected Right for cross={cross:.3f} < 0"


def test_geometric_handedness_left_hand():
    """Left hand in the mirrored camera feed: index finger is LEFT of pinky
    (from camera's perspective), giving cross > 0.

    Fixture: wx=0.5,wy=0.7  ix=0.4,iy=0.3  px=0.6,py=0.3
      cross = (ix-wx)*(py-wy) - (iy-wy)*(px-wx)
            = (-0.1)*(-0.4) - (-0.4)*(0.1)
            = 0.04 + 0.04 = 0.08  (> 0)
    After sign-flip fix: cross > 0 → "Left"
    """
    from ai_pi_cam.detect.hand_landmarker import _geometric_handedness
    pts = [(0.0, 0.0)] * 21
    pts[0]  = (0.5, 0.7)   # wrist
    pts[5]  = (0.4, 0.3)   # index-MCP
    pts[17] = (0.6, 0.3)   # pinky-MCP
    cross = (0.4 - 0.5) * (0.3 - 0.7) - (0.3 - 0.7) * (0.6 - 0.5)
    assert cross == pytest.approx(0.08, abs=1e-9), f"fixture cross={cross} — check fixture"
    result = _geometric_handedness(pts)
    assert result == "Left", f"got {result!r}; expected Left for cross={cross:.3f} > 0"


# ---------------------------------------------------------------------------
# CR-03: handedness stability on near-symmetric / flat poses
# ---------------------------------------------------------------------------

def _near_symmetric_points(jitter):
    """A near-flat/near-symmetric hand whose wrist->index->pinky cross product sits
    inside the chirality dead-band, plus a small jitter that flips the sign. Returns
    21 points; only 0,5,17 matter for chirality."""
    pts = [(0.5, 0.5)] * 21
    pts[0] = (0.5, 0.55)            # wrist
    # index and pinky almost on top of each other (symmetric) -> |cross| tiny.
    pts[5] = (0.50 + jitter, 0.45)  # index-MCP
    pts[17] = (0.50 - jitter, 0.45) # pinky-MCP
    return pts


def test_geometric_handedness_deadband_keeps_previous_label():
    """CR-03: inside the dead-band a sign flip in the cross product must NOT flip the
    label when a previous label is supplied. Without the dead-band, alternating tiny
    jitter alternates the label frame-to-frame (the wig)."""
    from ai_pi_cam.detect.hand_landmarker import _geometric_handedness, _HANDEDNESS_DEADBAND

    # Two frames with OPPOSITE-sign tiny cross products, both inside the dead-band.
    a = _near_symmetric_points(+0.002)
    b = _near_symmetric_points(-0.002)

    def _cross(p):
        wx, wy = p[0]
        ix, iy = p[5]
        px, py = p[17]
        return (ix - wx) * (py - wy) - (iy - wy) * (px - wx)

    ca, cb = _cross(a), _cross(b)
    assert abs(ca) < _HANDEDNESS_DEADBAND, "fixture a must be inside dead-band"
    assert abs(cb) < _HANDEDNESS_DEADBAND, "fixture b must be inside dead-band"
    assert (ca > 0) != (cb > 0), "fixtures must have opposite-sign cross products"

    # Seed with "Right" then jitter across both frames -> label stays "Right".
    label = "Right"
    for pts in (a, b, a, b):
        label = _geometric_handedness(pts, prev=label)
        assert label == "Right", f"dead-band flip: label churned to {label!r}"

    # Without a prev (first detect), the raw sign is used (no churn protection yet),
    # so the two opposite-sign fixtures produce DIFFERENT labels — the very churn the
    # dead-band suppresses once a previous label exists.
    assert _geometric_handedness(a) != _geometric_handedness(b)


def test_handedness_clear_pose_still_flips_outside_deadband():
    """CR-03 must NOT freeze handedness forever: a CLEARLY opposite pose (cross well
    outside the dead-band) overrides the previous label."""
    from ai_pi_cam.detect.hand_landmarker import _geometric_handedness
    # Unambiguous Left pose (cross = +0.08 from the existing fixtures).
    pts = [(0.0, 0.0)] * 21
    pts[0] = (0.5, 0.7)
    pts[5] = (0.4, 0.3)
    pts[17] = (0.6, 0.3)
    assert _geometric_handedness(pts, prev="Right") == "Left"


def test_tracker_routing_survives_handedness_flip():
    """CR-03 (tracker half): a tracked hand whose handedness momentarily flips for one
    frame must keep its SAME identity, not jump to the other side tracker and mint a
    new id. Routing treats handedness as a smoothed attribute keyed on box overlap.

    Frame 1: Right hand at a box -> RIGHT HAND 1.
    Frame 2: SAME box reported as Left (a chirality flip) -> must stay RIGHT HAND 1.
    Frame 3: same box, Right again -> still RIGHT HAND 1.
    """
    from ai_pi_cam.detect.hand_tracker import HandTracker
    from ai_pi_cam.detect.labels import Hand

    clock = [0.0]
    tracker = HandTracker(ttl_seconds=5.0, id_cap=2, _now=lambda: clock[0])
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    box = (0.30, 0.30, 0.55, 0.60)

    def _h(handedness):
        return Hand(landmarks=[(0.4, 0.4)] * 21, box=box, score=0.9, handedness=handedness)

    out1 = tracker.update([_h("Right")], frame)
    assert len(out1) == 1
    id1 = out1[0].identity
    assert id1 == "RIGHT HAND 1"

    clock[0] = 0.1
    out2 = tracker.update([_h("Left")], frame)   # flip on frame 2
    assert len(out2) == 1, f"flip produced {len(out2)} hands"
    assert out2[0].identity == id1, (
        f"CR-03 REGRESSION: handedness flip churned identity {id1!r} -> {out2[0].identity!r}"
    )
    assert out2[0].handedness == "Right", "flip should be smoothed back to Right"

    clock[0] = 0.2
    out3 = tracker.update([_h("Right")], frame)
    assert out3[0].identity == id1


# ---------------------------------------------------------------------------
# Import isolation
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Non-square frame back-transform: regression test for skeleton offset bug
# ---------------------------------------------------------------------------
# Root cause (19-01 deviation): _roi_src_triangle used hx=half*frame_w and
# hy=half*frame_h, producing a non-square source region on non-square frames.
# The 4:3 → 1:1 warp distorted the hand image fed to the landmark model,
# causing systematic left-offset of the skeleton on a 640×480 live frame.
# Fix: hx=hy=half*min(frame_w,frame_h) (pixel-square crop).
#
# Regression test: a landmark at the left edge of the crop (x=0.0, y=0.5) on
# a 640×480 frame must map to the ROI's left boundary in frame-normalized coords,
# not to a different column. With the old code (non-square crop) the left edge
# mapped to a different x than expected; with the fix it matches the ROI boundary.

def test_nonsquare_640x480_crop_is_pixel_square():
    """_roi_src_triangle on a 640x480 frame must produce a source triangle whose
    two basis vectors (tl→tr and tl→bl) have EQUAL pixel lengths (pixel-square crop).

    Failure before fix: hx=half*640 ≠ hy=half*480 → non-square source → distorted
    model input → systematic skeleton offset on the live 640×480 frame.
    """
    from ai_pi_cam.detect.hand_pipeline import _roi_src_triangle
    import math

    frame_w, frame_h = 640, 480
    roi = {"cx": 0.5, "cy": 0.5, "size": 0.4, "theta": 0.0}
    src = _roi_src_triangle(roi, frame_w, frame_h)
    tl, tr, bl = src[0], src[1], src[2]

    # Width of the crop (tl→tr) in pixels
    crop_px_w = math.sqrt((tr[0] - tl[0])**2 + (tr[1] - tl[1])**2)
    # Height of the crop (tl→bl) in pixels
    crop_px_h = math.sqrt((bl[0] - tl[0])**2 + (bl[1] - tl[1])**2)

    assert crop_px_w == pytest.approx(crop_px_h, rel=1e-6), (
        f"Crop is non-square: width={crop_px_w:.1f}px height={crop_px_h:.1f}px — "
        f"model input distorted, skeleton will be offset"
    )


def test_nonsquare_back_transform_left_edge_matches_roi_boundary():
    """On a 640×480 frame, a landmark at the left edge of the crop (x=0.0, y=0.5)
    must map to the ROI's left boundary in frame-normalized x.

    With the pixel-square crop fix, the ROI's left pixel boundary is at
    cx - half_px/frame_w = 0.5 - (0.2*480)/640 = 0.5 - 0.15 = 0.35.
    Without the fix (non-square): cx - half*frame_w/frame_w = 0.5 - 0.2 = 0.30.

    This test confirms the fix maps to 0.35, not 0.30 (no spurious x-offset).
    """
    from ai_pi_cam.detect.hand_pipeline import (
        _affine_from_triangles,
        _crop_points_through_inverse,
        _invert_affine,
        _roi_src_triangle,
    )

    frame_w, frame_h = 640, 480
    roi = {"cx": 0.5, "cy": 0.5, "size": 0.4, "theta": 0.0}
    out = 224
    src = _roi_src_triangle(roi, frame_w, frame_h)
    dst = np.array([[0, 0], [out, 0], [0, out]], dtype=np.float64)
    affine = _affine_from_triangles(src, dst)
    inv = _invert_affine(affine)

    # Landmark at left edge of crop, vertical center
    fp = _crop_points_through_inverse([(0.0, 0.5)], inv, out, frame_w, frame_h)

    # With pixel-square fix: half_px = 0.2 * min(640,480) = 96
    # left boundary in frame-norm = (0.5*640 - 96) / 640 = (320-96)/640 = 224/640 = 0.35
    expected_x = (0.5 * frame_w - 0.2 * min(frame_w, frame_h)) / frame_w
    assert fp[0][0] == pytest.approx(expected_x, abs=1e-6), (
        f"Left-edge back-projection x={fp[0][0]:.4f} != expected {expected_x:.4f} "
        f"(skeleton x-offset bug)"
    )


# ---------------------------------------------------------------------------
# IoU tracking gate — constant value + fast-motion survival (HAND-LAT)
# ---------------------------------------------------------------------------

def test_tracking_iou_constant_is_0_3():
    """_MIN_TRACKING_IOU must be 0.3 after the HAND-LAT fix."""
    from ai_pi_cam.detect import hand_pipeline as hp
    assert hp._MIN_TRACKING_IOU == pytest.approx(0.3), (
        f"Expected _MIN_TRACKING_IOU=0.3, got {hp._MIN_TRACKING_IOU}"
    )


def test_tracking_iou_fast_motion_survives_at_0_3():
    """A hand that moves quickly enough to drop IoU to ~0.43 must NOT be dropped at
    the 0.3 gate (it would have been dropped at the old 0.5 gate).

    Two axis-aligned 0.2-size boxes shifted 0.08 in x:
      A: (0.0, 0.0, 0.2, 0.2)   B: (0.08, 0.0, 0.28, 0.2)
      overlap_w = 0.12, overlap_h = 0.20, inter = 0.024
      area_A = area_B = 0.04, union = 0.04 + 0.04 - 0.024 = 0.056
      IoU = 0.024 / 0.056 ≈ 0.429 — above 0.3, below old 0.5
    """
    from ai_pi_cam.detect import hand_pipeline as hp
    box_a = (0.00, 0.0, 0.20, 0.2)
    box_b = (0.08, 0.0, 0.28, 0.2)
    iou = hp._roi_iou(box_a, box_b)
    assert iou == pytest.approx(0.024 / 0.056, abs=1e-6), (
        f"Fixture IoU mismatch: {iou}"
    )
    # IoU is between 0.3 and 0.5 — survives new gate, would fail old gate
    assert iou >= hp._MIN_TRACKING_IOU, (
        f"Fast-motion IoU {iou:.3f} should survive _MIN_TRACKING_IOU={hp._MIN_TRACKING_IOU}"
    )
    assert iou < 0.5, "Fixture IoU should be below old 0.5 gate to validate the fix"


def test_import_no_picamera2_no_cv2_at_module_level():
    before_pc = "picamera2" in sys.modules
    before_cv = "cv2" in sys.modules
    # Fresh import check: hand_pipeline must not pull picamera2/cv2 at import time.
    import importlib
    import ai_pi_cam.detect.hand_pipeline as hp
    importlib.reload(hp)
    assert ("picamera2" in sys.modules) == before_pc or before_pc, \
        "hand_pipeline must not import picamera2 at module level"
    # cv2 may already be loaded by other tests; only assert we didn't NEWLY import it.
    assert ("cv2" in sys.modules) == before_cv or before_cv, \
        "hand_pipeline must not import cv2 at module level"


# ---------------------------------------------------------------------------
# CR-01: HandPipeline output → HandTracker integration — box consistency across
# the DETECT→TRACK transition. The KEY gap: no prior test fed real pipeline boxes
# into the tracker, so the DETECT(palm box) vs TRACK(2x ROI box) mismatch hid.
# ---------------------------------------------------------------------------

def test_landmarks_bbox_is_tight_hull():
    """_landmarks_bbox returns the tight axis-aligned hull of the 21 points, NOT a
    2x-expanded ROI square. This is the single consistent box CR-01 demands."""
    from ai_pi_cam.detect.hand_pipeline import _landmarks_bbox
    pts = _vertical_points(0.5, 0.5, span=0.15)
    x1, y1, x2, y2 = _landmarks_bbox(pts)
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    assert x1 == pytest.approx(min(xs))
    assert y1 == pytest.approx(min(ys))
    assert x2 == pytest.approx(max(xs))
    assert y2 == pytest.approx(max(ys))


def test_pipeline_to_tracker_stable_id_across_detect_track_transition():
    """CR-01 regression — the failure the prior synthetic tests hid.

    Feed the SAME hand through HandPipeline.process across a DETECT frame (no live
    tracks → _detect) and a TRACK frame (one live track → _track), then push each
    frame's Hand output through HandTracker.update. The hand is stationary, so the
    identity MUST persist.

    Why the prior tests missed it: NONE fed real pipeline boxes into the tracker.
    _detect used to emit the small palm box; _track used to emit _roi_bbox(next_roi)
    — the 2x-expanded ROI square — for the SAME hand. Those two box TYPES overlap by
    only ~0.17 IoU, below the tracker's 0.25 gate, so the DETECT→TRACK transition
    churned a NEW identity every time the state machine flipped.

    The fix emits ONE box type (the tight 21-landmark hull) from both paths. To
    isolate the box-TYPE consistency from stub crop-geometry artifacts, the landmark
    output is held byte-identical across the two frames AND the live track is seeded
    from the detect ROI so the same crop is presented on the track frame. The only
    thing that changes between frame 1 and frame 2 is which code path emits the box.

    Stub detector + landmarker; real cv2 warpAffine on a zero frame. No model/camera.
    """
    from ai_pi_cam.detect.hand_pipeline import _landmarks_to_roi, _roi_iou
    from ai_pi_cam.detect.hand_tracker import HandTracker

    det = _StubDetector(box=(0.40, 0.40, 0.60, 0.60))
    pts = _vertical_points(0.50, 0.50, span=0.12)
    # Identical landmark output on every call -> a perfectly stationary hand.
    lm = _StubLandmarker([(pts, 0.9, "Right")])
    pipe = _make_pipeline(det, lm, max_hands=1)
    tracker = HandTracker(ttl_seconds=5.0, id_cap=2)
    frame = np.zeros((480, 480, 3), dtype=np.uint8)

    # Frame 1: DETECT path (no tracks). Emits a Hand whose box is the landmark hull.
    hands1 = pipe.process(frame)
    assert len(hands1) == 1
    assert len(pipe._tracks) == 1
    detect_box = hands1[0].box
    detect_frame_pts = list(hands1[0].landmarks)
    out1 = tracker.update(hands1, frame)
    id1 = out1[0].identity

    # Seed the live track from the SAME frame-space landmarks the detect path
    # produced, so the track crop matches the detect crop and the stationary stub
    # back-projects to the same frame region (stub returns crop-fixed points).
    pipe._tracks = [_landmarks_to_roi(detect_frame_pts)]
    # Track frame's landmark output, back-transformed, equals the detect landmarks.
    lm.script = [(_invert_to_crop(detect_frame_pts, pipe, frame), 0.9, "Right")]
    lm.calls = 0

    # Frame 2: TRACK path. Emits a Hand whose box is ALSO the landmark hull.
    hands2 = pipe.process(frame)
    assert len(hands2) == 1
    track_box = hands2[0].box
    out2 = tracker.update(hands2, frame)
    id2 = out2[0].identity

    iou = _roi_iou(detect_box, track_box)
    assert iou >= 0.25, (
        f"DETECT→TRACK box IoU {iou:.3f} below tracker gate 0.25 — identity churns. "
        f"detect_box={tuple(round(v,3) for v in detect_box)} "
        f"track_box={tuple(round(v,3) for v in track_box)}"
    )
    assert id2 == id1, (
        f"CR-01 REGRESSION: identity churned across DETECT→TRACK ({id1!r} → {id2!r})"
    )


def _invert_to_crop(frame_pts, pipe, frame):
    """Given desired FRAME-space landmarks and the pipe's current single ROI, return
    the CROP-normalized points the stub landmarker must output so that the pipeline's
    inverse-affine back-transform reproduces frame_pts. Mirrors _rotated_crop's affine.
    Pure test helper (uses the real cv2 the pipeline uses)."""
    import cv2
    import numpy as np
    from ai_pi_cam.detect.hand_pipeline import _roi_src_triangle, _LANDMARK_INPUT
    h, w = frame.shape[:2]
    roi = pipe._tracks[0]
    out = _LANDMARK_INPUT
    src = _roi_src_triangle(roi, w, h)
    dst = np.array([[0, 0], [out, 0], [0, out]], dtype=np.float32)
    affine = cv2.getAffineTransform(src, dst)
    fp = np.asarray(frame_pts, dtype=np.float64)
    frame_px = fp * np.array([w, h])
    homog = np.hstack([frame_px, np.ones((frame_px.shape[0], 1))])
    crop_px = homog @ np.asarray(affine, dtype=np.float64).T
    crop_norm = crop_px / float(out)
    return [(float(x), float(y)) for x, y in crop_norm]
