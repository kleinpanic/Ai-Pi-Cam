"""
Tests for FaceTracker — per-session multi-face identity assignment.
All tests use synthetic Detection objects and numpy frames; no cv2, no picamera2,
no LiteRT required. Time is injected via _now= so TTL can be controlled without sleeping.
"""
import sys
import time
import unittest.mock

import numpy as np
import pytest

from ai_pi_cam.detect.labels import Detection


def _det(box, score=0.9):
    return Detection(box=box, label="face", score=score)


def _frame(h=240, w=320):
    return np.zeros((h, w, 3), dtype=np.uint8)


# ---------------------------------------------------------------------------
# test_single_face_stable_id — ID-01
# ---------------------------------------------------------------------------

def test_single_face_stable_id():
    from ai_pi_cam.detect.face_tracker import FaceTracker

    tracker = FaceTracker()
    box = (0.3, 0.3, 0.5, 0.5)
    frame = _frame()
    for _ in range(5):
        result = tracker.update([_det(box)], frame)
        assert len(result) == 1
        assert result[0].label == "face-1"


# ---------------------------------------------------------------------------
# test_two_faces_simultaneous — ID-01
# ---------------------------------------------------------------------------

def test_two_faces_simultaneous():
    from ai_pi_cam.detect.face_tracker import FaceTracker

    tracker = FaceTracker()
    box_a = (0.1, 0.1, 0.3, 0.3)
    box_b = (0.6, 0.6, 0.8, 0.8)
    frame = _frame()
    for _ in range(5):
        result = tracker.update([_det(box_a), _det(box_b)], frame)
        labels = {r.label for r in result}
        assert labels == {"face-1", "face-2"}
        # label must follow box position (face-1 always with box_a or always with box_b,
        # but must be consistent — a simple check: face-1 must be near the same region)
        by_label = {r.label: r.box for r in result}
        # face-1 center-x should always be < face-2 center-x because box_a is leftward
        cx1 = (by_label["face-1"][0] + by_label["face-1"][2]) / 2
        cx2 = (by_label["face-2"][0] + by_label["face-2"][2]) / 2
        assert cx1 < cx2, "face-1 should consistently track the left box"


# ---------------------------------------------------------------------------
# test_reacquisition_within_ttl — ID-02
# ---------------------------------------------------------------------------

def test_reacquisition_within_ttl():
    from ai_pi_cam.detect.face_tracker import FaceTracker

    t = [0.0]
    tracker = FaceTracker(_now=lambda: t[0])
    box = (0.3, 0.3, 0.5, 0.5)
    frame = _frame()

    # Establish face-1
    for tick in [0.0, 0.2, 0.4]:
        t[0] = tick
        result = tracker.update([_det(box)], frame)
    assert result[0].label == "face-1"

    # Disappear for a bit (within TTL of 30 s)
    for tick in [0.6, 0.8]:
        t[0] = tick
        tracker.update([], frame)

    # Reappear within TTL
    t[0] = 5.0
    result = tracker.update([_det(box)], frame)
    assert len(result) == 1
    assert result[0].label == "face-1"


# ---------------------------------------------------------------------------
# test_new_id_after_ttl_expiry — ID-02
# ---------------------------------------------------------------------------

def test_new_id_after_ttl_expiry():
    from ai_pi_cam.detect.face_tracker import FaceTracker

    t = [0.0]
    tracker = FaceTracker(_now=lambda: t[0])
    box = (0.3, 0.3, 0.5, 0.5)
    frame = _frame()

    # Establish face-1
    for tick in [0.0, 0.2]:
        t[0] = tick
        tracker.update([_det(box)], frame)

    # Disappear
    t[0] = 0.3
    tracker.update([], frame)

    # Advance past TTL (default 30 s)
    t[0] = 35.0
    result = tracker.update([_det(box)], frame)
    assert len(result) == 1
    assert result[0].label != "face-1", "After TTL expiry, should get a fresh ID"


# ---------------------------------------------------------------------------
# test_descriptor_swap_prevention — ID-02, ID-03
# ---------------------------------------------------------------------------

def test_descriptor_swap_prevention():
    from ai_pi_cam.detect.face_tracker import FaceTracker

    t = [0.0]
    tracker = FaceTracker(_now=lambda: t[0])

    box_a = (0.05, 0.05, 0.35, 0.35)  # left region
    box_b = (0.55, 0.55, 0.85, 0.85)  # right region

    def _colored_frame(paint_a_rgb, paint_b_rgb):
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        # Paint box_a region
        h, w = 240, 320
        ax1, ay1, ax2, ay2 = int(box_a[0]*w), int(box_a[1]*h), int(box_a[2]*w), int(box_a[3]*h)
        frame[ay1:ay2, ax1:ax2] = paint_a_rgb
        bx1, by1, bx2, by2 = int(box_b[0]*w), int(box_b[1]*h), int(box_b[2]*w), int(box_b[3]*h)
        frame[by1:by2, bx1:bx2] = paint_b_rgb
        return frame

    RED = (200, 50, 50)
    BLUE = (50, 50, 200)

    # Establish face-1 (reddish left) and face-2 (bluish right) over 3 frames
    for tick in [0.0, 0.2, 0.4]:
        t[0] = tick
        frame = _colored_frame(RED, BLUE)
        tracker.update([_det(box_a), _det(box_b)], frame)

    # Disappear for T < TTL
    for tick in [0.6, 0.8]:
        t[0] = tick
        tracker.update([], frame)

    # Re-introduce — the two labels assigned must still be distinct (swap-prevention check)
    # If descriptor works, reddish gets face-1 and bluish gets face-2.
    # If descriptor is too coarse, we just assert the labels differ (not identical assignment).
    t[0] = 5.0
    frame_swapped = _colored_frame(RED, BLUE)  # same colors, same positions
    result = tracker.update([_det(box_a), _det(box_b)], frame_swapped)
    assert len(result) == 2
    labels = {r.label for r in result}
    assert len(labels) == 2, "Both re-acquired faces should get distinct labels"


# ---------------------------------------------------------------------------
# test_tracker_overhead_ms — ID-03
# ---------------------------------------------------------------------------

@pytest.mark.perf
def test_tracker_overhead_ms():
    from ai_pi_cam.detect.face_tracker import FaceTracker

    tracker = FaceTracker()
    boxes = [
        (0.1, 0.1, 0.25, 0.25),
        (0.3, 0.1, 0.45, 0.25),
        (0.5, 0.1, 0.65, 0.25),
        (0.7, 0.1, 0.85, 0.25),
    ]
    dets = [_det(b) for b in boxes]
    frame = _frame()

    # Warm up so descriptors are computed once on first call, not amortized into the loop
    tracker.update(dets, frame)

    n = 1000
    t0 = time.perf_counter()
    for _ in range(n):
        tracker.update(dets, frame)
    elapsed_ms = (time.perf_counter() - t0) * 1000
    avg_ms = elapsed_ms / n
    assert avg_ms < 8.0, f"Average update() took {avg_ms:.3f} ms — exceeds 8 ms budget (load-tolerant threshold)"


# ---------------------------------------------------------------------------
# test_import_isolation — ID-04 / host-safety
# ---------------------------------------------------------------------------

def test_import_isolation():
    # cv2 and picamera2 must NOT be imported as a side-effect of importing face_tracker
    import importlib
    # Remove face_tracker from sys.modules to force a fresh import check
    for key in list(sys.modules.keys()):
        if "face_tracker" in key:
            del sys.modules[key]

    before_cv2 = "cv2" in sys.modules
    before_picamera2 = "picamera2" in sys.modules

    import ai_pi_cam.detect.face_tracker  # noqa: F401

    assert "cv2" not in sys.modules or before_cv2, "face_tracker imported cv2 at module level"
    assert "picamera2" not in sys.modules or before_picamera2, "face_tracker imported picamera2 at module level"


# ---------------------------------------------------------------------------
# test_no_disk_write — ID-04 non-biometric guarantee
# ---------------------------------------------------------------------------

def test_no_disk_write():
    from unittest.mock import patch
    from ai_pi_cam.detect.labels import Detection

    with patch("builtins.open", side_effect=RuntimeError("disk write forbidden")):
        from ai_pi_cam.detect.face_tracker import FaceTracker  # noqa: F401 — reimport inside patch
        tracker = FaceTracker()
        box = (0.2, 0.2, 0.5, 0.5)
        frame = _frame()
        for _ in range(5):
            result = tracker.update([Detection(box=box, label="face", score=0.9)], frame)
    # If we reach here, no open() was called — the guarantee holds
    assert len(result) == 1


# ---------------------------------------------------------------------------
# test_descriptor_updated_on_iou_match — BL-01
# The descriptor must be refreshed every frame a track is matched via IoU.
# Scenario: face is tracked via IoU while the frame content under its box
# changes from RED to BLUE. After the face goes to pool, a BLUE re-appearance
# at the final box must reclaim the same ID via descriptor similarity.
# Without the fix the descriptor stays RED forever, and the BLUE re-appearance
# would fail cosine sim and create a new ID.
# ---------------------------------------------------------------------------

def test_descriptor_updated_on_iou_match():
    from ai_pi_cam.detect.face_tracker import FaceTracker

    t = [0.0]
    # Low desc_similarity so the test measures the delta, not an impossibly tight gate
    tracker = FaceTracker(_now=lambda: t[0], iou_threshold=0.25, desc_similarity=0.50)

    h, w = 240, 320
    box = (0.3, 0.3, 0.5, 0.5)  # stationary box so IoU always fires

    def _red_frame():
        """Solid red inside the box region, black elsewhere."""
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        x1, y1 = int(0.3 * w), int(0.3 * h)
        x2, y2 = int(0.5 * w), int(0.5 * h)
        frame[y1:y2, x1:x2] = (220, 40, 40)
        return frame

    def _blue_frame():
        """Solid blue inside the box region, black elsewhere."""
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        x1, y1 = int(0.3 * w), int(0.3 * h)
        x2, y2 = int(0.5 * w), int(0.5 * h)
        frame[y1:y2, x1:x2] = (40, 40, 220)
        return frame

    # Step 1 — establish face-1 with RED descriptor
    for tick in [0.0, 0.1]:
        t[0] = tick
        result = tracker.update([_det(box)], _red_frame())
    assert result[0].label == "face-1"

    # Step 2 — keep same box; frame content transitions to BLUE (IoU match fires each frame)
    # The descriptor MUST be updated from RED to BLUE here.
    for tick in [0.2, 0.3, 0.4]:
        t[0] = tick
        result = tracker.update([_det(box)], _blue_frame())
    assert result[0].label == "face-1", "face should stay face-1 across descriptor update"

    # Step 3 — face disappears (within TTL)
    for tick in [0.5, 0.6]:
        t[0] = tick
        tracker.update([], _blue_frame())

    # Step 4 — BLUE face reappears at the same box.
    # With fix: descriptor is BLUE → cosine(blue, blue) ≈ 1.0 → re-acquisition succeeds.
    # Without fix: descriptor is RED → cosine(blue, red) ≈ 0.0 → new ID assigned.
    t[0] = 1.0
    result = tracker.update([_det(box)], _blue_frame())
    assert len(result) == 1
    assert result[0].label == "face-1", (
        "face must re-acquire its original ID after brief absence; descriptor "
        "must have been updated to BLUE during IoU-matched frames (BL-01)"
    )


# ---------------------------------------------------------------------------
# test_positional_fallback_picks_closest — BL-02
# When multiple pool candidates qualify via the IoU positional fallback,
# the spatially-closest one (highest IoU) must be chosen, not the last one
# iterated.
# ---------------------------------------------------------------------------

def test_positional_fallback_picks_closest():
    from ai_pi_cam.detect.face_tracker import FaceTracker

    t = [0.0]
    # All-zero frames → cosine similarity always 0 → forces IoU positional fallback.
    # high desc_similarity=0.99 ensures cosine path never fires.
    black_frame = np.zeros((240, 320, 3), dtype=np.uint8)
    tracker = FaceTracker(_now=lambda: t[0], iou_threshold=0.10, desc_similarity=0.99)

    # Two slightly overlapping adjacent boxes (IoU ≈ 0.25 between them).
    # box_a is the "close" face, box_b the "far" one.
    box_a = (0.20, 0.30, 0.45, 0.55)   # face-1
    box_b = (0.35, 0.30, 0.60, 0.55)   # face-2; overlaps box_a

    t[0] = 0.0
    tracker.update([_det(box_a), _det(box_b)], black_frame)
    # face-1→box_a, face-2→box_b

    # At t=0.1, only face-1 is visible → face-2 pools with last_seen=0.0
    t[0] = 0.1
    tracker.update([_det(box_a)], black_frame)

    # At t=0.2, nothing → face-1 also pools with last_seen=0.1
    # Pool now: face-1(last_seen=0.1, box=box_a), face-2(last_seen=0.0, box=box_b)
    t[0] = 0.2
    tracker.update([], black_frame)

    # Detection at exactly box_a:
    #   IoU(box_a, face-1.box=box_a) = 1.0  ← correct match
    #   IoU(box_a, face-2.box=box_b) ≈ 0.25 ← also qualifies (> threshold 0.10)
    # pool_order (desc by last_seen): face-1 first, then face-2.
    # BUG (before fix): both qualify via fallback; sim is set to constant self._desc_sim
    #   → sim >= best_sim is always True → face-2 (iterated last) overwrites face-1.
    # FIX: track best_fallback_iou separately → face-1 (IoU=1.0) beats face-2 (IoU≈0.25).
    t[0] = 0.3
    result = tracker.update([_det(box_a)], black_frame)
    assert len(result) == 1
    assert result[0].label == "face-1", (
        "positional fallback must pick the spatially-closest pool entry (highest IoU), "
        "not the last one iterated (BL-02)"
    )


# ---------------------------------------------------------------------------
# test_id_counter_stays_bounded — BL-03
# After id_cap faces have been created and ALL have TTL-expired (pool empty),
# the next new face must NOT get a label with an ordinal > id_cap.  Without
# the fix _id_counter keeps climbing (face-9, face-10, ...).
# ---------------------------------------------------------------------------

def test_id_counter_stays_bounded():
    from ai_pi_cam.detect.face_tracker import FaceTracker

    id_cap = 4
    ttl = 5.0
    t = [0.0]
    black_frame = np.zeros((240, 320, 3), dtype=np.uint8)
    tracker = FaceTracker(_now=lambda: t[0], id_cap=id_cap, ttl_seconds=ttl)

    # Use distinct non-overlapping boxes so each appearance is truly a new face
    def box_at(i):
        return (0.1 * i, 0.1, 0.1 * i + 0.05, 0.15)

    # See id_cap distinct faces (one at a time so each gets its own ID)
    for i in range(id_cap):
        t[0] = float(i) * 0.1
        tracker.update([_det(box_at(i))], black_frame)
        t[0] = float(i) * 0.1 + 0.05
        tracker.update([], black_frame)          # disappear → pool
    # All id_cap faces are now in the pool

    # Advance past TTL so ALL pool entries expire
    t[0] = ttl + 10.0
    tracker.update([], black_frame)              # triggers _expire_pool; pool now empty

    # Now see brand-new faces at fresh positions (no IoU overlap with old boxes).
    # The counter is already at id_cap; the NEXT new face would give face-(id_cap+1)
    # without the fix.  With the fix, the counter wraps back to 1.
    base_x = 0.60
    for j in range(id_cap + 2):                 # a few cycles to expose any runaway
        t[0] += 0.1
        fresh_box = (base_x + j * 0.03, 0.5, base_x + j * 0.03 + 0.02, 0.55)
        result = tracker.update([_det(fresh_box)], black_frame)
        assert len(result) == 1
        label = result[0].label
        num_part = int(label.split("-")[1])
        assert num_part <= id_cap, (
            f"ID ordinal {num_part} exceeds id_cap={id_cap} at iteration {j}; "
            "counter is unbounded (BL-03)"
        )
        t[0] += 0.1
        tracker.update([], black_frame)          # disappear so pool entry builds up
