"""
Tests for IdentityTracker — segment-parameterized per-session identity assignment.
All tests use synthetic Detection objects and numpy frames; no cv2, no picamera2,
no LiteRT required. Time is injected via _now= so TTL can be controlled without sleeping.
"""
import sys
import time

import numpy as np
import pytest

from ai_pi_cam.detect.labels import Detection
from ai_pi_cam.detect.identity_tracker import IdentityTracker


def _det(box, label="person", score=0.9):
    return Detection(box=box, label=label, score=score)


def _frame(h=240, w=320):
    return np.zeros((h, w, 3), dtype=np.uint8)


def _colored_frame(box, rgb_color, h=240, w=320):
    """Paint the normalized box region with rgb_color, rest black."""
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    x1 = int(box[0] * w)
    y1 = int(box[1] * h)
    x2 = int(box[2] * w)
    y2 = int(box[3] * h)
    frame[y1:y2, x1:x2] = rgb_color
    return frame


# ---------------------------------------------------------------------------
# REQ-P20-01: test_cross_mode_persistence_face
# ---------------------------------------------------------------------------

def test_cross_mode_persistence_face():
    """face-2 must survive a 90s cross-mode gap (> active_ttl=30, < long_ttl=600)."""
    t = [0.0]
    tracker = IdentityTracker("face", active_ttl_seconds=30.0, long_session_ttl_seconds=600.0, _now=lambda: t[0])

    box_a = (0.1, 0.1, 0.3, 0.3)
    box_b = (0.6, 0.6, 0.8, 0.8)
    frame = _frame()

    # Establish face-1 and face-2
    t[0] = 0.0
    tracker.update([_det(box_a, label="face"), _det(box_b, label="face")], frame)
    t[0] = 0.1
    result = tracker.update([_det(box_a, label="face"), _det(box_b, label="face")], frame)
    labels = {r.label for r in result}
    assert "face-1" in labels and "face-2" in labels

    # Simulate 90s in another mode (NO update() calls)
    t[0] = 90.0

    # Only the face-2 box reappears
    result = tracker.update([_det(box_b, label="face")], frame)
    assert len(result) == 1, f"Expected 1 detection, got {len(result)}"
    assert result[0].label == "face-2", (
        f"Expected 'face-2' after 90s cross-mode gap, got '{result[0].label}'; "
        "identity must persist across mode-inactive periods when gap < long_session_ttl"
    )


# ---------------------------------------------------------------------------
# REQ-P20-02: test_cross_mode_persistence_person
# ---------------------------------------------------------------------------

def test_cross_mode_persistence_person():
    """person-1 or person-2 must survive a 90s cross-mode gap."""
    t = [0.0]
    tracker = IdentityTracker("person", active_ttl_seconds=30.0, long_session_ttl_seconds=600.0, _now=lambda: t[0])

    box_a = (0.1, 0.1, 0.3, 0.5)
    box_b = (0.6, 0.1, 0.8, 0.5)
    frame = _frame()

    # Establish person-1 and person-2
    t[0] = 0.0
    tracker.update([_det(box_a, label="person"), _det(box_b, label="person")], frame)
    t[0] = 0.1
    result = tracker.update([_det(box_a, label="person"), _det(box_b, label="person")], frame)
    labels = {r.label for r in result}
    assert "person-1" in labels and "person-2" in labels

    # Remember which box got which ID
    by_box_b_label = None
    for r in result:
        cx = (r.box[0] + r.box[2]) / 2
        if cx > 0.5:
            by_box_b_label = r.label

    # 90s cross-mode gap
    t[0] = 90.0

    # Only box_b reappears
    result = tracker.update([_det(box_b, label="person")], frame)
    assert len(result) == 1
    assert result[0].label == by_box_b_label, (
        f"Expected '{by_box_b_label}' after 90s gap, got '{result[0].label}'; "
        "person identity must persist across mode-inactive periods"
    )


# ---------------------------------------------------------------------------
# REQ-P20-03: test_segment_independence
# ---------------------------------------------------------------------------

def test_segment_independence():
    """face and person trackers are fully independent; each starts from ordinal 1."""
    face_tracker = IdentityTracker("face")
    person_tracker = IdentityTracker("person")

    box = (0.3, 0.3, 0.5, 0.5)
    frame = _frame()

    f_result = face_tracker.update([_det(box, label="face")], frame)
    p_result = person_tracker.update([_det(box, label="person")], frame)

    assert len(f_result) == 1
    assert len(p_result) == 1
    assert f_result[0].label == "face-1"
    assert p_result[0].label == "person-1"
    assert f_result[0].label != p_result[0].label


# ---------------------------------------------------------------------------
# REQ-P20-04: test_no_id_inflation_after_mode_switch
# ---------------------------------------------------------------------------

def test_no_id_inflation_after_mode_switch():
    """Two faces survive a 90s gap and return with their original ordinals."""
    t = [0.0]
    tracker = IdentityTracker("face", active_ttl_seconds=30.0, long_session_ttl_seconds=600.0, _now=lambda: t[0])

    box_a = (0.1, 0.1, 0.3, 0.3)
    box_b = (0.6, 0.6, 0.8, 0.8)
    frame = _frame()

    # Establish face-1 and face-2
    t[0] = 0.0
    tracker.update([_det(box_a, label="face"), _det(box_b, label="face")], frame)
    t[0] = 0.1
    tracker.update([_det(box_a, label="face"), _det(box_b, label="face")], frame)

    # 90s cross-mode gap
    t[0] = 90.0

    # Both reappear
    result = tracker.update([_det(box_a, label="face"), _det(box_b, label="face")], frame)
    assert len(result) == 2

    labels = {r.label for r in result}
    ordinals = [int(lbl.split("-")[1]) for lbl in labels]
    max_ordinal = max(ordinals)

    assert max_ordinal <= 2, (
        f"Max ordinal {max_ordinal} exceeds 2 after mode switch; "
        "ID counter must not inflate when gap < long_session_ttl"
    )
    assert labels == {"face-1", "face-2"}, f"Expected {{face-1, face-2}}, got {labels}"


# ---------------------------------------------------------------------------
# REQ-P20-05: test_long_session_ttl_recycle
# ---------------------------------------------------------------------------

def test_long_session_ttl_recycle():
    """Pool entries recycled only after long_session_ttl, not active_ttl."""
    t = [0.0]
    tracker = IdentityTracker(
        "face",
        active_ttl_seconds=5.0,
        long_session_ttl_seconds=20.0,
        id_cap=2,
        _now=lambda: t[0],
    )

    box = (0.3, 0.3, 0.5, 0.5)
    frame = _frame()

    # Establish face-1 at t=0
    t[0] = 0.0
    tracker.update([_det(box, label="face")], frame)

    # Gap of 10s — > active_ttl, < long_ttl
    t[0] = 10.0
    result = tracker.update([_det(box, label="face")], frame)
    assert len(result) == 1
    assert result[0].label == "face-1", (
        f"Expected 'face-1' at 10s gap (< long_ttl=20s), got '{result[0].label}'"
    )

    # Disappear again
    t[0] = 11.0
    tracker.update([], frame)

    # Gap of 25s from last seen (> long_ttl=20s) → slot should recycle
    t[0] = 36.0
    result = tracker.update([_det(box, label="face")], frame)
    assert len(result) == 1
    ordinal = int(result[0].label.split("-")[1])
    assert ordinal <= 2, (
        f"After long_ttl recycle, ordinal {ordinal} exceeds id_cap=2"
    )


# ---------------------------------------------------------------------------
# REQ-P20-07: test_person_tracker_overhead_ms
# ---------------------------------------------------------------------------

@pytest.mark.perf
def test_person_tracker_overhead_ms():
    """IdentityTracker('person') overhead < 8ms average over 1000 calls (load-tolerant)."""
    tracker = IdentityTracker("person")

    boxes = [
        (0.1, 0.05, 0.25, 0.45),
        (0.3, 0.05, 0.45, 0.45),
        (0.5, 0.05, 0.65, 0.45),
        (0.7, 0.05, 0.85, 0.45),
    ]
    dets = [_det(b, label="person") for b in boxes]
    frame = _frame()

    # Warm up
    tracker.update(dets, frame)

    n = 1000
    t0 = time.perf_counter()
    for _ in range(n):
        tracker.update(dets, frame)
    elapsed_ms = (time.perf_counter() - t0) * 1000
    avg_ms = elapsed_ms / n
    assert avg_ms < 8.0, f"Average update() took {avg_ms:.3f} ms — exceeds 8 ms budget (load-tolerant threshold)"


# ---------------------------------------------------------------------------
# BL-02 regression: id_cap active tracks + new detection must NOT duplicate IDs
# ---------------------------------------------------------------------------

def test_no_id_duplicate_when_all_slots_active():
    """BL-02: when all id_cap slots are live and pool is empty, a new detection
    must not receive an ID that is already in _active."""
    t = [0.0]
    id_cap = 2
    tracker = IdentityTracker(
        "person", active_ttl_seconds=30.0, long_session_ttl_seconds=600.0,
        id_cap=id_cap, _now=lambda: t[0],
    )
    frame = _frame()

    box_a = (0.05, 0.05, 0.25, 0.85)
    box_b = (0.35, 0.05, 0.55, 0.85)
    box_c = (0.65, 0.05, 0.85, 0.85)

    # Fill all id_cap slots with live tracks
    t[0] = 0.0
    result = tracker.update([_det(box_a), _det(box_b)], frame)
    assert len(result) == 2
    active_ids_before = {r.label for r in result}
    assert len(active_ids_before) == 2, "precondition: two distinct IDs assigned"

    # Advance time slightly (tracks stay active via IoU match) and add a 3rd detection
    # that cannot match either existing box (far away). All slots full, pool empty.
    t[0] = 0.1
    result = tracker.update([_det(box_a), _det(box_b), _det(box_c)], frame)
    all_labels = [r.label for r in result]
    assert len(all_labels) == len(set(all_labels)), (
        f"Duplicate IDs detected: {all_labels}. "
        "BL-02: _next_id must not re-issue an active ID when all slots are full."
    )


# ---------------------------------------------------------------------------
# WR-01 regression: cosine winner must not be overridden by a higher-IoU fallback entry
# ---------------------------------------------------------------------------

def test_cosine_winner_takes_priority_over_iou_fallback():
    """WR-01: when pool has two entries — one matching by cosine similarity,
    another with higher IoU but below cosine threshold — the cosine winner must
    be chosen, not the IoU-fallback entry."""
    t = [0.0]
    tracker = IdentityTracker(
        "person", active_ttl_seconds=30.0, long_session_ttl_seconds=600.0,
        id_cap=4, iou_threshold=0.25, desc_similarity=0.75, _now=lambda: t[0],
    )
    # Use distinct colored patches so cosine similarity is deterministic.
    RED = (200, 30, 30)
    BLUE = (30, 30, 200)
    h, w = 240, 320

    box_cosine = (0.1, 0.1, 0.3, 0.5)   # entry we want the cosine match for
    box_iou_only = (0.1, 0.1, 0.4, 0.6)  # same region overlap (high IoU) but different color

    # Establish person-1 (red box) so its descriptor lands in pool
    t[0] = 0.0
    frame_red = _colored_frame(box_cosine, RED)
    result = tracker.update([_det(box_cosine)], frame_red)
    assert result[0].label == "person-1"

    # Disappear (go to pool)
    t[0] = 1.0
    tracker.update([], frame_red)

    # Add person-2 with a blue appearance at a slightly overlapping but distinct box
    t[0] = 1.1
    frame_blue = _colored_frame(box_iou_only, BLUE)
    result = tracker.update([_det(box_iou_only)], frame_blue)
    # The blue box may become person-2 since it won't match the red pool entry by cosine
    # (colors are very different). It may re-acquire or get a new ID — both are acceptable.
    # What matters is that after this, the pool still has person-1's red descriptor.
    t[0] = 2.0
    tracker.update([], frame_blue)

    # Now present a new red detection near box_cosine. It should re-acquire person-1
    # (cosine match) and NOT be assigned to person-2 just because of IoU overlap.
    t[0] = 2.1
    frame_red2 = _colored_frame(box_cosine, RED)
    result = tracker.update([_det(box_cosine)], frame_red2)
    cosine_matched = any(r.label == "person-1" for r in result)
    labels = [r.label for r in result]
    assert cosine_matched, (
        f"WR-01: cosine match should win re-acquisition of person-1, got {labels}. "
        "Cosine winner must take priority over a higher-IoU fallback entry."
    )


# ---------------------------------------------------------------------------
# REQ-P20-08: test_person_reacquisition_within_long_ttl
# ---------------------------------------------------------------------------

def test_person_reacquisition_within_long_ttl():
    """person-1 reclaims its ID after a 60s absence (< long_ttl=120s)."""
    t = [0.0]
    tracker = IdentityTracker(
        "person",
        active_ttl_seconds=5.0,
        long_session_ttl_seconds=120.0,
        _now=lambda: t[0],
    )

    box = (0.3, 0.1, 0.6, 0.9)
    RED = (200, 50, 50)
    frame = _colored_frame(box, RED)

    # Establish person-1
    t[0] = 0.0
    result = tracker.update([_det(box, label="person")], frame)
    assert result[0].label == "person-1"
    t[0] = 0.5
    tracker.update([_det(box, label="person")], frame)

    # Disappear for 60s (> active_ttl=5, < long_ttl=120)
    t[0] = 60.5
    result = tracker.update([_det(box, label="person")], _colored_frame(box, RED))
    assert len(result) == 1
    assert result[0].label == "person-1", (
        f"Expected 'person-1' after 60s gap (< long_ttl=120s), got '{result[0].label}'"
    )


# ---------------------------------------------------------------------------
# H-2 regression: _id_counter must not climb unbounded after recycling
# ---------------------------------------------------------------------------

def test_id_counter_does_not_inflate_after_recycle():
    """H-2: each recycle past id_cap must reset _id_counter to the recycled ordinal,
    so the counter tracks the live high-water mark instead of climbing forever.
    Before the fix, branches 2/3 of _next_id left _id_counter permanently over cap,
    so every subsequent new track went straight to the recycle path and the counter
    grew without bound."""
    t = [0.0]
    id_cap = 2
    long_ttl = 600.0
    tracker = IdentityTracker(
        "person", active_ttl_seconds=1.0, long_session_ttl_seconds=long_ttl,
        id_cap=id_cap, _now=lambda: t[0],
    )
    frame = _frame()
    # Six disjoint regions so successive detections never IoU-match.
    far = [
        (0.02, 0.02, 0.14, 0.14), (0.30, 0.02, 0.42, 0.14),
        (0.60, 0.02, 0.72, 0.14), (0.02, 0.40, 0.14, 0.52),
        (0.30, 0.40, 0.42, 0.52), (0.60, 0.40, 0.72, 0.52),
    ]

    # Each round: present a NEW disjoint box. The previous track has dropped to the
    # pool (gap > active_ttl) but NOT expired (gap < long_ttl), so when _id_counter
    # exceeds id_cap _next_id force-recycles a pooled entry (branch 3). The OLD code
    # left _id_counter at its inflated value after each recycle → unbounded climb.
    for i in range(40):
        t[0] = 5.0 + i * 5.0  # gap of 5s each: > active_ttl=1, << long_ttl=600
        box = far[i % len(far)]
        tracker.update([_det(box)], frame)

    assert tracker._id_counter <= id_cap, (
        f"_id_counter inflated to {tracker._id_counter}; must stay <= id_cap={id_cap} "
        "after recycling (counter should track the recycled ordinal)."
    )
    # No active id may collide; recycle assertion would have fired otherwise.
    active_ids = [t["id"] for t in tracker._active]
    assert len(active_ids) == len(set(active_ids))


# ---------------------------------------------------------------------------
# H-3 regression: pool churn beyond id_cap must keep a still-recyclable identity
# ---------------------------------------------------------------------------

def test_pool_dedup_preserves_recyclable_identity():
    """H-3: when the pool momentarily holds a duplicate id (a double-count from a
    re-add path) it can exceed id_cap. The OLD _expire_pool truncated to the newest
    [-id_cap:] by last_seen, which evicts a DISTINCT older-but-recyclable identity
    instead of removing the duplicate → ID churn defeating OPTION-2 persistence.
    The dedup-by-id pass must drop the duplicate and keep every distinct identity."""
    t = [0.0]
    id_cap = 2
    long_ttl = 600.0
    tracker = IdentityTracker(
        "person", active_ttl_seconds=1.0, long_session_ttl_seconds=long_ttl,
        id_cap=id_cap, _now=lambda: t[0],
    )
    box_a = (0.05, 0.05, 0.30, 0.85)   # older distinct identity person-1
    box_b = (0.65, 0.05, 0.90, 0.85)   # the duplicated identity person-2

    # Seed the pool with the double-count state that a re-add path can transiently
    # produce: person-1 (oldest), then person-2 appearing twice (stale + fresh).
    # Pool length = 3 > id_cap=2 → old truncation keeps newest-2 = [p2_stale, p2_fresh]
    # and EVICTS person-1 (the still-recyclable older identity). Dedup keeps {p1, p2}.
    tracker._pool = [
        {"id": "person-1", "box": box_a, "score": 0.9, "last_seen": 10.0, "desc": None},
        {"id": "person-2", "box": box_b, "score": 0.9, "last_seen": 20.0, "desc": None},
        {"id": "person-2", "box": box_b, "score": 0.9, "last_seen": 30.0, "desc": None},
    ]

    # Run the expiry pass at a time within long_ttl for all entries.
    t[0] = 40.0  # < long_ttl from oldest last_seen=10 → person-1 still recyclable
    tracker._expire_pool(40.0)

    pool_ids = sorted(p["id"] for p in tracker._pool)
    # OLD truncation drops the older DISTINCT person-1 and keeps the two person-2
    # duplicates → ["person-2", "person-2"]. Dedup keeps each distinct id once.
    assert pool_ids == ["person-1", "person-2"], (
        f"Pool churned: expected ['person-1', 'person-2'], got {pool_ids}. "
        "H-3: dedup-by-id must drop the duplicate, not a distinct recyclable identity."
    )

    # And the surviving person-1 must re-acquire its id by IoU within long_ttl.
    t[0] = 41.0
    res = tracker.update([_det(box_a)], _frame())
    assert any(r.label == "person-1" for r in res), (
        f"person-1 not recyclable after expiry: {[r.label for r in res]}"
    )


# ---------------------------------------------------------------------------
# M-1 regression: inverted detection boxes must still yield a descriptor
# ---------------------------------------------------------------------------

def test_inverted_box_descriptor():
    """M-1: a box with x2<x1 / y2<y1 must normalize before slicing so a valid-size
    region still produces a descriptor (not None from an empty numpy crop)."""
    from ai_pi_cam.detect.identity_tracker import _compute_desc
    RED = (200, 30, 30)
    # Paint the upright region, then query with an inverted box covering the same area.
    frame = _colored_frame((0.2, 0.2, 0.7, 0.7), RED)
    inverted = (0.7, 0.7, 0.2, 0.2)
    desc = _compute_desc(frame, inverted, 16)
    assert desc is not None, "inverted box yielded no descriptor (empty crop not normalized)"
    assert desc.shape == (16 * 16 * 3,)
