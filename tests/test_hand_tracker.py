"""
Unit tests for HandTracker — per-handedness stable ordinal identity tracker.

Synthetic Hand objects, synthetic rgb_frame (numpy zeros). Mock clock via
_now parameter. No cv2, no picamera2, no model import.
"""
import time

import numpy as np
import pytest


def _hand(box, handedness="Right", score=0.9):
    from ai_pi_cam.detect.labels import Hand
    return Hand(
        landmarks=[(0.5, 0.5)] * 21,
        box=box,
        score=score,
        handedness=handedness,
    )


def _frame(h=480, w=640):
    return np.zeros((h, w, 3), dtype=np.uint8)


def _make_tracker(ttl=5.0, id_cap=2, _now=None):
    from ai_pi_cam.detect.hand_tracker import HandTracker
    return HandTracker(ttl_seconds=ttl, id_cap=id_cap, _now=_now)


# ---------------------------------------------------------------------------
# Basic ordinal assignment
# ---------------------------------------------------------------------------

def test_single_right_hand():
    """One Right hand → identity='RIGHT HAND 1'."""
    clock = [0.0]
    tracker = _make_tracker(_now=lambda: clock[0])
    hands = [_hand((0.1, 0.1, 0.5, 0.5), handedness="Right")]
    result = tracker.update(hands, _frame())
    assert len(result) == 1
    assert result[0].identity == "RIGHT HAND 1"


def test_two_right_hands():
    """Two Right hands → distinct ordinals RIGHT HAND 1 and RIGHT HAND 2."""
    clock = [0.0]
    tracker = _make_tracker(_now=lambda: clock[0])
    hands = [
        _hand((0.0, 0.0, 0.3, 0.3), handedness="Right"),
        _hand((0.5, 0.5, 0.8, 0.8), handedness="Right"),
    ]
    result = tracker.update(hands, _frame())
    assert len(result) == 2
    identities = {r.identity for r in result}
    assert "RIGHT HAND 1" in identities
    assert "RIGHT HAND 2" in identities


def test_left_right_independent_ordinals():
    """One Right + one Left → RIGHT HAND 1 + LEFT HAND 1 (not RIGHT HAND 2)."""
    clock = [0.0]
    tracker = _make_tracker(_now=lambda: clock[0])
    hands = [
        _hand((0.0, 0.0, 0.3, 0.3), handedness="Right"),
        _hand((0.5, 0.5, 0.8, 0.8), handedness="Left"),
    ]
    result = tracker.update(hands, _frame())
    assert len(result) == 2
    identities = {r.identity for r in result}
    assert "RIGHT HAND 1" in identities
    assert "LEFT HAND 1" in identities
    assert "RIGHT HAND 2" not in identities


# ---------------------------------------------------------------------------
# Re-acquire and TTL
# ---------------------------------------------------------------------------

def test_reacquire_same_ordinal():
    """Hand appears → disappears (empty update) within TTL → reappears at same
    box → receives the SAME identity (IoU re-acquire path)."""
    clock = [0.0]
    tracker = _make_tracker(ttl=5.0, _now=lambda: clock[0])

    box = (0.1, 0.1, 0.5, 0.5)
    hands = [_hand(box, handedness="Right")]

    result1 = tracker.update(hands, _frame())
    first_id = result1[0].identity

    # Disappear — within TTL
    clock[0] = 1.0
    tracker.update([], _frame())

    # Reappear at same box — should re-acquire same ordinal
    clock[0] = 2.0
    result3 = tracker.update(hands, _frame())
    assert len(result3) == 1
    assert result3[0].identity == first_id


def test_new_id_after_ttl_expiry():
    """Hand appears → disappears → TTL expires → reappears → gets NEW identity.

    After TTL expiry the pool entry is evicted; the re-appearing hand is treated
    as a new detection and gets ordinal 1 again (id_cap=1 to force the wrap).
    """
    clock = [0.0]
    # id_cap=1 so there's only one slot; after expiry, ordinal wraps to 1
    tracker = _make_tracker(ttl=1.0, id_cap=1, _now=lambda: clock[0])

    box = (0.1, 0.1, 0.5, 0.5)
    hands = [_hand(box, handedness="Right")]

    result1 = tracker.update(hands, _frame())
    assert result1[0].identity == "RIGHT HAND 1"

    # Disappear and let TTL expire
    clock[0] = 0.5
    tracker.update([], _frame())
    clock[0] = 2.0  # well past ttl=1.0
    tracker.update([], _frame())  # trigger expiry

    # Reappear — pool is empty, new detection gets ordinal 1 again
    clock[0] = 2.5
    result2 = tracker.update(hands, _frame())
    assert len(result2) == 1
    # Identity is still "RIGHT HAND 1" because wrap resets to 1
    assert result2[0].identity == "RIGHT HAND 1"


# ---------------------------------------------------------------------------
# Object identity and reset
# ---------------------------------------------------------------------------

def test_identity_field_is_set():
    """Returned Hand objects have .identity set (not None) and are NEW objects
    (not the same object as the input — Pitfall 4)."""
    clock = [0.0]
    tracker = _make_tracker(_now=lambda: clock[0])
    orig = _hand((0.1, 0.1, 0.5, 0.5), handedness="Right")
    result = tracker.update([orig], _frame())
    assert len(result) == 1
    assert result[0].identity is not None
    assert result[0] is not orig  # new object, not mutation


def test_reset_clears_state():
    """reset() clears all state; next hand gets ordinal 1."""
    clock = [0.0]
    tracker = _make_tracker(_now=lambda: clock[0])
    hands = [_hand((0.0, 0.0, 0.3, 0.3), handedness="Right")]

    tracker.update(hands, _frame())
    tracker.reset()

    clock[0] = 1.0
    result = tracker.update(hands, _frame())
    assert len(result) == 1
    assert result[0].identity == "RIGHT HAND 1"


# ---------------------------------------------------------------------------
# HI-03: pool re-acquire must carry the EXACT matched hand, not "first same-handed"
# ---------------------------------------------------------------------------

def _patterned_frame(h=480, w=640):
    """A frame with a strong horizontal gradient so the left-box crop and the
    right-box crop have DISTINCT descriptors (the re-acquire cosine match needs
    appearance signal — a flat zero frame makes both descriptors identical)."""
    f = np.zeros((h, w, 3), dtype=np.uint8)
    ramp = np.linspace(0, 255, w, dtype=np.uint8)
    f[:, :, 0] = ramp[None, :]
    f[:, :, 1] = ramp[None, :]
    f[:, :, 2] = ramp[None, :]
    return f


def test_active_track_result_binds_exact_detection_on_shared_box():
    """HI-03 regression: when two same-handed hands report the SAME box on a frame,
    the old result-builder matched each track by `h.box == t["box"]`, which returns
    the FIRST hand with that box for BOTH tracks — so both identities copied the first
    detection's landmarks (wrong-hand binding). The det_idx binding carries each
    track's EXACT detection.

    Two RIGHT hands sharing one box but with DISTINCT tagged landmarks: each of the
    two identities must end up with a DIFFERENT detection's landmarks, not the same
    first-hand copy.
    """
    from ai_pi_cam.detect.labels import Hand

    clock = [0.0]
    tracker = _make_tracker(ttl=5.0, id_cap=2, _now=lambda: clock[0])
    frame = _patterned_frame()

    box = (0.30, 0.30, 0.60, 0.60)  # identical box reported by both hands

    def _h(tag):
        return Hand(landmarks=[(tag, tag)] * 21, box=box, score=0.9, handedness="Right")

    out = tracker.update([_h(0.1), _h(0.9)], frame)
    assert len(out) == 2, f"two same-handed hands -> 2 identities, got {len(out)}"

    tags = sorted(r.landmarks[0][0] for r in out)
    assert tags == pytest.approx([0.1, 0.9]), (
        f"HI-03: tracks did not bind to distinct detections — got tags {tags} "
        "(both bound to the first hand's landmarks => wrong-hand binding)"
    )


def test_pool_reacquire_binds_correct_hand_among_two_same_handed():
    """HI-03: two RIGHT hands at distinct positions are tracked, both drop to the
    pool, then both reappear. Each track must re-acquire and the result must carry
    its OWN detection's landmarks (end-to-end re-acquire correctness)."""
    from ai_pi_cam.detect.labels import Hand

    clock = [0.0]
    tracker = _make_tracker(ttl=5.0, id_cap=2, _now=lambda: clock[0])
    frame = _patterned_frame()

    left_box = (0.05, 0.40, 0.25, 0.70)    # dark end of the ramp
    right_box = (0.75, 0.40, 0.95, 0.70)   # bright end of the ramp

    def _h(box, tag):
        return Hand(landmarks=[(tag, tag)] * 21, box=box, score=0.9, handedness="Right")

    out1 = tracker.update([_h(left_box, 0.1), _h(right_box, 0.9)], frame)
    assert len(out1) == 2

    clock[0] = 0.1
    tracker.update([], frame)               # both -> pool

    clock[0] = 0.2
    out3 = tracker.update([_h(left_box, 0.1), _h(right_box, 0.9)], frame)
    assert len(out3) == 2, f"both hands must re-acquire, got {len(out3)}"

    for r in out3:
        bx = tuple(round(v, 3) for v in r.box)
        if bx == tuple(round(v, 3) for v in left_box):
            assert r.landmarks[0][0] == pytest.approx(0.1), (
                "HI-03: left-box track bound to the wrong detection's landmarks"
            )
        elif bx == tuple(round(v, 3) for v in right_box):
            assert r.landmarks[0][0] == pytest.approx(0.9), (
                "HI-03: right-box track bound to the wrong detection's landmarks"
            )
        else:
            raise AssertionError(f"unexpected re-acquired box {bx}")
