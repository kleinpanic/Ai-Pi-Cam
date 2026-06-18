"""
FSM tests for EventDetector — all use an injected fake clock; zero real sleeps.
RED phase: import will fail (detector.py not yet written).
"""
import pytest

from ai_pi_cam.events.detector import EventDetector
from ai_pi_cam.detect.labels import Detection
from ai_pi_cam.config.settings import Settings


def _det(label="person", score=0.9):
    return Detection(box=(0, 0, 10, 10), label=label, score=score)


def _make(min_frames=3, cooldown=30.0, classes=()):
    s = Settings(event_min_frames=min_frames, event_cooldown_seconds=cooldown, detect_classes=classes)
    return s


# ---------------------------------------------------------------------------
# 1. N-1 frames never fires
# ---------------------------------------------------------------------------
def test_no_fire_before_min_frames():
    t = 0.0
    ed = EventDetector(_make(min_frames=3), clock=lambda: t)
    for _ in range(2):  # N-1 = 2
        assert ed.update([_det()]) is False


# ---------------------------------------------------------------------------
# 2. Exactly N consecutive frames fires on the Nth call
# ---------------------------------------------------------------------------
def test_debounce_requires_n_consecutive():
    t = 0.0
    ed = EventDetector(_make(min_frames=3), clock=lambda: t)
    assert ed.update([_det()]) is False
    assert ed.update([_det()]) is False
    assert ed.update([_det()]) is True   # Nth frame → fires


# ---------------------------------------------------------------------------
# 3. A gap (empty frame) resets the counter; second burst fires on its own Nth
# ---------------------------------------------------------------------------
def test_nonconsecutive_resets_counter():
    t = 0.0
    ed = EventDetector(_make(min_frames=3), clock=lambda: t)
    # N-1 qualifying frames
    assert ed.update([_det()]) is False
    assert ed.update([_det()]) is False
    # gap
    assert ed.update([]) is False
    # fresh N-frame burst — fires on frame 3 of this burst
    assert ed.update([_det()]) is False
    assert ed.update([_det()]) is False
    assert ed.update([_det()]) is True


# ---------------------------------------------------------------------------
# 4. After firing, cooldown suppresses re-fire even with continuous detections
# ---------------------------------------------------------------------------
def test_cooldown_suppresses_refire():
    t = 0.0
    ed = EventDetector(_make(min_frames=3, cooldown=30.0), clock=lambda: t)
    # fire once
    ed.update([_det()])
    ed.update([_det()])
    assert ed.update([_det()]) is True
    # still inside cooldown window — must NOT re-fire
    t = 15.0
    assert ed.update([_det()]) is False
    assert ed.update([_det()]) is False


# ---------------------------------------------------------------------------
# 5. Sustained detection across many frames fires exactly once per cooldown window
# ---------------------------------------------------------------------------
def test_no_flood_under_sustained_detection():
    cooldown = 30.0
    min_f = 3
    ticks = 300        # 10 full cooldown windows
    # Each "tick" advances time by 1 second and calls update with detections.
    # Expected: 1 event fires at tick (min_f-1)=2, then once more per cooldown window.
    # Windows: [0, 30), [30, 60), ... → floor(ticks / cooldown) windows = 10
    # But the first event fires at tick 2 (t=2), then next allowed at t=2+30=32, etc.
    # Counting: t=2 (fire), t=32 (fire), t=62, t=92, t=122, t=152, t=182, t=212, t=242, t=272 → 10 fires
    t = 0.0
    clock_holder = [t]

    def fake_clock():
        return clock_holder[0]

    ed = EventDetector(_make(min_frames=min_f, cooldown=cooldown), clock=fake_clock)
    total_fires = 0
    for i in range(ticks):
        clock_holder[0] = float(i)
        if ed.update([_det()]):
            total_fires += 1

    # Exact count: first fire at tick 2, then every 30 ticks after → ticks 32,62,...
    # Number of fires = 1 + floor((ticks - min_f) / cooldown)
    import math
    expected = 1 + math.floor((ticks - min_f) / cooldown)
    assert total_fires == expected, f"got {total_fires}, expected {expected}"


# ---------------------------------------------------------------------------
# 6. After cooldown expires FSM returns to IDLE and a fresh burst fires a second event
# ---------------------------------------------------------------------------
def test_cooldown_expires_and_refires():
    t = 0.0
    clock_holder = [t]

    def fake_clock():
        return clock_holder[0]

    ed = EventDetector(_make(min_frames=3, cooldown=30.0), clock=fake_clock)
    # Fire first event
    ed.update([_det()])
    ed.update([_det()])
    assert ed.update([_det()]) is True

    # Advance past cooldown
    clock_holder[0] = 31.0

    # Fresh N-frame burst must fire a second event
    assert ed.update([_det()]) is False
    assert ed.update([_det()]) is False
    assert ed.update([_det()]) is True


# ---------------------------------------------------------------------------
# 7. Empty detections never fire
# ---------------------------------------------------------------------------
def test_empty_detections_do_not_fire():
    t = 0.0
    ed = EventDetector(_make(min_frames=3), clock=lambda: t)
    for _ in range(100):
        assert ed.update([]) is False


# ---------------------------------------------------------------------------
# 8. Class filter: wrong label ignored; correct label fires after N frames
# ---------------------------------------------------------------------------
def test_class_filter_respected():
    t = 0.0
    ed = EventDetector(_make(min_frames=3, classes=("person",)), clock=lambda: t)
    # "car" frames — should never fire
    for _ in range(10):
        assert ed.update([_det(label="car")]) is False
    # Now send "person" frames — fires after N=3
    assert ed.update([_det(label="person")]) is False
    assert ed.update([_det(label="person")]) is False
    assert ed.update([_det(label="person")]) is True


# ---------------------------------------------------------------------------
# 9. BL-01 regression: tracker-relabeled IDs ("person-1") must NOT block events
#    when detect_classes=("person",). The fix in app.py passes raw pre-tracker
#    detections to EventDetector; this test confirms the contract holds.
# ---------------------------------------------------------------------------
def test_class_filter_rejects_tracker_relabeled_ids():
    """BL-01: 'person-1' (tracker label) does NOT satisfy detect_classes=('person',).
    app.py must pass raw labels; this test documents what breaks if it passes tracker output."""
    t = 0.0
    ed = EventDetector(_make(min_frames=3, classes=("person",)), clock=lambda: t)
    # Simulate tracker-relabeled output — should NOT fire
    for _ in range(10):
        assert ed.update([_det(label="person-1")]) is False, (
            "Tracker-relabeled 'person-1' must not satisfy detect_classes=('person',); "
            "app.py must pass raw pre-tracker detections to EventDetector (BL-01)"
        )


def test_class_filter_raw_person_fires_after_n_frames():
    """BL-01 companion: raw 'person' label fires after N frames with detect_classes=('person',)."""
    t = 0.0
    ed = EventDetector(_make(min_frames=3, classes=("person",)), clock=lambda: t)
    assert ed.update([_det(label="person")]) is False
    assert ed.update([_det(label="person")]) is False
    assert ed.update([_det(label="person")]) is True, (
        "Raw 'person' detection must fire event after min_frames with detect_classes=('person',)"
    )
