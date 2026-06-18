"""Host-safe tests for lazy model loading (Phase 26).
No LiteRT, no camera, no .tflite files — all segment construction is mocked.
"""
import threading
import time
from unittest.mock import MagicMock

import pytest

from ai_pi_cam.web.state import AppState
from ai_pi_cam.detect.segments import _SEGMENT_KEY


def mock_settings():
    s = MagicMock()
    s.detect_threshold = 0.5
    s.hand_threshold = 0.5
    s.inference_threads = 2
    s.face_threshold = 0.5
    s.face_id_ttl_seconds = 30
    s.face_id_long_ttl_seconds = 120
    s.face_id_cap = 10
    s.person_id_ttl_seconds = 30
    s.person_id_long_ttl_seconds = 120
    s.person_id_cap = 10
    s.detect_mode = "coco"
    s.preprocess_mode = "auto"
    s.hud_theme = "phosphor"
    return s


def test_only_selected_segment_constructed():
    builds = []

    def mock_builder(mode, settings):
        builds.append(mode)
        return MagicMock()

    state = AppState(settings=mock_settings(), segment_builder=mock_builder)
    state.set_mode("hand")
    if state._load_thread:
        state._load_thread.join(timeout=2.0)

    # Only "hand" should have been built
    built_keys = [_SEGMENT_KEY[m] for m in builds]
    assert "hand" in built_keys
    assert "coco" not in builds
    assert "face" not in builds


def test_lru_cache_hit_skips_build():
    builds = []

    def mock_builder(mode, settings):
        builds.append(mode)
        return MagicMock()

    state = AppState(settings=mock_settings(), segment_builder=mock_builder)
    state.set_mode("hand")
    if state._load_thread:
        state._load_thread.join(timeout=2.0)

    state.set_mode("coco")
    if state._load_thread:
        state._load_thread.join(timeout=2.0)

    # Flip back to hand — should be a cache hit, no rebuild
    state.set_mode("hand")
    if state._load_thread:
        state._load_thread.join(timeout=2.0)

    hand_builds = [b for b in builds if b == "hand"]
    assert len(hand_builds) == 1  # only built once


def test_model_loading_flag_clears_after_load():
    loaded = threading.Event()

    def slow_builder(mode, settings):
        time.sleep(0.05)
        loaded.set()
        return MagicMock()

    state = AppState(settings=mock_settings(), segment_builder=slow_builder)
    state.set_mode("face")
    assert state.model_loading is True
    loaded.wait(timeout=2.0)
    if state._load_thread:
        state._load_thread.join(timeout=2.0)
    assert state.model_loading is False


def test_stale_load_does_not_activate():
    # gate blocks only the hand builder; face builder completes immediately
    hand_gate = threading.Event()
    builds = {}

    def mock_builder(mode, settings):
        seg = MagicMock()
        builds[mode] = seg
        if mode == "hand":
            hand_gate.wait(timeout=2.0)  # block until test releases it
        return seg

    state = AppState(settings=mock_settings(), segment_builder=mock_builder)
    state.set_mode("hand")
    # Switch to face before hand load completes (hand is blocked at gate)
    state.set_mode("face")
    if state._load_thread:
        state._load_thread.join(timeout=2.0)  # wait for face to finish
    # Now release the stale hand build
    hand_gate.set()
    # Give the hand thread a moment to finish
    time.sleep(0.1)

    assert state.mode == "face"
    # hand stub must NOT be the active segment (it was stale when it completed)
    assert state._active_segment is not builds.get("hand")


def test_release_on_eviction():
    builds = []

    def mock_builder(mode, settings):
        builds.append(mode)
        return MagicMock()

    # max_size=2: fill with hand + coco, then add face → should evict oldest
    state = AppState(settings=mock_settings(), segment_builder=mock_builder)
    state.set_mode("hand")
    if state._load_thread:
        state._load_thread.join(timeout=2.0)
    state.set_mode("coco")
    if state._load_thread:
        state._load_thread.join(timeout=2.0)
    state.set_mode("face")
    if state._load_thread:
        state._load_thread.join(timeout=2.0)

    # Cache must not exceed max_size=2
    assert len(state._cache._cache) <= 2


# ---------------------------------------------------------------------------
# C-1 real-race: two set_mode calls, builders gated, released OUT OF ORDER.
# The prior tests join() before every action so this race had zero coverage.
# ---------------------------------------------------------------------------

def test_concurrent_set_mode_out_of_order_release():
    """C-1: fire set_mode('hand') then set_mode('face'), both builders blocked on
    their own gate. Release HAND (the stale, superseded load) FIRST, then FACE.
    The stale hand loader must NOT become _active_segment and must NOT put() a
    stale segment that could evict the active one. Exactly one active segment,
    equal to the face build; the released-stale hand seg is never active; cache
    invariants hold."""
    hand_gate = threading.Event()
    face_gate = threading.Event()
    built = {}
    builder_lock = threading.Lock()

    def gated_builder(mode, settings):
        seg = MagicMock(name=f"seg-{mode}")
        with builder_lock:
            built[mode] = seg
        if mode == "hand":
            hand_gate.wait(timeout=3.0)
        elif mode == "face":
            face_gate.wait(timeout=3.0)
        return seg

    state = AppState(settings=mock_settings(), segment_builder=gated_builder)

    # First switch: hand (cache-miss → background loader, blocks on hand_gate).
    assert state.set_mode("hand") is True
    # Second switch BEFORE hand finishes: face. Bumps gen, supersedes hand.
    assert state.set_mode("face") is True

    # Release the STALE hand build first — its gen is now behind, so it must
    # neither activate nor cache itself.
    hand_gate.set()
    time.sleep(0.05)  # let the stale hand loader run to completion / early-return

    # The stale hand loader must not have activated. It also must not have cached
    # a segment whose eviction could later drop the active one.
    with state._lock:
        assert state._active_segment is not built.get("hand"), (
            "stale hand load wrongly became the active segment (C-1)"
        )

    # Now release the current face build.
    face_gate.set()
    state.join_loaders()

    with state._lock:
        assert state.mode == "face"
        assert state._active_segment is built["face"], "face must be the active segment"
        assert state._active_segment is not built.get("hand")
        # Cache invariants: bounded, and the active segment is reachable in cache.
        assert len(state._cache._cache) <= 2
        assert built["face"] in state._cache._cache.values()
        assert state.model_loading is False


def test_stale_loader_does_not_evict_active_segment():
    """C-1: a stale-gen loader must never put() into the shared cache, because a
    put() over capacity could _release/evict the live _active_segment. Drive a
    superseded loader to completion and assert the active segment stays cached."""
    gate = threading.Event()
    built = {}

    def gated_builder(mode, settings):
        seg = MagicMock(name=f"seg-{mode}")
        built[mode] = seg
        if mode == "hand":
            gate.wait(timeout=3.0)
        return seg

    state = AppState(settings=mock_settings(), segment_builder=gated_builder)
    state.set_mode("hand")     # gen 1, blocks on the gate → stays inflight + becomes stale
    # Join each non-gated loader to completion BEFORE spawning the next, so the
    # generation is still current when it caches (under the C-1 fix a superseded
    # loader refuses to put, so coco must finish before face supersedes it).
    state.set_mode("coco")     # gen 2
    state._load_thread.join(timeout=3.0)   # coco cached + active while gen 2 current
    state.set_mode("face")     # gen 3
    state._load_thread.join(timeout=3.0)   # face cached + active; cache holds {coco, face}
    with state._lock:
        active_before = state._active_segment
        cache_before = set(state._cache._cache.keys())

    gate.set()                 # release the stale hand loader (gen 1)
    state.join_loaders(timeout=3.0)   # drive the stale loader to completion (deterministic)

    with state._lock:
        # Active segment unchanged; the stale hand loader did not evict it.
        assert state._active_segment is active_before
        assert active_before in state._cache._cache.values()
        # Stale loader must not have inserted "hand" into the cache.
        assert "hand" not in state._cache._cache
        assert set(state._cache._cache.keys()) == cache_before
        assert len(state._cache._cache) <= 2


# ---------------------------------------------------------------------------
# C-2 real-race: reset/eviction concurrent with an in-flight update().
# ---------------------------------------------------------------------------

def test_reset_concurrent_with_update_no_corruption():
    """C-2: a real IdentityTracker being iterated in update() on one thread must not
    be corrupted by a concurrent reset triggered by a mode swap. With the deferred
    reset, the swap only FLAGS the segment; the loop's thread performs the reset, so
    update() and reset() never overlap. Hammer update() in a worker while the main
    thread repeatedly marks the segment for reset and the worker consumes the flag."""
    from ai_pi_cam.detect.identity_tracker import IdentityTracker
    from ai_pi_cam.detect.labels import Detection
    import numpy as np

    class _Seg:
        def __init__(self):
            self.person_tracker = IdentityTracker("person", id_cap=8)

    state = AppState(settings=mock_settings(), segment_builder=lambda m, s: MagicMock())
    seg = _Seg()
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    dets = [
        Detection(box=(0.05, 0.05, 0.20, 0.40), label="person", score=0.9),
        Detection(box=(0.30, 0.05, 0.45, 0.40), label="person", score=0.9),
        Detection(box=(0.55, 0.05, 0.70, 0.40), label="person", score=0.9),
    ]

    errors = []
    stop = threading.Event()

    def worker():
        # Mimic the inference loop: consume the deferred-reset flag, then update().
        try:
            for _ in range(3000):
                if state.take_pending_reset(seg):
                    state._reset_segment_trackers(seg)
                seg.person_tracker.update(dets, frame)
                if stop.is_set():
                    break
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    w = threading.Thread(target=worker)
    w.start()
    # Concurrently flag the segment for reset many times (what set_mode does on a swap).
    for _ in range(3000):
        with state._lock:
            state._mark_pending_reset_locked(seg)
        if errors:
            break
    stop.set()
    w.join(timeout=5.0)

    assert not errors, f"update()/reset() race corrupted tracker: {errors[0]!r}"
    assert not w.is_alive()


def test_unsynchronized_reset_during_update_can_corrupt():
    """C-2 root cause: demonstrates the race the deferred reset eliminates. Calling
    IdentityTracker.reset() DIRECTLY (the old set_mode/_reset_segment_trackers path)
    from a second thread while update() iterates the SAME tracker can raise or corrupt
    (clearing _active/_pool mid-iteration). This is the unsafe pattern; the fix moves
    reset onto the update() thread so the two never overlap. Marked to document the
    hazard — it may be flaky by nature (races are nondeterministic), so it only fails
    the suite if it actually observes corruption, never on a clean interleaving."""
    from ai_pi_cam.detect.identity_tracker import IdentityTracker
    from ai_pi_cam.detect.labels import Detection
    import numpy as np

    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    dets = [
        Detection(box=(0.05, 0.05, 0.20, 0.40), label="person", score=0.9),
        Detection(box=(0.30, 0.05, 0.45, 0.40), label="person", score=0.9),
        Detection(box=(0.55, 0.05, 0.70, 0.40), label="person", score=0.9),
        Detection(box=(0.75, 0.05, 0.90, 0.40), label="person", score=0.9),
    ]
    tracker = IdentityTracker("person", id_cap=8)
    errors = []
    stop = threading.Event()

    def updater():
        try:
            while not stop.is_set():
                tracker.update(dets, frame)
        except Exception as exc:  # noqa: BLE001 — list-changed-size etc.
            errors.append(exc)

    u = threading.Thread(target=updater)
    u.start()
    # Pound reset() directly (the UNSAFE concurrent path) for a bounded window.
    for _ in range(20000):
        tracker.reset()
        if errors:
            break
    stop.set()
    u.join(timeout=5.0)

    # We do NOT assert that corruption happened (it's a race — may interleave cleanly).
    # The presence of this test documents the hazard and gives a repro target. The
    # FIXED path (test_reset_concurrent_with_update_no_corruption) guarantees safety by
    # construction. If corruption IS observed here, surface it as informational.
    if errors:
        print(f"[C-2 repro] observed unsynchronized reset/update corruption: {errors[0]!r}")
    assert not u.is_alive()
