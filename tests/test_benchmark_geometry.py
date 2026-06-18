"""
Unit tests for the pose-invariant hand geometry metric.

Tests the `_hand_geometry_ok` function in benchmark_accuracy.py using the
MCP-closer-than-PIP metric (MCP joint must be closer to wrist than its PIP joint).
This is pose-invariant: true for open, closed, and partial-extension poses.

Pure-numpy, no cv2, no model, no network.
"""
import sys
import os

import pytest


def _hand_geometry_ok(landmarks):
    """Import and call the function under test."""
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'scripts'))
    import benchmark_accuracy
    return benchmark_accuracy._hand_geometry_ok(landmarks)


def _make_landmarks(wrist, mcps, pips, tips=None):
    """Build a 21-point landmark list.

    wrist : (x,y) at index 0
    mcps  : dict mapping MCP index → (x,y)
    pips  : dict mapping PIP index → (x,y)
    tips  : dict mapping tip index → (x,y) (optional, defaults to wrist pos)
    """
    pts = [wrist] * 21
    for idx, pt in mcps.items():
        pts[idx] = pt
    for idx, pt in pips.items():
        pts[idx] = pt
    if tips:
        for idx, pt in tips.items():
            pts[idx] = pt
    return pts


def _dist(a, b):
    import math
    return math.sqrt((a[0]-b[0])**2 + (a[1]-b[1])**2)


# MCP indices: 1(thumb),5(index),9(middle),13(ring),17(pinky)
# PIP indices: 2(thumb),6(index),10(middle),14(ring),18(pinky)

WRIST = (0.5, 0.9)


def test_geometry_ok_fist():
    """Fist: all fingers curled — fingertips closer to wrist than MCPs.
    MCPs are closer to wrist than PIPs (invariant holds on all 5 pairs).
    Metric must return True even though tips are curled inward.
    """
    # MCP at distance ~0.1 from wrist, PIP at ~0.2
    mcps = {1: (0.45, 0.80), 5: (0.40, 0.80), 9: (0.50, 0.80), 13: (0.57, 0.80), 17: (0.62, 0.80)}
    pips = {2: (0.43, 0.70), 6: (0.38, 0.70), 10: (0.50, 0.70), 14: (0.58, 0.70), 18: (0.63, 0.70)}
    # Tips curl back — closer to wrist than MCPs (simulating closed fist)
    tips = {4: (0.46, 0.85), 8: (0.41, 0.85), 12: (0.51, 0.85), 16: (0.56, 0.85), 20: (0.61, 0.85)}
    lms = _make_landmarks(WRIST, mcps, pips, tips)

    # Verify the MCP-closer-than-PIP invariant holds in our fixture
    for mcp_i, pip_i in [(1,2),(5,6),(9,10),(13,14),(17,18)]:
        assert _dist(lms[mcp_i], WRIST) < _dist(lms[pip_i], WRIST), \
            f"Fixture error: MCP[{mcp_i}] not closer than PIP[{pip_i}]"

    assert _hand_geometry_ok(lms) is True


def test_geometry_ok_pointing_up():
    """Pointing up: index extended, 4 others curled.
    MCPs still closer to wrist than PIPs on all 5 pairs.
    The old tip>knuckle metric would fail this (only 1 tip extends past its knuckle).
    """
    mcps = {1: (0.45, 0.80), 5: (0.40, 0.80), 9: (0.50, 0.80), 13: (0.57, 0.80), 17: (0.62, 0.80)}
    pips = {2: (0.43, 0.70), 6: (0.38, 0.68), 10: (0.50, 0.70), 14: (0.58, 0.70), 18: (0.63, 0.70)}
    # Index tip is extended far up; other tips curl back
    tips = {4: (0.46, 0.85), 8: (0.38, 0.50), 12: (0.51, 0.85), 16: (0.56, 0.85), 20: (0.61, 0.85)}
    lms = _make_landmarks(WRIST, mcps, pips, tips)

    for mcp_i, pip_i in [(1,2),(5,6),(9,10),(13,14),(17,18)]:
        assert _dist(lms[mcp_i], WRIST) < _dist(lms[pip_i], WRIST), \
            f"Fixture error: MCP[{mcp_i}] not closer than PIP[{pip_i}]"

    assert _hand_geometry_ok(lms) is True


def test_geometry_ok_thumb_up():
    """Thumb up: thumb extended, 4 fingers curled.
    MCPs closer to wrist than PIPs on all 5 pairs.
    """
    mcps = {1: (0.45, 0.80), 5: (0.40, 0.80), 9: (0.50, 0.80), 13: (0.57, 0.80), 17: (0.62, 0.80)}
    pips = {2: (0.44, 0.68), 6: (0.38, 0.70), 10: (0.50, 0.70), 14: (0.58, 0.70), 18: (0.63, 0.70)}
    # Thumb tip extends upward; other tips curl back
    tips = {4: (0.43, 0.55), 8: (0.41, 0.85), 12: (0.51, 0.85), 16: (0.56, 0.85), 20: (0.61, 0.85)}
    lms = _make_landmarks(WRIST, mcps, pips, tips)

    for mcp_i, pip_i in [(1,2),(5,6),(9,10),(13,14),(17,18)]:
        assert _dist(lms[mcp_i], WRIST) < _dist(lms[pip_i], WRIST), \
            f"Fixture error: MCP[{mcp_i}] not closer than PIP[{pip_i}]"

    assert _hand_geometry_ok(lms) is True


def test_geometry_ok_victory():
    """Victory (V): index + middle extended, ring + pinky curled.
    MCPs closer to wrist than PIPs on all 5 pairs.
    """
    mcps = {1: (0.45, 0.80), 5: (0.40, 0.80), 9: (0.50, 0.80), 13: (0.57, 0.80), 17: (0.62, 0.80)}
    pips = {2: (0.43, 0.70), 6: (0.38, 0.68), 10: (0.50, 0.68), 14: (0.58, 0.70), 18: (0.63, 0.70)}
    # Index + middle extend; ring + pinky curl; thumb curls
    tips = {4: (0.46, 0.85), 8: (0.38, 0.50), 12: (0.50, 0.50), 16: (0.56, 0.85), 20: (0.61, 0.85)}
    lms = _make_landmarks(WRIST, mcps, pips, tips)

    for mcp_i, pip_i in [(1,2),(5,6),(9,10),(13,14),(17,18)]:
        assert _dist(lms[mcp_i], WRIST) < _dist(lms[pip_i], WRIST), \
            f"Fixture error: MCP[{mcp_i}] not closer than PIP[{pip_i}]"

    assert _hand_geometry_ok(lms) is True


def _benchmark_module():
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'scripts'))
    import benchmark_accuracy
    return benchmark_accuracy


def test_animal_negative_set_is_nonempty_and_excludes_animals():
    """WR-01: the animal false-positive negative set must actually contain images
    (the old `p and o is None` predicate matched nothing -> metric was 0/0).

    Re-derive the predicate from the benchmark's DATASET + COCO_ANIMAL_CLASSES:
    negatives are images whose labeled object is non-None and not an animal.
    """
    bench = _benchmark_module()
    from ai_pi_cam.detect.detector import COCO_ANIMAL_CLASSES

    animal_neg = [
        (n, o) for (n, u, h, p, o) in bench.DATASET
        if o is not None and o not in COCO_ANIMAL_CLASSES
    ]
    assert len(animal_neg) >= 1, "animal-FP negative set must not be empty (0/0 measures nothing)"
    for _, o in animal_neg:
        assert o not in COCO_ANIMAL_CLASSES, f"negative set leaked an animal label: {o}"
    # grace_hopper.jpg (person) is the canonical non-animal negative in the dataset.
    assert any(o == "person" for _, o in animal_neg), "expected the person image as an animal-negative"

    # The OLD broken predicate (p and o is None) must be empty — proves the bug.
    old_predicate = [n for (n, u, h, p, o) in bench.DATASET if p and o is None]
    assert old_predicate == [], "old predicate should match nothing (that was the bug)"


def test_geometry_bad_phantom():
    """Phantom / impossible anatomy: MCP joints are FARTHER from wrist than PIPs
    on 3+ fingers (inverted skeleton — not a real hand). Metric must return False.
    """
    # PIPs closer to wrist than MCPs (inverted: PIP at 0.08, MCP at 0.18)
    mcps = {1: (0.38, 0.72), 5: (0.33, 0.72), 9: (0.50, 0.72), 13: (0.58, 0.72), 17: (0.64, 0.72)}
    pips = {2: (0.44, 0.82), 6: (0.42, 0.82), 10: (0.50, 0.82), 14: (0.56, 0.82), 18: (0.60, 0.82)}
    lms = _make_landmarks(WRIST, mcps, pips)

    # Verify the fixture inverts the invariant on 4+ pairs
    inverted = sum(
        1 for mcp_i, pip_i in [(1,2),(5,6),(9,10),(13,14),(17,18)]
        if _dist(lms[mcp_i], WRIST) >= _dist(lms[pip_i], WRIST)
    )
    assert inverted >= 4, f"Fixture error: only {inverted} pairs inverted, need >=4"

    assert _hand_geometry_ok(lms) is False
