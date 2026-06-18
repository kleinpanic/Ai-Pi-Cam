"""
FaceTracker — thin re-export of IdentityTracker for backward compatibility.

All 9 Phase-15 FaceTracker tests import from this module; this re-export
preserves their constructor signature (ttl_seconds, id_cap, ...) unchanged.

Non-biometric guarantee: all state is in IdentityTracker (in-memory only,
no disk writes, 16x16 pixel-patch descriptor).
# @kp-verified: 2026-06-17 — phase 15 — non-biometric guarantee preserved via
#   IdentityTracker re-export; all 9 Phase-15 tests pass; no disk write, no
#   biometric claim.
"""
from .identity_tracker import IdentityTracker


def FaceTracker(
    ttl_seconds=30.0,
    id_cap=8,
    iou_threshold=0.25,
    desc_similarity=0.75,
    desc_size=16,
    _now=None,
):
    """Construct an IdentityTracker for the 'face' segment.

    Preserves the exact FaceTracker constructor signature so existing callers
    and tests need no modification.
    """
    return IdentityTracker(
        segment="face",
        active_ttl_seconds=ttl_seconds,
        long_session_ttl_seconds=ttl_seconds,
        id_cap=id_cap,
        iou_threshold=iou_threshold,
        desc_similarity=desc_similarity,
        desc_size=desc_size,
        _now=_now,
    )
