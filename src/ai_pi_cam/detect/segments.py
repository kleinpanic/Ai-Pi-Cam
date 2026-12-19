"""Segment dataclasses + LRU ModelCache + _build_segment factory.

Designed to be importable on the host without LiteRT: all heavy imports are
deferred inside _build_segment() so the module-level import is pure stdlib.
ModelCache has no lock — all callers must hold AppState._lock before put/get/evict
(see RESEARCH.md Pitfall 5: prevents double-eviction race between background loader
and set_mode cache-hit paths).
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # type-only; keeps the module importable without LiteRT
    from .detector import Detector
    from .face_detector import FaceDetector
    from .hand_pipeline import HandPipeline
    from .hand_tracker import HandTracker
    from .identity_tracker import IdentityTracker


@dataclass
class CocoSegment:
    detector: "Detector"
    person_tracker: "IdentityTracker"


@dataclass
class HandSegment:
    pipeline: "HandPipeline"
    tracker: "HandTracker"


@dataclass
class FaceSegment:
    detector: "FaceDetector"
    tracker: "IdentityTracker"


# coco/people/animal all share the same Detector + IdentityTracker instance;
# switching within that family is instant with no rebuild.
_SEGMENT_KEY = {
    "coco": "coco",
    "people": "coco",
    "animal": "coco",
    "hand": "hand",
    "face": "face",
}


def _release(seg):
    # C-2: drop the synchronous gc.collect() — it forced a stop-the-world collection
    # that could land in the middle of a detector invoke() on the inference thread.
    # CPython refcounting reclaims the evicted segment as soon as the last reference
    # (the cache slot, now popped) goes away; no manual collection is needed.
    del seg


class ModelCache:
    """OrderedDict-based LRU cache for segment objects.

    NOT thread-safe on its own. All callers must hold AppState._lock before
    invoking put/get/evict (see RESEARCH.md Pitfall 5).
    """

    def __init__(self, max_size=2):
        self._cache = OrderedDict()
        self._max = max_size

    def get(self, key):
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        return None

    def put(self, key, segment):
        if key in self._cache:
            self._cache.move_to_end(key)
            self._cache[key] = segment
            return
        self._cache[key] = segment
        if len(self._cache) > self._max:
            _, evicted = self._cache.popitem(last=False)
            _release(evicted)

    def evict(self, key):
        seg = self._cache.pop(key, None)
        if seg is not None:
            _release(seg)


def _build_segment(mode, settings):
    """Factory: construct and return the segment for the given mode.

    All heavy imports are deferred here so segments.py is importable without LiteRT.
    """
    # Deferred imports — not at module top so the file stays host-importable
    from .detector import Detector  # noqa: PLC0415
    from .identity_tracker import IdentityTracker  # noqa: PLC0415
    from .hand_pipeline import HandPipeline  # noqa: PLC0415
    from .hand_tracker import HandTracker  # noqa: PLC0415
    from .face_detector import FaceDetector  # noqa: PLC0415

    if mode in ("coco", "people", "animal"):
        d = Detector(
            settings.model_path, settings.labels_path,
            threshold=settings.detect_threshold,
            classes=settings.detect_classes,
            num_threads=settings.inference_threads,
        )
        pt = IdentityTracker(
            segment="person",
            active_ttl_seconds=settings.person_id_ttl_seconds,
            long_session_ttl_seconds=settings.person_id_long_ttl_seconds,
            id_cap=settings.person_id_cap,
        )
        return CocoSegment(detector=d, person_tracker=pt)

    if mode == "hand":
        p = HandPipeline(
            settings.hand_model_path, settings.hand_landmark_path,
            hand_threshold=settings.hand_threshold,
            presence_threshold=settings.hand_presence_threshold,
            max_hands=4,
            num_threads=settings.inference_threads,
        )
        ht = HandTracker(ttl_seconds=5.0, id_cap=2)
        return HandSegment(pipeline=p, tracker=ht)

    if mode == "face":
        fd = FaceDetector(
            settings.face_model_path,
            threshold=settings.face_threshold,
            num_threads=settings.inference_threads,
        )
        ft = IdentityTracker(
            segment="face",
            active_ttl_seconds=settings.face_id_ttl_seconds,
            long_session_ttl_seconds=settings.face_id_long_ttl_seconds,
            id_cap=settings.face_id_cap,
        )
        return FaceSegment(detector=fd, tracker=ft)

    raise ValueError(f"unknown mode: {mode}")
