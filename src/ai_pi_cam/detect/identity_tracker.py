"""
IdentityTracker — segment-parameterized per-session identity assignment.

Assigns stable ordinal labels ("<segment>-1", "<segment>-2", ...) to detection
outputs. Generalises FaceTracker with two changes:
  1. A `segment` parameter sets the label prefix ("face", "person", etc.)
  2. A split TTL: `active_ttl_seconds` governs when an active track moves to the
     pool (i.e., one missed frame → pool); `long_session_ttl_seconds` governs
     when a pool entry is actually evicted. This implements OPTION 2 (D-01 /
     ID-persist): identities survive cross-mode gaps up to 600s by default.

Per-frame association uses greedy IoU; re-acquisition after a brief absence uses a
cheap 16x16 RGB patch descriptor (768-dim float32, cosine similarity). No biometric
identity is claimed: the 16x16 downscale is a coarse appearance cue only.

Non-biometric guarantee: all state is in-memory (Python dicts). No file I/O, no
disk writes. In-memory descriptors cannot reconstruct a person or face.
# @kp-verified: 2026-06-17 — phase 15 — non-biometric guarantee preserved in
#   IdentityTracker (generalisation of FaceTracker); 16x16 pixel-patch descriptor
#   (768-dim float32), no disk write, in-memory only; verified by test_no_disk_write
#   in test_face_tracker.py via FaceTracker re-export.
"""
import time

import numpy as np
from PIL import Image

from .labels import Detection


def _iou(a, b):
    """IoU of two normalized (x1,y1,x2,y2) boxes. Mirrors hand_pipeline._roi_iou."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _compute_desc(rgb_frame, box, desc_size):
    """16x16 RGB patch descriptor from a normalized box on rgb_frame.

    Returns a 768-dim float32 vector normalized to [0,1], or None if the crop
    is too small to be meaningful (min dimension < 8 px).

    T-15-03 / T-20-01 mitigation: coords clamped to frame bounds before slicing
    so an out-of-range box cannot cause a zero-size/negative crop.
    """
    h, w = rgb_frame.shape[:2]
    x1 = max(0, min(w, int(box[0] * w)))
    y1 = max(0, min(h, int(box[1] * h)))
    x2 = max(0, min(w, int(box[2] * w)))
    y2 = max(0, min(h, int(box[3] * h)))
    # M-1: a detector can emit an inverted box (x2<x1 or y2<y1). numpy slicing with
    # start>stop yields an empty crop → the size check below would reject a valid box.
    # Normalize the corners so the crop is always the positive-area region.
    x1, x2 = sorted((x1, x2))
    y1, y2 = sorted((y1, y2))
    crop = rgb_frame[y1:y2, x1:x2]
    if crop.shape[0] < 8 or crop.shape[1] < 8:
        return None
    small = np.array(
        Image.fromarray(crop).resize((desc_size, desc_size)), dtype=np.float32
    ) / 255.0
    return small.flatten()  # desc_size * desc_size * 3 = 768-dim for size=16


def _cosine_sim(a, b):
    """Cosine similarity between two float32 vectors; returns 0.0 if either is None."""
    if a is None or b is None:
        return 0.0
    na = float(np.dot(a, a) ** 0.5)
    nb = float(np.dot(b, b) ** 0.5)
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


class IdentityTracker:
    """Stateful per-session segment identity tracker.

    update(detections, rgb_frame) -> list[Detection]
        Takes list[Detection] with label=<anything> (only box/score used for tracking).
        Returns new list[Detection] with label="<segment>-N" (new objects, originals unchanged).
        rgb_frame must be the SAME frame the detector used (same size, same coords).

    T-15-02 / T-20-02 mitigation: _active and _pool are bounded by id_cap.
    """

    def __init__(
        self,
        segment: str,
        active_ttl_seconds=30.0,
        long_session_ttl_seconds=600.0,
        id_cap=8,
        iou_threshold=0.25,
        desc_similarity=0.75,
        desc_size=16,
        _now=None,
    ):
        self._segment = segment
        self._active_ttl = active_ttl_seconds
        self._long_ttl = long_session_ttl_seconds
        self._id_cap = id_cap
        self._iou_th = iou_threshold
        self._desc_sim = desc_similarity
        self._desc_size = desc_size
        self._now = _now if _now is not None else time.monotonic
        self._active = []   # list of track dicts (live this frame)
        self._pool = []     # list of track dicts (lost, within long_session_ttl)
        self._id_counter = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def update(self, detections, rgb_frame):
        """Process one detection frame; return list[Detection] with <segment>-N labels."""
        now = self._now()

        matched_track_idx = set()
        matched_det_idx = set()

        # Expire stale pool entries BEFORE re-acquisition so expired tracks cannot
        # be reacquired. Uses long_session_ttl (not active_ttl) for eviction.
        self._expire_pool(now)

        # Step 1: greedy IoU assignment — detections → active tracks
        active_order = sorted(range(len(self._active)), key=lambda i: self._active[i]["last_seen"], reverse=True)
        for di, det in enumerate(detections):
            best_iou = self._iou_th
            best_ti = None
            for ti in active_order:
                if ti in matched_track_idx:
                    continue
                iou = _iou(det.box, self._active[ti]["box"])
                if iou >= best_iou:
                    best_iou = iou
                    best_ti = ti
            if best_ti is not None:
                matched_track_idx.add(best_ti)
                matched_det_idx.add(di)
                t = self._active[best_ti]
                t["box"] = det.box
                t["score"] = det.score
                t["last_seen"] = now
                fresh_desc = _compute_desc(rgb_frame, det.box, self._desc_size)
                if fresh_desc is not None:
                    t["desc"] = fresh_desc

        # Step 2: unmatched detections — try re-acquisition from pool, else new track
        for di, det in enumerate(detections):
            if di in matched_det_idx:
                continue
            desc = _compute_desc(rgb_frame, det.box, self._desc_size)
            pool_order = sorted(range(len(self._pool)), key=lambda i: self._pool[i]["last_seen"], reverse=True)
            best_sim = self._desc_sim
            cosine_best_pi = None    # WR-01: track cosine and IoU winners separately
            fallback_best_pi = None  # so cosine always takes priority over IoU fallback
            best_fallback_iou = -1.0
            for pi in pool_order:
                pool_desc = self._pool[pi]["desc"]
                sim = _cosine_sim(desc, pool_desc)
                if sim < self._desc_sim:
                    iou_fallback = _iou(det.box, self._pool[pi]["box"])
                    if iou_fallback >= self._iou_th and iou_fallback > best_fallback_iou:
                        best_fallback_iou = iou_fallback
                        fallback_best_pi = pi
                    continue
                if sim >= best_sim:
                    best_sim = sim
                    cosine_best_pi = pi
            best_pi = cosine_best_pi if cosine_best_pi is not None else fallback_best_pi
            if best_pi is not None:
                track = self._pool.pop(best_pi)
                track["box"] = det.box
                track["score"] = det.score
                track["last_seen"] = now
                self._active.append(track)
            else:
                track_id = self._next_id()
                if track_id is None:
                    continue  # all id_cap slots active; skip to avoid duplicate identity
                self._active.append({
                    "id": track_id,
                    "box": det.box,
                    "score": det.score,
                    "last_seen": now,
                    "desc": desc,
                })

        # Step 3: unmatched active tracks → move to pool on first missed frame.
        # Tracks matched this frame have last_seen == now; all others go to pool.
        pool_additions = []
        final_active = []
        for track in self._active:
            if track["last_seen"] < now:
                pool_additions.append(track)
            else:
                final_active.append(track)
        self._active = final_active

        # Step 4: add newly-pooled tracks, expire old pool entries (long_session_ttl)
        self._pool.extend(pool_additions)
        self._expire_pool(now)

        # Step 5: build result in numeric ID order
        def _id_num(track):
            try:
                return int(track["id"].split("-")[1])
            except (IndexError, ValueError):
                return 0

        return [
            Detection(box=t["box"], label=t["id"], score=t["score"])
            for t in sorted(self._active, key=_id_num)
        ]

    def reset(self):
        """Clear all state; next entry starts from <segment>-1."""
        self._active = []
        self._pool = []
        self._id_counter = 0

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _next_id(self):
        """Assign the next ordinal segment ID, recycling only long-TTL-expired pool entries.

        Returns the next available ID string, or None when all id_cap slots are
        active (all slots live — caller must skip the new detection rather than
        duplicate an active identity).

        Five-branch rule (per ID-bound / D-03 + BL-02):
          1. Counter still within cap → return next ordinal.
          2. Counter over cap AND expired pool entries exist → recycle oldest expired slot.
          3. Counter over cap, no expired entries → force-recycle oldest pool entry (hard cap).
          4. Counter over cap, pool empty but free slots exist → pick lowest unused ordinal.
          5. Counter over cap, pool empty, all id_cap slots active → return None (hard cap
             reached; caller skips the detection to avoid duplicate identities).
        """
        self._id_counter += 1
        if self._id_counter > self._id_cap:
            now = self._now()
            active_ids = {t["id"] for t in self._active}
            # Never recycle an id that is currently live — a pooled entry whose id is
            # already active is a stale duplicate (the live track re-acquired without
            # the pool copy being removed). Drop such shadows before choosing.
            self._pool = [t for t in self._pool if t["id"] not in active_ids]
            expired = [t for t in self._pool if (now - t["last_seen"]) > self._long_ttl]
            if expired:
                oldest = min(expired, key=lambda t: t["last_seen"])
                self._pool.remove(oldest)
                return self._recycle_id(oldest["id"], active_ids)
            if self._pool:
                oldest = min(self._pool, key=lambda t: t["last_seen"])
                self._pool.remove(oldest)
                return self._recycle_id(oldest["id"], active_ids)
            # Pool is empty — find the lowest ordinal not currently active (BL-02).
            for n in range(1, self._id_cap + 1):
                candidate = f"{self._segment}-{n}"
                if candidate not in active_ids:
                    self._id_counter = n
                    return candidate
            # All id_cap slots are live; cannot assign without duplicating.
            return None
        return f"{self._segment}-{self._id_counter}"

    def _ordinal(self, track_id):
        """Numeric ordinal of a '<segment>-N' id, or 0 if unparseable."""
        try:
            return int(track_id.split("-")[1])
        except (IndexError, ValueError):
            return 0

    def _recycle_id(self, recycled, active_ids):
        """Hand back a pool id for reuse (H-2).

        Resets _id_counter to the recycled ordinal so it tracks the live high-water
        mark instead of climbing unbounded after every recycle (branches 2/3 of
        _next_id previously left the counter permanently over cap). The recycled id
        must not already be active — a pool entry sharing an id with a live track
        would mean a double-count, which is a tracker invariant violation.
        """
        assert recycled not in active_ids, (
            f"recycled id {recycled!r} is already active — pool/active double-count"
        )
        self._id_counter = self._ordinal(recycled)
        return recycled

    def _expire_pool(self, now):
        """Remove pool entries older than long_session_ttl; dedup by id (H-3 / T-20-02).

        The pool can hold at most id_cap DISTINCT identities. A length over id_cap
        therefore signals a duplicate id (a double-count from a re-add path), NOT a
        genuine victim to evict. Truncating to the newest [-id_cap:] by last_seen
        dropped a still-recyclable OLDER identity → ID churn that defeated OPTION-2
        cross-mode persistence. Instead, dedup by id keeping the freshest entry per id;
        distinct count then can't exceed id_cap and no recyclable identity is lost.
        """
        self._pool = [t for t in self._pool if (now - t["last_seen"]) <= self._long_ttl]
        seen = {}
        for t in self._pool:
            prev = seen.get(t["id"])
            if prev is None or t["last_seen"] > prev["last_seen"]:
                seen[t["id"]] = t
        if len(seen) != len(self._pool):
            self._pool = list(seen.values())
