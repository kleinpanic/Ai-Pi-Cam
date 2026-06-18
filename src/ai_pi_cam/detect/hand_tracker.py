"""
HandTracker — per-handedness stable ordinal identity tracker for Hand pipeline output.

Two independent _SideTracker instances (one per handedness) assign stable labels
"RIGHT HAND 1" / "RIGHT HAND 2" / "LEFT HAND 1" / "LEFT HAND 2" to Hand objects
returned by HandPipeline. Identities persist across brief absences (TTL=5s default).

Algorithm mirrors IdentityTracker/FaceTracker exactly:
  greedy IoU assignment → pool re-acquisition (descriptor + IoU fallback) → new ID
This file is self-contained (helpers copied from identity_tracker.py) so Phase 20
can replace it with an IdentityTracker-based implementation as a drop-in.

Non-biometric guarantee: the 16×16 patch descriptor is a coarse appearance cue only.
All state is in-memory; no disk writes.
[REF: .planning/phases/19-hand-fidelity/19-RESEARCH.md Q4]
"""
import time

import numpy as np
from PIL import Image

from .labels import Hand


def _iou(a, b):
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
    h, w = rgb_frame.shape[:2]
    x1 = max(0, min(w, int(box[0] * w)))
    y1 = max(0, min(h, int(box[1] * h)))
    x2 = max(0, min(w, int(box[2] * w)))
    y2 = max(0, min(h, int(box[3] * h)))
    crop = rgb_frame[y1:y2, x1:x2]
    if crop.shape[0] < 8 or crop.shape[1] < 8:
        return None
    small = np.array(
        Image.fromarray(crop).resize((desc_size, desc_size)), dtype=np.float32
    ) / 255.0
    return small.flatten()


def _cosine_sim(a, b):
    if a is None or b is None:
        return 0.0
    na = float(np.dot(a, a) ** 0.5)
    nb = float(np.dot(b, b) ** 0.5)
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


class _SideTracker:
    """FaceTracker algorithm adapted for Hand objects, with a label prefix."""

    def __init__(
        self,
        label_prefix,
        id_cap=2,
        ttl_seconds=5.0,
        iou_threshold=0.25,
        desc_similarity=0.75,
        desc_size=16,
        _now=None,
    ):
        self._label_prefix = label_prefix
        self._id_cap = id_cap
        self._ttl = ttl_seconds
        self._iou_th = iou_threshold
        self._desc_sim = desc_similarity
        self._desc_size = desc_size
        self._now = _now if _now is not None else time.monotonic
        self._active = []
        self._pool = []
        self._id_counter = 0

    def update(self, hands, rgb_frame):
        """Process one frame; return list[Hand] with .identity set (new objects)."""
        now = self._now()

        matched_track_idx = set()
        matched_det_idx = set()

        self._expire_pool(now)

        # Step 1: greedy IoU assignment — hands → active tracks
        active_order = sorted(
            range(len(self._active)),
            key=lambda i: self._active[i]["last_seen"],
            reverse=True,
        )
        for di, hand in enumerate(hands):
            best_iou = self._iou_th
            best_ti = None
            for ti in active_order:
                if ti in matched_track_idx:
                    continue
                iou = _iou(hand.box, self._active[ti]["box"])
                if iou >= best_iou:
                    best_iou = iou
                    best_ti = ti
            if best_ti is not None:
                matched_track_idx.add(best_ti)
                matched_det_idx.add(di)
                t = self._active[best_ti]
                t["box"] = hand.box
                t["score"] = hand.score
                t["last_seen"] = now
                t["det_idx"] = di  # HI-03: bind this track to its exact detection
                fresh_desc = _compute_desc(rgb_frame, hand.box, self._desc_size)
                if fresh_desc is not None:
                    t["desc"] = fresh_desc

        # Step 2: unmatched hands — try pool re-acquisition, else new track
        for di, hand in enumerate(hands):
            if di in matched_det_idx:
                continue
            desc = _compute_desc(rgb_frame, hand.box, self._desc_size)
            pool_order = sorted(
                range(len(self._pool)),
                key=lambda i: self._pool[i]["last_seen"],
                reverse=True,
            )
            best_sim = self._desc_sim
            cosine_best_pi = None    # WR-01: track cosine and IoU winners separately
            fallback_best_pi = None  # so cosine always takes priority over IoU fallback
            best_fallback_iou = -1.0
            for pi in pool_order:
                pool_desc = self._pool[pi]["desc"]
                sim = _cosine_sim(desc, pool_desc)
                if sim < self._desc_sim:
                    iou_fallback = _iou(hand.box, self._pool[pi]["box"])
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
                track["box"] = hand.box
                track["score"] = hand.score
                track["last_seen"] = now
                track["det_idx"] = di  # HI-03: bind to the EXACT re-acquired detection
                track["handedness"] = hand.handedness
                self._active.append(track)
            else:
                track_id = self._next_id()
                if track_id is None:
                    continue  # all id_cap slots active; skip to avoid duplicate identity
                self._active.append({
                    "id": track_id,
                    "box": hand.box,
                    "score": hand.score,
                    "last_seen": now,
                    "desc": desc,
                    "handedness": hand.handedness,
                    "det_idx": di,  # HI-03
                })

        # Step 3: unmatched active tracks → move to pool on first missed frame
        pool_additions = []
        final_active = []
        for track in self._active:
            if track["last_seen"] < now:
                pool_additions.append(track)
            else:
                final_active.append(track)
        self._active = final_active
        self._pool.extend(pool_additions)
        self._expire_pool(now)

        # Build result: new Hand objects with .identity set
        def _id_num(track):
            try:
                return int(track["id"].rsplit(" ", 1)[1])
            except (IndexError, ValueError):
                return 0

        result = []
        for t in sorted(self._active, key=_id_num):
            # HI-03: every track surviving in _active was matched THIS frame in Step 1
            # or Step 2, which recorded the exact detection index on the track. Use it
            # directly instead of re-searching by box (ambiguous on duplicate boxes) or
            # by handedness ("first hand with same handedness" could bind the WRONG
            # hand when two same-handed hands are present).
            di = t.get("det_idx")
            if di is not None and 0 <= di < len(hands):
                matched_hand = hands[di]
            else:
                # Defensive fallback (should not occur): match by exact box, else skip.
                matched_hand = next((h for h in hands if h.box == t["box"]), None)
                if matched_hand is None:
                    continue
            result.append(Hand(
                landmarks=matched_hand.landmarks,
                box=t["box"],
                score=t["score"],
                handedness=matched_hand.handedness,
                identity=t["id"],
            ))
        return result

    def reset(self):
        self._active = []
        self._pool = []
        self._id_counter = 0

    def _next_id(self):
        """Returns next available ID string, or None when all id_cap slots are active (BL-02)."""
        self._id_counter += 1
        if self._id_counter > self._id_cap:
            now = self._now()
            expired = [t for t in self._pool if (now - t["last_seen"]) > self._ttl]
            if expired:
                oldest = min(expired, key=lambda t: t["last_seen"])
                recycled = oldest["id"]
                self._pool.remove(oldest)
                return recycled
            if self._pool:
                oldest = min(self._pool, key=lambda t: t["last_seen"])
                recycled = oldest["id"]
                self._pool.remove(oldest)
                return recycled
            # Pool empty — find lowest ordinal not currently active (BL-02).
            active_ids = {t["id"] for t in self._active}
            for n in range(1, self._id_cap + 1):
                candidate = f"{self._label_prefix} {n}"
                if candidate not in active_ids:
                    self._id_counter = n
                    return candidate
            return None  # all slots live; caller skips to avoid duplicate identity
        return f"{self._label_prefix} {self._id_counter}"

    def _expire_pool(self, now):
        self._pool = [t for t in self._pool if (now - t["last_seen"]) <= self._ttl]
        if len(self._pool) > self._id_cap:
            self._pool.sort(key=lambda t: t["last_seen"])
            self._pool = self._pool[-self._id_cap:]


class HandTracker:
    """Per-handedness stable ordinal tracker for HandPipeline output.

    Routes each Hand by .handedness to one of two _SideTracker instances,
    producing stable "RIGHT HAND N" / "LEFT HAND N" labels that persist
    across brief hand absences (default TTL=5s).

    update(hands, rgb_frame) -> list[Hand]  — drop-in interface for Phase 20.
    """

    def __init__(
        self,
        ttl_seconds=5.0,
        id_cap=2,
        iou_threshold=0.25,
        desc_similarity=0.75,
        desc_size=16,
        _now=None,
    ):
        self._right = _SideTracker(
            "RIGHT HAND", id_cap, ttl_seconds, iou_threshold, desc_similarity, desc_size, _now
        )
        self._left = _SideTracker(
            "LEFT HAND", id_cap, ttl_seconds, iou_threshold, desc_similarity, desc_size, _now
        )
        self._iou_th = iou_threshold
        # CR-03: handedness routing must be stable. Each side tracker keys identity on
        # handedness, so a momentary geometric chirality flip (near-symmetric pose)
        # would shunt a tracked hand to the OTHER side tracker and mint a new identity.
        # Remember the last handedness seen at each box and override a flipped label
        # when the incoming box still matches a recently-tracked hand — treating
        # handedness as a smoothed attribute, not a hard per-frame routing key.
        self._last_seen = []  # list of {"box", "handedness"} from the previous frame

    def update(self, hands, rgb_frame):
        """Assign stable identities. Returns list[Hand] with .identity set."""
        from .labels import Hand

        # CR-03 routing hysteresis: if a hand's box overlaps a hand seen last frame
        # with the OPPOSITE handedness (a flip), keep the previous handedness so it
        # routes back to the SAME side tracker and keeps its identity.
        stabilized = []
        for h in hands:
            hd = h.handedness
            best_iou = self._iou_th
            best_prev = None
            for prev in self._last_seen:
                iou = _iou(h.box, prev["box"])
                if iou >= best_iou:
                    best_iou = iou
                    best_prev = prev
            if best_prev is not None and best_prev["handedness"] != hd:
                hd = best_prev["handedness"]  # smooth the flip
            if hd == h.handedness:
                stabilized.append(h)
            else:
                stabilized.append(Hand(
                    landmarks=h.landmarks,
                    box=h.box,
                    score=h.score,
                    handedness=hd,
                    identity=h.identity,
                ))

        right = [h for h in stabilized if h.handedness == "Right"]
        left = [h for h in stabilized if h.handedness == "Left"]
        result = self._right.update(right, rgb_frame) + self._left.update(left, rgb_frame)

        self._last_seen = [{"box": h.box, "handedness": h.handedness} for h in result]
        return result

    def reset(self):
        self._right.reset()
        self._left.reset()
        self._last_seen = []
