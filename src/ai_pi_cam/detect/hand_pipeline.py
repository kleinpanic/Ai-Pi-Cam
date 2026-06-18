import math
import time

import numpy as np

from .hand_detector import HandDetector
from .hand_landmarker import HandLandmarker
from .labels import Detection, Hand

# RectTransformationCalculator constants for the landmarks->next-ROI transform.
# [REF: docs/research/hand-tracking-and-face-pose.md Part A; mediapipe
#  hand_landmark_landmarks_to_roi.pbtxt — scale_x=scale_y=2.0, shift_y=-0.1, square_long]
_ROI_SCALE = 2.0
_ROI_SHIFT_Y = -0.1
# Canonical MediaPipe ROI rotation: wrist(0) -> mean of PIP joints (index=4, middle=6,
# ring=8); rotate that vector to vertical (kTargetAngle = pi/2).
# [REF: hand_landmarks_to_rect_calculator.cc]
_WRIST = 0
_PIP_IDX = (4, 6, 8)
_TARGET_ANGLE = math.pi / 2.0
# Re-trigger palm detection when frame-to-frame ROI IoU drops below this (MediaPipe
# min_tracking_confidence is literally an IoU gate). [REF: hand_landmarker guide]
_MIN_TRACKING_IOU = 0.3
_LANDMARK_INPUT = 224

# Multi-region re-acquire sweep. The palm detector downsamples the WHOLE frame to
# 192x192, so on a wide frame two spread hands each shrink below the detector's
# usable size and BOTH are missed (measured: full-frame right_hands.jpg -> 0 palms,
# but each ~55%-width half -> one palm at score >0.97). On re-acquire we therefore
# run palm detection on the full frame AND on overlapping horizontal sub-regions,
# map each region's boxes back to full-frame normalized coords, then NMS-merge so a
# hand found in multiple regions counts once. [REF: 12-01-SUMMARY "per-half = both
# resolve"; docs/research/hand-landmark-litert.md]
# Each region is (x_start_frac, x_end_frac) in [0,1]; left+right at 55% width overlap
# by ~10% at the center so a hand straddling the midline is not split out of both.
_REGIONS = ((0.0, 1.0), (0.0, 0.55), (0.45, 1.0))
# IoU above which two detections (across regions) are treated as the same hand.
_MERGE_IOU = 0.4
# CR-02: IoMin alone collapses ANY nested box, so a real far/small hand sitting
# inside a near/big hand's box is dropped. Two boxes only collapse as the SAME hand
# when they also have SIMILAR size (a hand seen full-frame and in a sub-region is
# near the same size). A tiny box nested in a big one (min/max area ratio below this
# floor) is two distinct hands, not a duplicate — keep both.
_MERGE_SIZE_RATIO = 0.45
# Sub-region palms run on a small near-square crop the palm detector was designed
# for, so a REAL hand scores very high there (measured: spread hands 0.97-0.98) while
# a textured non-hand patch scores far lower (measured: cat patch 0.66). A region
# palm below this floor is rejected — the lite landmark presence head cannot separate
# these two cases (both ~0.50), so the in-region palm SCORE is the reliable gate.
# [REF: 12-01-SUMMARY presence-separation limit; measured right_hands vs cat.bmp]
_REGION_PALM_CONFIRM = 0.85


def _expand_box(box, scale, frame_w, frame_h):
    """Expand a normalized [0,1] (x1,y1,x2,y2) box about its center by `scale`,
    square it to the larger side, and clamp to the frame.

    Returns pixel-integer (px1, py1, px2, py2) suitable for array slicing.
    Squaring keeps the landmark crop's aspect ratio sane before the 224 resize.
    """
    x1, y1, x2, y2 = box
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    half = max(x2 - x1, y2 - y1) / 2.0 * scale

    ex1 = (cx - half) * frame_w
    ey1 = (cy - half) * frame_h
    ex2 = (cx + half) * frame_w
    ey2 = (cy + half) * frame_h

    px1 = int(round(max(ex1, 0.0)))
    py1 = int(round(max(ey1, 0.0)))
    px2 = int(round(min(ex2, frame_w)))
    py2 = int(round(min(ey2, frame_h)))
    return px1, py1, px2, py2


def _crop_points_to_frame(points_norm, crop_px, frame_w, frame_h):
    """Back-transform crop-normalized [0,1] points to full-frame normalized [0,1].

    points_norm : list of (x,y) in [0,1] relative to the crop
    crop_px     : (px1,py1,px2,py2) pixel origin+extent of the crop in the frame
    Pure-numpy; deterministic; unit-testable with no model or cv2.
    """
    px1, py1, px2, py2 = crop_px
    cw = px2 - px1
    ch = py2 - py1
    pts = np.asarray(points_norm, dtype=np.float64)
    fx = (px1 + pts[:, 0] * cw) / frame_w
    fy = (py1 + pts[:, 1] * ch) / frame_h
    out = np.stack([fx, fy], axis=1)
    return [(float(x), float(y)) for x, y in out]


def _landmarks_to_roi(points_norm):
    """Derive the next-frame rotated crop ROI from 21 normalized [0,1] landmarks.

    Mirrors MediaPipe's HandLandmarkLandmarksToRoi:
      1. axis-aligned bbox over the 21 points -> center, longer side L,
      2. rotation angle so wrist(0) -> mean(PIP 4,6,8) points to vertical,
      3. square to the long side, scale 2.0, shift center up by 0.1*size along
         the hand's local +up axis.

    Returns a rotated-rect dict {cx, cy, size, theta} in NORMALIZED [0,1] coords
    (size is the side length, equal for x/y since square_long). Pure-numpy,
    deterministic, no cv2/model — host-unit-testable.
    [REF: docs/research/hand-tracking-and-face-pose.md Part A]
    """
    pts = np.asarray(points_norm, dtype=np.float64)
    xmin, ymin = pts[:, 0].min(), pts[:, 1].min()
    xmax, ymax = pts[:, 0].max(), pts[:, 1].max()
    cx = (xmin + xmax) / 2.0
    cy = (ymin + ymax) / 2.0
    long_side = max(xmax - xmin, ymax - ymin)
    size = long_side * _ROI_SCALE

    wrist = pts[_WRIST]
    ref = pts[list(_PIP_IDX)].mean(axis=0)
    # Image y grows downward; negate dy so atan2 is in standard math orientation.
    dx = ref[0] - wrist[0]
    dy = ref[1] - wrist[1]
    theta = _TARGET_ANGLE - math.atan2(-dy, dx)

    # shift_y moves the center toward the fingers. The rect's local +y points
    # toward the wrist (down the hand), so shift_y<0 moves up the hand toward the
    # fingers. Map the local (0, shift_y*size) offset into image space via theta.
    # With theta=0 (vertical hand) this must DECREASE cy (move up the image).
    shift = _ROI_SHIFT_Y * size
    cx += -math.sin(theta) * shift
    cy += math.cos(theta) * shift
    return {"cx": float(cx), "cy": float(cy), "size": float(size), "theta": float(theta)}


def _roi_bbox(roi):
    """Axis-aligned [0,1] (x1,y1,x2,y2) bbox enclosing a rotated-rect ROI's center
    square (ignores rotation — an over-approximation sufficient for the IoU gate)."""
    half = roi["size"] / 2.0
    return (roi["cx"] - half, roi["cy"] - half, roi["cx"] + half, roi["cy"] + half)


def _landmarks_bbox(points_norm):
    """TIGHT axis-aligned [0,1] (x1,y1,x2,y2) bbox over the 21 frame-space landmarks.

    CR-01: DETECT seeded Hand.box from the small palm box while TRACK seeded it from
    _roi_bbox(next_roi) — the 2x-expanded ROI square. Those two box types overlap by
    only ~0.17 IoU on the same hand, below the tracker's 0.25 gate, so every
    DETECT→TRACK transition churned identity. Emitting ONE consistent box (this tight
    landmark hull) from all three sites keeps the box stable across the transition.
    The tight hull also stops the descriptor from sampling background (ME-01).
    Pure-numpy, host-testable."""
    pts = np.asarray(points_norm, dtype=np.float64)
    x1 = float(pts[:, 0].min())
    y1 = float(pts[:, 1].min())
    x2 = float(pts[:, 0].max())
    y2 = float(pts[:, 1].max())
    return (x1, y1, x2, y2)


def _roi_iou(a, b):
    """IoU of two axis-aligned [0,1] (x1,y1,x2,y2) boxes. Pure-numpy, host-testable."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    if union <= 0.0:
        return 0.0
    return float(inter / union)


def _box_iomin(a, b):
    """Intersection over the smaller box area (IoMin) for two normalized boxes.

    Unlike IoU, this stays high when one detection is NESTED inside another (a hand
    found both on the full frame and inside a sub-region produces a small box inside
    a larger one — low IoU but IoMin ~1). That is exactly the same-hand case we want
    to collapse on the re-acquire merge. Pure-numpy, host-testable."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    smaller = min(area_a, area_b)
    if smaller <= 0.0:
        return 0.0
    return float(inter / smaller)


def _box_area_ratio(a, b):
    """min(area)/max(area) of two normalized boxes, in [0,1]. 1.0 = equal size,
    near 0 = one box far smaller than the other. Pure-numpy, host-testable."""
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    larger = max(area_a, area_b)
    if larger <= 0.0:
        return 0.0
    return float(min(area_a, area_b) / larger)


def _same_hand(a, b, iomin_thresh, size_ratio=_MERGE_SIZE_RATIO):
    """CR-02: two boxes are the SAME hand (a cross-region duplicate to collapse) only
    when they overlap heavily (IoMin > thresh) AND are of SIMILAR size (area ratio >
    size_ratio). A tiny box nested in a big one passes the IoMin test but fails the
    size test -> two distinct hands (far/small hand in front of a near/big hand)."""
    return _box_iomin(a, b) > iomin_thresh and _box_area_ratio(a, b) > size_ratio


def _nms_merge(dets, iou_thresh, size_ratio=_MERGE_SIZE_RATIO):
    """Greedy NMS over Detections with normalized [0,1] (x1,y1,x2,y2) boxes, using
    IoMin so that a detection nested inside another (same hand seen full-frame AND
    in a sub-region) collapses — but ONLY when the two boxes are of similar size
    (CR-02). Highest score wins; a later box is dropped only if it is the SAME hand
    as a kept box (heavy IoMin overlap AND similar size). A small hand nested inside
    a big hand (low size ratio) is kept. Pure-Python; host-testable."""
    ordered = sorted(dets, key=lambda d: d.score, reverse=True)
    kept = []
    for d in ordered:
        if all(not _same_hand(d.box, k.box, iou_thresh, size_ratio) for k in kept):
            kept.append(d)
    return kept


def _region_box_to_frame(box, region):
    """Map a normalized [0,1] (x1,y1,x2,y2) box detected INSIDE a horizontal region
    back to full-frame normalized coords. `region` is (x_start_frac, x_end_frac);
    the region spans the full image height, so y is unchanged. Pure-numpy."""
    rx0, rx1 = region
    rw = rx1 - rx0
    x1, y1, x2, y2 = box
    return (rx0 + x1 * rw, y1, rx0 + x2 * rw, y2)


def _letterbox_square(sub):
    """HI-01: pad a non-square strip to a centered square so the palm detector's
    192x192 resize does NOT distort the hand (the detector stretches whatever it is
    given to a square). Returns (square_img, pad). `pad` is
    (pad_left, pad_top, side) in PIXELS describing where the original strip sits in
    the square, so boxes can be mapped back with _unletterbox_box.

    A full-height narrow strip (h > w) is padded symmetrically in width; the mirror
    case (w > h) is padded in height. Mirrors _roi_src_triangle's min-side intent:
    the model always sees an isotropic view. Pure-numpy (no cv2)."""
    h, w = sub.shape[:2]
    side = max(h, w)
    pad_left = (side - w) // 2
    pad_top = (side - h) // 2
    square = np.zeros((side, side, sub.shape[2]), dtype=sub.dtype)
    square[pad_top:pad_top + h, pad_left:pad_left + w] = sub
    return square, (pad_left, pad_top, side)


def _unletterbox_box(box, pad, strip_w, strip_h):
    """Map a normalized [0,1] (x1,y1,x2,y2) box from a letterboxed SQUARE back to
    normalized coords of the original strip (removing the padding). Inverse of
    _letterbox_square's geometry. Pure-numpy, host-testable."""
    pad_left, pad_top, side = pad
    x1, y1, x2, y2 = box
    # square-normalized -> square-pixels -> strip-pixels -> strip-normalized
    ux1 = (x1 * side - pad_left) / strip_w
    uy1 = (y1 * side - pad_top) / strip_h
    ux2 = (x2 * side - pad_left) / strip_w
    uy2 = (y2 * side - pad_top) / strip_h
    return (ux1, uy1, ux2, uy2)


def _roi_src_triangle(roi, frame_w, frame_h):
    """Three source points (in frame PIXELS) of the rotated ROI square, mapping to
    the destination crop corners (0,0),(out,0),(0,out). Pure-numpy: this is the
    input to cv2.getAffineTransform / warpAffine. Host-testable without cv2.

    Returns float32 array [[x,y]*3] = [top-left, top-right, bottom-left] of the
    rotated square in frame pixel coords.

    Pixel-square fix (19-01): use half_px = half * min(frame_w, frame_h) for BOTH
    axes instead of hx=half*frame_w / hy=half*frame_h. On non-square frames (e.g.
    640×480) the old code produced a 4:3 source rectangle warped into the 224×224
    model input, distorting the hand image and causing systematic skeleton x-offset.
    The fix ensures the landmark model always receives an undistorted square crop.
    [REF: .planning/phases/19-hand-fidelity/19-CONTEXT.md LIVE EVIDENCE]
    """
    cx = roi["cx"] * frame_w
    cy = roi["cy"] * frame_h
    half = roi["size"] / 2.0
    # Use the smaller dimension so the crop is pixel-square and the landmark model
    # receives an isotropic (undistorted) view of the hand.
    half_px = half * min(frame_w, frame_h)
    cos_t = math.cos(roi["theta"])
    sin_t = math.sin(roi["theta"])

    # Local-square corners (image-space rotation: x' = x cos + y sin, y' = -x sin + y cos
    # so that local +up (-y) maps through theta consistently with _landmarks_to_roi).
    def rot(lx, ly):
        return (cx + lx * cos_t + ly * sin_t, cy - lx * sin_t + ly * cos_t)

    tl = rot(-half_px, -half_px)
    tr = rot(half_px, -half_px)
    bl = rot(-half_px, half_px)
    return np.array([tl, tr, bl], dtype=np.float32)


def _invert_affine(m):
    """Invert a 2x3 affine matrix (pure-numpy; equivalent to cv2.invertAffineTransform)."""
    m = np.asarray(m, dtype=np.float64)
    a = m[:, :2]
    t = m[:, 2]
    a_inv = np.linalg.inv(a)
    t_inv = -a_inv @ t
    return np.concatenate([a_inv, t_inv.reshape(2, 1)], axis=1)


def _affine_from_triangles(src, dst):
    """2x3 affine mapping src triangle -> dst triangle (pure-numpy equivalent of
    cv2.getAffineTransform). src/dst are [3,2] arrays."""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    a = np.hstack([src, np.ones((3, 1))])  # [3,3]
    # solve a @ [m_row]^T = dst[:,k] for each output coord
    mx = np.linalg.solve(a, dst[:, 0])
    my = np.linalg.solve(a, dst[:, 1])
    return np.array([[mx[0], mx[1], mx[2]], [my[0], my[1], my[2]]], dtype=np.float64)


def _crop_points_through_inverse(points_norm, inv_affine, out_size, frame_w, frame_h):
    """Map landmark-model output points (normalized [0,1] to the OUT_SIZE crop) back
    to full-frame normalized [0,1] through the inverse affine of the rotated crop.

    points_norm : 21 (x,y) in [0,1] relative to the out_size x out_size crop
    inv_affine  : 2x3 mapping crop-pixel -> frame-pixel
    Pure-numpy; deterministic; host-testable (no cv2).
    """
    pts = np.asarray(points_norm, dtype=np.float64)
    crop_px = pts * float(out_size)  # crop pixel coords
    ones = np.ones((crop_px.shape[0], 1))
    homog = np.hstack([crop_px, ones])  # [N,3]
    frame_px = homog @ np.asarray(inv_affine, dtype=np.float64).T  # [N,2]
    fx = frame_px[:, 0] / frame_w
    fy = frame_px[:, 1] / frame_h
    out = np.stack([fx, fy], axis=1)
    return [(float(x), float(y)) for x, y in out]


class HandPipeline:
    """Two-stage hand pipeline with rotation-corrected crops and tracking.

    DETECT (no tracked hands): palm detect -> top-`max_hands` -> per-box expand+crop
    -> landmark -> presence gate -> seed a rotated-rect track from the 21 landmarks.

    TRACK (one or more live tracks): for each track, rotation-correct the crop from
    its ROI (cv2 warpAffine), run landmark-ONLY (palm detector skipped), apply the
    presence gate, and refresh the ROI. A track is dropped when presence < gate OR
    the frame-to-frame ROI IoU < MIN_TRACKING. If all tracks drop, DETECT runs once
    on the SAME frame to re-acquire (no dead frame).

    Phantom-hand guard: the lite landmark model's presence head barely separates a
    real hand (~0.73) from noise (~0.50), so a track whose presence is only MARGINAL
    (below presence_threshold + confirm_margin) is re-confirmed against the palm
    detector on that frame; if the detector finds no palm overlapping the ROI, the
    track is dropped. Confident tracks (presence well above the gate) skip the
    detector entirely, preserving the landmark-only speedup.

    DETECT-path combined gate: presence alone is too weak to reject a phantom that
    enters via a low-confidence palm box (a low `hand_threshold` is kept loose to
    help recall on small/rotated hands). A candidate is confirmed only if BOTH the
    palm score AND the landmark presence are convincing: palm.score must clear
    `detect_palm_confirm`, OR — for a weaker palm — the presence must clear the
    confident band (presence_threshold + confirm_margin). MEASURED separation on
    this hardware: real hands score palm 0.95-0.98 / presence ~0.72; the observed
    phantom scored palm 0.38 / presence 0.50, failing both arms of the gate.

    process(rgb_frame) -> list[Hand] — contract unchanged from Phase 10.
    cv2 is deferred-imported inside process(); all geometry above is pure-numpy.
    """

    def __init__(
        self,
        palm_model,
        landmark_model,
        hand_threshold=0.6,
        presence_threshold=0.5,
        max_hands=4,
        expand=2.6,
        num_threads=4,
        confirm_margin=0.15,
        detect_palm_confirm=0.7,
        regions=_REGIONS,
        merge_iou=_MERGE_IOU,
        region_palm_confirm=_REGION_PALM_CONFIRM,
        sweep_interval_s=1.0,
    ):
        self._detector = HandDetector(
            palm_model, threshold=hand_threshold, num_threads=num_threads
        )
        self._landmarker = HandLandmarker(landmark_model, num_threads=num_threads)
        self._presence_threshold = presence_threshold
        self._max_hands = max_hands
        self._expand = expand
        # A tracked hand whose presence is below (presence_threshold + confirm_margin)
        # is re-validated against the palm detector before being trusted.
        self._confirm_margin = confirm_margin
        # DETECT-path palm-confidence floor: a candidate whose palm score is below
        # this must instead clear the confident presence band to be accepted.
        self._detect_palm_confirm = detect_palm_confirm
        # Re-acquire multi-region sweep: horizontal strips palm-detected separately so
        # spread hands get enough pixels. Only run on DETECT frames, never on TRACK.
        self._regions = tuple(regions)
        self._merge_iou = merge_iou
        # Palm-score floor a sub-region detection must clear to be trusted (see const).
        self._region_palm_confirm = region_palm_confirm
        # Each track is a rotated-rect ROI dict {cx,cy,size,theta} for the NEXT frame.
        self._tracks = []
        self._sweep_interval_s = sweep_interval_s
        self._last_sweep_ts: float = 0.0

    # -- crop helpers (cv2 deferred) ----------------------------------------

    def _rotated_crop(self, rgb_frame, roi, frame_w, frame_h):
        """Extract an upright OUT x OUT crop from the rotated ROI via warpAffine.

        Returns (crop_uint8, inv_affine). The geometry (src triangle) is pure-numpy;
        only the warp + matrix solve use cv2 (deferred import)."""
        import cv2  # noqa: PLC0415

        out = _LANDMARK_INPUT
        src = _roi_src_triangle(roi, frame_w, frame_h)
        dst = np.array([[0, 0], [out, 0], [0, out]], dtype=np.float32)
        affine = cv2.getAffineTransform(src, dst)
        crop = cv2.warpAffine(rgb_frame, affine, (out, out))
        inv_affine = cv2.invertAffineTransform(affine)
        return crop, inv_affine

    def _landmark_on_roi(self, rgb_frame, roi, frame_w, frame_h, prev_handedness=None):
        """Run the landmark model on a rotation-corrected crop of `roi`. Returns
        (frame_points, presence, handedness) or None if the crop is degenerate.

        prev_handedness: the track's last stable handedness, threaded to the
        landmarker's chirality dead-band (CR-03) so a near-symmetric pose does not
        flip the label on jitter."""
        if roi["size"] <= 0.0:
            return None
        crop, inv_affine = self._rotated_crop(rgb_frame, roi, frame_w, frame_h)
        if crop.shape[0] < 1 or crop.shape[1] < 1:
            return None
        points_norm, presence, handedness = self._landmarker.landmark(
            crop, prev_handedness=prev_handedness
        )
        frame_points = _crop_points_through_inverse(
            points_norm, inv_affine, _LANDMARK_INPUT, frame_w, frame_h
        )
        return frame_points, presence, handedness

    # -- main loop ----------------------------------------------------------

    def _palm_sweep(self, rgb_frame, w):
        """Run palm detection on the full frame AND each configured sub-region, map
        every box back to full-frame normalized coords, and NMS-merge across regions.

        This is the re-acquire fix for wide multi-hand frames: each spread hand gets
        ~full detector resolution inside its own region instead of shrinking below the
        192² palm-detector input on the whole frame. Runs only on DETECT frames.
        Returns merged list[Detection] in full-frame normalized coords.
        """
        # __new__-built stub pipelines (host tests) have no _regions -> full-frame
        # only, preserving single-detect-call semantics. Real pipelines sweep regions.
        regions = getattr(self, "_regions", ((0.0, 1.0),)) or ((0.0, 1.0),)
        merged = []
        for region in regions:
            rx0, rx1 = region
            full_region = (rx0, rx1) == (0.0, 1.0)
            if full_region:
                sub = rgb_frame
                pad = None
                strip_w = strip_h = None
            else:
                cx0 = int(round(rx0 * w))
                cx1 = int(round(rx1 * w))
                if cx1 - cx0 < 1:
                    continue
                strip = rgb_frame[:, cx0:cx1]
                strip_h, strip_w = strip.shape[:2]
                # HI-01: letterbox the strip to a square so the detector's 192x192
                # resize does not distort the hand (a full-height narrow strip would
                # otherwise be horizontally stretched, dropping real hands under the
                # region palm-confirm gate). Boxes are unmapped through the padding.
                sub, pad = _letterbox_square(strip)
            for d in self._detector.detect(sub):
                if full_region:
                    nd = d
                else:
                    strip_box = _unletterbox_box(d.box, pad, strip_w, strip_h)
                    nd = Detection(
                        box=_region_box_to_frame(strip_box, region),
                        label=d.label,
                        score=d.score,
                    )
                # Mark sub-region detections: their palm score is on a small crop and
                # is more FP-prone, so _detect applies a stricter presence gate to them.
                nd.from_region = not full_region
                merged.append(nd)
        # NMS prefers the higher-scoring detection; when a full-frame and a region
        # detection collapse, the full-frame one (more trustworthy) usually wins on
        # score, clearing the region flag for that hand.
        return _nms_merge(merged, getattr(self, "_merge_iou", _MERGE_IOU))

    def _detect(self, rgb_frame, w, h):
        """DETECT path: multi-region palm sweep -> rotation-corrected landmark per box
        -> gated Hands. Seeds self._tracks from survivors. Returns list[Hand]."""
        palms = self._palm_sweep(rgb_frame, w)
        palms.sort(key=lambda d: d.score, reverse=True)
        palms = palms[: self._max_hands]

        hands = []
        tracks = []
        for palm in palms:
            x1, y1, x2, y2 = palm.box
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0
            size = max(x2 - x1, y2 - y1) * self._expand
            # First-detect ROI: axis-aligned (theta=0) square from the palm box.
            roi = {"cx": cx, "cy": cy, "size": size, "theta": 0.0}
            res = self._landmark_on_roi(rgb_frame, roi, w, h)
            if res is None:
                continue
            frame_points, presence, handedness = res
            if presence < self._presence_threshold:
                continue  # false-positive filter
            # Combined gate: a weak palm box must be backed by confident presence.
            palm_confirm = getattr(self, "_detect_palm_confirm", 0.5)
            confirm_margin = getattr(self, "_confirm_margin", 0.15)
            # Sub-region palms ran on a small near-square crop the palm detector was
            # designed for: a REAL hand scores very high there while a non-hand patch
            # scores far lower. The lite presence head can't tell them apart (both
            # ~0.50), so gate region palms on the palm SCORE floor instead.
            if getattr(palm, "from_region", False):
                region_confirm = getattr(self, "_region_palm_confirm", _REGION_PALM_CONFIRM)
                if palm.score < region_confirm:
                    continue  # low region palm score -> phantom patch -> drop
            elif (
                palm.score < palm_confirm
                and presence < self._presence_threshold + confirm_margin
            ):
                continue  # weak palm + marginal presence -> phantom -> drop
            hands.append(
                Hand(
                    landmarks=frame_points,
                    box=_landmarks_bbox(frame_points),  # CR-01: consistent tight box
                    score=presence,
                    handedness=handedness,
                )
            )
            seed_roi = _landmarks_to_roi(frame_points)
            seed_roi["handedness"] = handedness  # CR-03: seed track's stable label
            tracks.append(seed_roi)
        self._tracks = tracks
        return hands

    def _confirm_against_palms(self, rgb_frame, roi, palm_cache):
        """Return True if the palm detector finds a palm overlapping `roi`. The
        detector is run at most once per frame and cached in palm_cache[0]."""
        if palm_cache[0] is None:
            palm_cache[0] = self._detector.detect(rgb_frame)
        roi_box = _roi_bbox(roi)
        min_score = getattr(self, "_detect_palm_confirm", 0.5)
        for palm in palm_cache[0]:
            if palm.score >= min_score and _roi_iou(roi_box, palm.box) >= 0.10:
                return True
        return False

    def _track(self, rgb_frame, w, h):
        """TRACK path: landmark-only on each live ROI. Returns (hands, all_lost)."""
        hands = []
        new_tracks = []
        palm_cache = [None]  # lazily filled by _confirm_against_palms (one call/frame)
        for roi in self._tracks:
            # CR-03: pass the track's last stable handedness into the chirality
            # dead-band so a near-symmetric pose keeps its label instead of flipping.
            prev_hd = roi.get("handedness") if isinstance(roi, dict) else None
            res = self._landmark_on_roi(rgb_frame, roi, w, h, prev_handedness=prev_hd)
            if res is None:
                continue  # degenerate crop -> drop track
            frame_points, presence, handedness = res
            if presence < self._presence_threshold:
                continue  # presence gate -> drop track
            next_roi = _landmarks_to_roi(frame_points)
            if _roi_iou(_roi_bbox(roi), _roi_bbox(next_roi)) < _MIN_TRACKING_IOU:
                continue  # tracking IoU gate -> drop track
            # Phantom guard: marginal-presence tracks must be confirmed by a palm.
            if presence < self._presence_threshold + self._confirm_margin:
                if not self._confirm_against_palms(rgb_frame, roi, palm_cache):
                    continue  # no palm overlaps this ROI -> phantom -> drop
            # CR-03: persist the (dead-banded) handedness on the next ROI so the track
            # carries a stable label forward; handedness is a smoothed track attribute,
            # not a per-frame re-decision.
            next_roi["handedness"] = handedness
            hands.append(
                Hand(
                    landmarks=frame_points,
                    box=_landmarks_bbox(frame_points),  # CR-01: consistent tight box
                    score=presence,
                    handedness=handedness,
                )
            )
            new_tracks.append(next_roi)
        self._tracks = new_tracks[: self._max_hands]
        return hands, len(self._tracks) == 0

    def _detect_new(self, rgb_frame, w, h):
        """Supplemental palm sweep that picks up hands not yet in self._tracks.

        Runs after _track() when len(_tracks) < _max_hands. Re-uses _palm_sweep but
        skips any palm whose box overlaps an existing track by more than _merge_iou
        (same threshold used by the cross-region NMS merge) — those are already tracked.
        For each surviving palm, runs the landmark stage and appends new ROIs to
        self._tracks. Returns list[Hand] for the newly found hands only.

        Does NOT reset or alter already-tracked hands. Preserves landmark-only speedup
        for existing tracks (they were already updated by _track()).
        """
        palms = self._palm_sweep(rgb_frame, w)
        merge_iou = getattr(self, "_merge_iou", _MERGE_IOU)
        existing_boxes = [_roi_bbox(t) for t in self._tracks]

        hands = []
        for palm in palms:
            # Skip palms that overlap an existing track — already tracked.
            # IoMin, not IoU: the palm box is much smaller than the 2x-expanded landmark
            # ROI bbox, so IoU is always 0.1-0.35 (< merge_iou) even when the palm sits
            # squarely inside a tracked ROI — so every tracked hand was being re-detected
            # as "new" each frame (duplicate/overdraw → both-RIGHT, 2nd hand hidden).
            # IoMin ≈1.0 when the small palm nests in the ROI → correctly skipped.
            # CR-02: a far/small hand's palm nested in a near/big hand's ROI also has
            # IoMin ≈1.0 but a SMALL size ratio — _same_hand keeps it (not a duplicate),
            # so the second distinct hand is still picked up.
            if any(_same_hand(palm.box, eb, merge_iou) for eb in existing_boxes):
                continue
            x1, y1, x2, y2 = palm.box
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0
            size = max(x2 - x1, y2 - y1) * self._expand
            roi = {"cx": cx, "cy": cy, "size": size, "theta": 0.0}
            res = self._landmark_on_roi(rgb_frame, roi, w, h)
            if res is None:
                continue
            frame_points, presence, handedness = res
            if presence < self._presence_threshold:
                continue
            # Apply the same combined gate as _detect (weak palm + marginal presence).
            palm_confirm = getattr(self, "_detect_palm_confirm", 0.5)
            confirm_margin = getattr(self, "_confirm_margin", 0.15)
            if getattr(palm, "from_region", False):
                region_confirm = getattr(self, "_region_palm_confirm", _REGION_PALM_CONFIRM)
                if palm.score < region_confirm:
                    continue
            elif (
                palm.score < palm_confirm
                and presence < self._presence_threshold + confirm_margin
            ):
                continue
            new_roi = _landmarks_to_roi(frame_points)
            new_roi["handedness"] = handedness  # CR-03: seed track's stable label
            hands.append(
                Hand(
                    landmarks=frame_points,
                    box=_landmarks_bbox(frame_points),  # CR-01: consistent tight box
                    score=presence,
                    handedness=handedness,
                )
            )
            self._tracks.append(new_roi)
            existing_boxes.append(_roi_bbox(new_roi))
            if len(self._tracks) >= self._max_hands:
                break
        return hands

    def process(self, rgb_frame):
        h, w = rgb_frame.shape[:2]
        # Tolerate instances built via __new__ without __init__ (Phase 10 stub tests).
        if getattr(self, "_tracks", None):
            hands, all_lost = self._track(rgb_frame, w, h)
            if not all_lost:
                # If capacity remains, try to pick up new hands entering the frame.
                # Throttled: sweep at most once per _sweep_interval_s to avoid running
                # _palm_sweep (356ms, 3 regions) on every inference tick while tracking.
                if len(self._tracks) < self._max_hands:
                    _now = time.monotonic()
                    _interval = getattr(self, "_sweep_interval_s", 1.0)
                    _last = getattr(self, "_last_sweep_ts", 0.0)
                    if _now - _last >= _interval:
                        self._last_sweep_ts = _now
                        extra = self._detect_new(rgb_frame, w, h)
                        hands = hands + extra
                return hands
            # All tracks lost — re-acquire on the same frame (single detect).
        return self._detect(rgb_frame, w, h)
