import numpy as np


def draw_detections(frame: np.ndarray, detections: list, inference_ms: float) -> np.ndarray:
    """Draw bounding boxes, label+score text, and an inference-time overlay onto frame.

    Color order: frame MUST be BGR (not RGB) before calling this function.
    The detector outputs RGB frames; callers must convert with frame[:, :, ::-1].copy()
    or cv2.cvtColor(frame, cv2.COLOR_RGB2BGR) before passing here.
    Storing/streaming frames (Phase 5) uses the original RGB array — do the BGR
    conversion on a copy and pass the copy to this function and to PreviewSink.show().

    cv2 is imported inside the function body so the module remains importable
    on a host where cv2 is not installed (it arrives via apt on the Pi only).
    """
    import cv2  # noqa: PLC0415 — deferred: not available on non-Pi hosts

    # Detection.box is NORMALIZED [0,1]; scale to THIS frame's pixel dimensions so
    # boxes track the display resolution dynamically (inference frame may differ).
    h, w = frame.shape[:2]
    for d in detections:
        nx1, ny1, nx2, ny2 = d.box
        x1, y1 = int(nx1 * w), int(ny1 * h)
        x2, y2 = int(nx2 * w), int(ny2 * h)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label_text = f"{d.label} {d.score:.2f}"
        cv2.putText(
            frame, label_text, (x1, max(y1 - 8, 0)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA,
        )

    if inference_ms > 0:
        fps_text = f"{inference_ms:.0f}ms  {1000 / inference_ms:.1f}fps"
        cv2.putText(
            frame, fps_text, (10, 24),
            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 200, 255), 2, cv2.LINE_AA,
        )

    return frame


# Standard MediaPipe 21-keypoint hand topology.
# 0=wrist; thumb 1-4; index 5-8; middle 9-12; ring 13-16; pinky 17-20.
HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),           # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),           # index
    (5, 9), (9, 10), (10, 11), (11, 12),      # middle
    (9, 13), (13, 14), (14, 15), (15, 16),    # ring
    (13, 17), (17, 18), (18, 19), (19, 20),   # pinky
    (0, 17),                                  # palm base
)


def draw_hands(frame: np.ndarray, hands: list) -> np.ndarray:
    """Draw 21-point skeletons for each Hand onto frame (BGR, same convention
    as draw_detections). Landmarks are normalized [0,1] → scaled to frame.shape.

    cv2 is imported inside the body so this module stays importable on a host
    without cv2 (it arrives via apt on the Pi only).
    """
    import cv2  # noqa: PLC0415 — deferred: not available on non-Pi hosts

    h, w = frame.shape[:2]
    for hand in hands:
        pts = [(int(x * w), int(y * h)) for (x, y) in hand.landmarks]
        if len(pts) < 21:  # guard: skip skeleton edges if landmarks are incomplete
            continue
        for a, b in HAND_CONNECTIONS:
            cv2.line(frame, pts[a], pts[b], (0, 255, 0), 2, cv2.LINE_AA)
        for (px, py) in pts:
            cv2.circle(frame, (px, py), 3, (0, 0, 255), -1, cv2.LINE_AA)
        x1, y1, _x2, _y2 = hand.box
        # Handedness (L/R) from the lite model is unreliable on this camera — show just
        # L/R re-enabled now that input is true-RGB + rotation-corrected (handedness
        # was only meaningless before because the model got color-swapped crops).
        label_text = getattr(hand, "identity", None) or f"{hand.handedness} {hand.score:.2f}"
        cv2.putText(
            frame, label_text, (int(x1 * w), max(int(y1 * h) - 8, 0)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA,
        )

    return frame
