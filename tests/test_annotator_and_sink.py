"""
Host-safe tests for render/annotator.py and preview/sink.py.

These tests run without cv2 (not installed in the venv; arrives via apt on Pi only).
They cover:
  - import guards (cv2 must NOT be imported at module level)
  - PreviewSink decision logic (headless / DISPLAY guard) — pure env/flag logic, no cv2
  - draw_detections pure-logic helpers: box coordinate passing and label formatting
    are verified via monkey-patching the cv2 calls so the test does not need the real lib
"""

import os
import sys
import types

import numpy as np
import pytest

sys.path.insert(0, "src")


# ---------------------------------------------------------------------------
# Import guard tests — cv2 must not be pulled in at module level
# ---------------------------------------------------------------------------

def test_annotator_import_does_not_load_cv2():
    """Importing annotator.py must not bring cv2 into sys.modules."""
    sys.modules.pop("cv2", None)
    import ai_pi_cam.render.annotator  # noqa: F401
    assert "cv2" not in sys.modules


def test_sink_import_does_not_load_cv2():
    """Importing preview/sink.py must not bring cv2 into sys.modules."""
    sys.modules.pop("cv2", None)
    import ai_pi_cam.preview.sink  # noqa: F401
    assert "cv2" not in sys.modules


# ---------------------------------------------------------------------------
# PreviewSink decision logic — no cv2 needed
# ---------------------------------------------------------------------------

from ai_pi_cam.preview.sink import PreviewSink  # noqa: E402


def test_sink_headless_true_is_noop(monkeypatch):
    """headless=True → show() must return without touching cv2."""
    monkeypatch.setenv("DISPLAY", ":0")  # DISPLAY present but headless overrides
    s = PreviewSink(headless=True)
    assert not s._active()
    s.show(None)  # must not raise


def test_sink_no_display_is_noop(monkeypatch):
    """DISPLAY unset → show() must return without touching cv2, even if headless=False."""
    monkeypatch.delenv("DISPLAY", raising=False)
    s = PreviewSink(headless=False)
    assert not s._active()
    s.show(None)  # must not raise


def test_sink_active_when_display_set_and_not_headless(monkeypatch):
    """headless=False + DISPLAY set → _active() is True (would open window on Pi)."""
    monkeypatch.setenv("DISPLAY", ":0")
    s = PreviewSink(headless=False)
    assert s._active()


def test_sink_close_noop_when_headless(monkeypatch):
    monkeypatch.setenv("DISPLAY", ":0")
    s = PreviewSink(headless=True)
    s.close()  # must not raise


def test_sink_close_noop_when_no_display(monkeypatch):
    monkeypatch.delenv("DISPLAY", raising=False)
    s = PreviewSink(headless=False)
    s.close()  # must not raise


# ---------------------------------------------------------------------------
# resize_for_display — pre-HUD resize so HUD geometry is computed at display res
# ---------------------------------------------------------------------------

def test_resize_for_display_noop_when_screen_unknown():
    """No screen detected → resize_for_display returns the frame unchanged (no cv2 call)."""
    s = PreviewSink(headless=True)
    assert s._screen is None
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    out = s.resize_for_display(frame)
    assert out is frame


def test_resize_for_display_resizes_to_screen(monkeypatch):
    """Screen known and != frame size → resize_for_display calls cv2.resize(frame, screen)."""
    calls = []
    fake_cv2 = types.ModuleType("cv2")

    def resize(src, dsize, interpolation=None):
        calls.append(dsize)
        return np.zeros((dsize[1], dsize[0], 3), dtype=np.uint8)

    fake_cv2.resize = resize
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)

    s = PreviewSink(headless=True)
    s._screen = (800, 480)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    out = s.resize_for_display(frame)
    assert calls == [(800, 480)], f"expected one resize to (800,480), got {calls}"
    assert out.shape == (480, 800, 3)


def test_resize_for_display_noop_when_already_screen_size(monkeypatch):
    """Frame already at screen size → no resize (show() would otherwise double-resize)."""
    calls = []
    fake_cv2 = types.ModuleType("cv2")

    def resize(src, dsize, interpolation=None):
        calls.append(dsize)
        return src

    fake_cv2.resize = resize
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)

    s = PreviewSink(headless=True)
    s._screen = (640, 480)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    out = s.resize_for_display(frame)
    assert calls == [], "no resize expected when frame already matches screen"
    assert out is frame


# ---------------------------------------------------------------------------
# draw_detections logic — monkey-patch cv2 to avoid the real library
# ---------------------------------------------------------------------------

from ai_pi_cam.detect.labels import Detection  # noqa: E402
from ai_pi_cam.render.annotator import draw_detections  # noqa: E402


def _make_fake_cv2():
    """Return a minimal fake cv2 module that records calls."""
    cv2 = types.ModuleType("cv2")
    cv2.FONT_HERSHEY_SIMPLEX = 0
    cv2.LINE_AA = 16
    cv2.calls = []

    def rectangle(img, pt1, pt2, color, thickness):
        cv2.calls.append(("rectangle", pt1, pt2, color, thickness))

    def putText(img, text, org, font, scale, color, thickness, lineType):
        cv2.calls.append(("putText", text, org))

    cv2.rectangle = rectangle
    cv2.putText = putText
    return cv2


def test_draw_detections_box_coords(monkeypatch):
    """draw_detections scales NORMALIZED Detection.box to the frame's pixel size."""
    fake_cv2 = _make_fake_cv2()
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)

    frame = np.zeros((480, 640, 3), dtype=np.uint8)  # h=480, w=640
    # normalized box → expect pixel coords scaled to the frame
    det = Detection(box=(0.1, 0.2, 0.5, 0.8), label="person", score=0.87)
    draw_detections(frame, [det], inference_ms=0)

    rect_calls = [c for c in fake_cv2.calls if c[0] == "rectangle"]
    assert len(rect_calls) == 1
    _, pt1, pt2, color, _ = rect_calls[0]
    assert pt1 == (int(0.1 * 640), int(0.2 * 480))  # (64, 96)
    assert pt2 == (int(0.5 * 640), int(0.8 * 480))  # (320, 384)
    assert color == (0, 255, 0)


def test_draw_detections_label_format(monkeypatch):
    """draw_detections formats label text as 'label score_2dp'."""
    fake_cv2 = _make_fake_cv2()
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)

    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    det = Detection(box=(5, 30, 80, 150), label="cat", score=0.923)
    draw_detections(frame, [det], inference_ms=0)

    text_calls = [c for c in fake_cv2.calls if c[0] == "putText"]
    assert any(c[1] == "cat 0.92" for c in text_calls)


def test_draw_detections_overlay_present(monkeypatch):
    """draw_detections renders the fps overlay when inference_ms > 0."""
    fake_cv2 = _make_fake_cv2()
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)

    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    draw_detections(frame, [], inference_ms=50.0)

    text_calls = [c for c in fake_cv2.calls if c[0] == "putText"]
    # Overlay placed at (10, 24)
    assert any(c[2] == (10, 24) for c in text_calls)
    # Text includes "ms" and "fps"
    overlay_texts = [c[1] for c in text_calls if c[2] == (10, 24)]
    assert any("ms" in t and "fps" in t for t in overlay_texts)


def test_draw_detections_no_overlay_when_zero_ms(monkeypatch):
    """No overlay putText when inference_ms == 0."""
    fake_cv2 = _make_fake_cv2()
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)

    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    draw_detections(frame, [], inference_ms=0)

    assert not fake_cv2.calls, "no cv2 calls expected for empty detections + zero ms"


def test_draw_detections_returns_frame(monkeypatch):
    """draw_detections returns the (modified) frame array."""
    fake_cv2 = _make_fake_cv2()
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)

    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    result = draw_detections(frame, [], inference_ms=0)
    assert result is frame


def test_draw_multiple_detections(monkeypatch):
    """draw_detections draws a box for each detection."""
    fake_cv2 = _make_fake_cv2()
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)

    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    dets = [
        Detection(box=(0, 0, 50, 50), label="dog", score=0.9),
        Detection(box=(100, 100, 200, 200), label="car", score=0.75),
    ]
    draw_detections(frame, dets, inference_ms=30.0)

    rect_calls = [c for c in fake_cv2.calls if c[0] == "rectangle"]
    assert len(rect_calls) == 2
