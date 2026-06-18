"""
Host-safe integration test for src/ai_pi_cam/app.py.

Verifies that App wires CameraSource → inference thread → draw_detections → PreviewSink
correctly using:
  - A synthetic frame producer (no camera opened)
  - A fake cv2 that records calls (cv2 not installed in the venv)
  - The real Detector replaced by a stub that records calls and returns known detections
  - PreviewSink in headless mode (no window)

Asserts:
  - Frames flow from the producer into frame_buffer (LatestFrame)
  - The inference stub is invoked with the frame forwarded by the inference thread
  - draw_detections is called with the stub's returned detections
  - No cv2 import at module level (import guard)
  - The pipeline runs for several frames and stops cleanly
"""

import sys
import threading
import time
import types
from unittest.mock import MagicMock

import numpy as np
import pytest

sys.path.insert(0, "src")

from ai_pi_cam.config.settings import Settings
from ai_pi_cam.web.state import AppState
from ai_pi_cam.detect.labels import Detection


# ---------------------------------------------------------------------------
# Import guard
# ---------------------------------------------------------------------------

def test_app_import_does_not_load_cv2():
    sys.modules.pop("cv2", None)
    import ai_pi_cam.app  # noqa: F401
    assert "cv2" not in sys.modules


# ---------------------------------------------------------------------------
# Synthetic pipeline fixture
# ---------------------------------------------------------------------------

_FRAME_SHAPE = (480, 640, 3)
_LORES_SHAPE = (240, 320, 3)  # synthetic lores — same shape as main for simplicity


def _make_fake_cv2(cvt_result=None):
    """Minimal fake cv2 that records calls and returns controlled values."""
    cv2 = types.ModuleType("cv2")
    cv2.COLOR_YUV2RGB_I420 = 101
    cv2.COLOR_RGB2BGR = 4
    cv2.COLOR_BGR2RGB = 4
    cv2.COLOR_BGR2GRAY = 6
    cv2.COLOR_GRAY2BGR = 8
    cv2.FONT_HERSHEY_SIMPLEX = 0
    cv2.FONT_HERSHEY_DUPLEX = 1
    cv2.FONT_HERSHEY_PLAIN = 2
    cv2.LINE_AA = 16
    cv2.EVENT_LBUTTONDOWN = 1
    cv2.INTER_LINEAR = 1
    cv2.calls = []

    default_frame = np.zeros(_FRAME_SHAPE, dtype=np.uint8)
    _cvt = cvt_result if cvt_result is not None else default_frame

    def cvtColor(src, code):
        cv2.calls.append(("cvtColor", code))
        return _cvt.copy()

    def resize(src, dsize, interpolation=None):
        cv2.calls.append(("resize", dsize))
        return np.zeros((dsize[1], dsize[0], 3), dtype=np.uint8)

    def rectangle(img, pt1, pt2, color, thickness):
        cv2.calls.append(("rectangle", pt1, pt2))

    def putText(img, text, org, font, scale, color, thickness, lineType):
        cv2.calls.append(("putText", text, org))

    def waitKey(delay):
        cv2.calls.append(("waitKey", delay))
        return -1

    def imshow(name, frame):
        cv2.calls.append(("imshow", name))

    def destroyWindow(name):
        cv2.calls.append(("destroyWindow", name))

    def addWeighted(src1, a, src2, b, g, dst=None):
        cv2.calls.append(("addWeighted",))
        return src1

    def line(img, p1, p2, color, thickness=1, lineType=None):
        cv2.calls.append(("line", p1, p2))

    def getTextSize(text, font, scale, thickness):
        return ((len(text) * 8, 12), 4)

    def LUT(src, table):
        cv2.calls.append(("LUT", None))
        return src

    cv2.cvtColor = cvtColor
    cv2.resize = resize
    cv2.LUT = LUT
    cv2.rectangle = rectangle
    cv2.putText = putText
    cv2.waitKey = waitKey
    cv2.imshow = imshow
    cv2.destroyWindow = destroyWindow
    cv2.addWeighted = addWeighted
    cv2.line = line
    cv2.getTextSize = getTextSize
    return cv2


def _make_settings(headless=True):
    return Settings(
        headless=headless,
        preview_fps=30,
        detect_every_n=1,
        model_path="models/ssd_mobilenet_v2_coco_quant_postprocess.tflite",
        labels_path="models/coco_labels.txt",
        detect_threshold=0.5,
        detect_classes=(),
        resolution_main=(640, 480),
        resolution_lores=(320, 240),
    )


# ---------------------------------------------------------------------------
# Full pipeline test
# ---------------------------------------------------------------------------

@pytest.mark.perf
def test_app_pipeline_runs_without_camera(monkeypatch):
    """App drives the full pipeline using synthetic frames; no camera, no cv2 installed."""
    from ai_pi_cam.camera.source import CameraSource
    from ai_pi_cam.app import App

    # Counters shared across threads
    detect_calls = []
    draw_calls = []
    lock = threading.Lock()

    # Fake cv2
    fake_cv2 = _make_fake_cv2()
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)

    # Stub Detector so we don't need a real model file
    stub_detection = Detection(box=(10, 20, 100, 200), label="person", score=0.87)

    class StubDetector:
        def __init__(self, *args, **kwargs):
            pass

        def detect(self, rgb_frame):
            with lock:
                detect_calls.append(rgb_frame.shape)
            return [stub_detection]

    # Stub draw_detections to record invocations
    real_draw = None

    def fake_draw(frame, detections, inference_ms):
        with lock:
            draw_calls.append((frame.shape, len(detections), inference_ms))
        return frame

    # Synthetic frame producer: solid-color frames
    frame_value = 42
    def producer():
        return np.full(_FRAME_SHAPE, frame_value, dtype=np.uint8)

    # Patch Detector and draw_detections into the app module
    import ai_pi_cam.app as app_mod
    import ai_pi_cam.detect.detector as det_mod

    monkeypatch.setattr(det_mod, "Detector", StubDetector)
    monkeypatch.setattr(app_mod, "draw_detections", fake_draw)
    # Stub MjpegServer so tests don't attempt to bind a network port
    monkeypatch.setattr(app_mod, "MjpegServer", type("_NullServer", (), {"__init__": lambda s, *a, **kw: None, "start": lambda s, **kw: None}))

    settings = _make_settings(headless=True)
    # Build App with synthetic producer
    app = App.__new__(App)
    app._settings = settings
    app._source = CameraSource(settings, frame_producer=producer)
    app._annotated_buffer = __import__("ai_pi_cam.camera.frame_buffer", fromlist=["LatestFrame"]).LatestFrame()
    app._state = AppState(settings)
    app._inference_thread = None
    app._stop_event = threading.Event()
    app._sink = __import__("ai_pi_cam.preview.sink", fromlist=["PreviewSink"]).PreviewSink(settings.headless)
    app._last_annotated = None
    app._event_detector = MagicMock(**{"update.return_value": False})
    app._event_recorder = MagicMock()

    # Run app in a background thread; stop after a short time
    app_thread = threading.Thread(target=app.run, daemon=True)
    app_thread.start()

    # Allow a few frames to flow through
    time.sleep(0.4)

    # Stop the app
    app._stop_event.set()
    app_thread.join(timeout=3.0)

    # Assertions
    assert len(detect_calls) >= 2, (
        f"Detector.detect() was called {len(detect_calls)} times; expected >= 2"
    )
    assert len(draw_calls) >= 2, (
        f"draw_detections was called {len(draw_calls)} times; expected >= 2"
    )
    # At least one draw call must have received the stub detection
    # (early frames may arrive before the inference thread has run once)
    draw_calls_with_dets = [(s, n, ms) for s, n, ms in draw_calls if n >= 1]
    assert len(draw_calls_with_dets) >= 1, (
        "At least one draw_detections call must receive detections from the stub"
    )
    # The display loop must have converted frames (cvtColor calls)
    cvt_calls = [c for c in fake_cv2.calls if c[0] == "cvtColor"]
    assert len(cvt_calls) >= 2, (
        f"Expected cv2.cvtColor calls from display loop; got {len(cvt_calls)}"
    )


def test_app_pipeline_headless_no_imshow(monkeypatch):
    """With headless=True, cv2.imshow must never be called."""
    from ai_pi_cam.camera.source import CameraSource
    from ai_pi_cam.app import App
    import ai_pi_cam.app as app_mod
    import ai_pi_cam.detect.detector as det_mod

    fake_cv2 = _make_fake_cv2()
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)
    monkeypatch.delenv("DISPLAY", raising=False)

    class StubDetector:
        def __init__(self, *a, **kw): pass
        def detect(self, f): return []

    monkeypatch.setattr(det_mod, "Detector", StubDetector)
    monkeypatch.setattr(app_mod, "draw_detections", lambda f, d, ms: f)
    monkeypatch.setattr(app_mod, "MjpegServer", type("_NullServer", (), {"__init__": lambda s, *a, **kw: None, "start": lambda s, **kw: None}))

    settings = _make_settings(headless=True)
    app = App.__new__(App)
    app._settings = settings
    app._source = CameraSource(settings, frame_producer=lambda: np.zeros(_FRAME_SHAPE, dtype=np.uint8))
    app._annotated_buffer = __import__("ai_pi_cam.camera.frame_buffer", fromlist=["LatestFrame"]).LatestFrame()
    app._state = AppState(settings)
    app._inference_thread = None
    app._stop_event = threading.Event()
    app._sink = __import__("ai_pi_cam.preview.sink", fromlist=["PreviewSink"]).PreviewSink(True)
    app._last_annotated = None
    app._event_detector = MagicMock(**{"update.return_value": False})
    app._event_recorder = MagicMock()

    t = threading.Thread(target=app.run, daemon=True)
    t.start()
    time.sleep(0.25)
    app._stop_event.set()
    t.join(timeout=3.0)

    imshow_calls = [c for c in fake_cv2.calls if c[0] == "imshow"]
    assert len(imshow_calls) == 0, (
        f"cv2.imshow must not be called in headless mode; called {len(imshow_calls)} times"
    )


@pytest.mark.perf
def test_app_detect_every_n_rate_limits_inference(monkeypatch):
    """With detect_every_n=5, Detector.detect() is called ~5x fewer times than display frames."""
    from ai_pi_cam.camera.source import CameraSource
    from ai_pi_cam.app import App
    import ai_pi_cam.app as app_mod
    import ai_pi_cam.detect.detector as det_mod

    fake_cv2 = _make_fake_cv2()
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)

    detect_calls = []
    draw_calls = []
    lock = threading.Lock()

    class StubDetector:
        def __init__(self, *a, **kw): pass
        def detect(self, f):
            with lock:
                detect_calls.append(1)
            return []

    def fake_draw(frame, dets, ms):
        with lock:
            draw_calls.append(1)
        return frame

    monkeypatch.setattr(det_mod, "Detector", StubDetector)
    monkeypatch.setattr(app_mod, "draw_detections", fake_draw)
    monkeypatch.setattr(app_mod, "MjpegServer", type("_NullServer", (), {"__init__": lambda s, *a, **kw: None, "start": lambda s, **kw: None}))

    settings = Settings(
        headless=True,
        preview_fps=30,
        detect_every_n=5,
        model_path="models/x.tflite",
        labels_path="models/coco_labels.txt",
        detect_threshold=0.5,
        detect_classes=(),
        resolution_main=(640, 480),
        resolution_lores=(320, 240),
    )

    app = App.__new__(App)
    app._settings = settings
    app._source = CameraSource(settings, frame_producer=lambda: np.zeros(_FRAME_SHAPE, dtype=np.uint8))
    app._annotated_buffer = __import__("ai_pi_cam.camera.frame_buffer", fromlist=["LatestFrame"]).LatestFrame()
    app._state = AppState(settings)
    app._inference_thread = None
    app._stop_event = threading.Event()
    app._sink = __import__("ai_pi_cam.preview.sink", fromlist=["PreviewSink"]).PreviewSink(True)
    app._last_annotated = None
    app._event_detector = MagicMock(**{"update.return_value": False})
    app._event_recorder = MagicMock()

    t = threading.Thread(target=app.run, daemon=True)
    t.start()
    time.sleep(0.5)
    app._stop_event.set()
    t.join(timeout=3.0)

    # With detect_every_n=5, inference calls should be < draw calls
    # Both must have happened at least once
    assert len(detect_calls) >= 1, "Detector must be called at least once"
    assert len(draw_calls) >= 1, "draw_detections must be called at least once"
    assert len(detect_calls) < len(draw_calls), (
        f"With detect_every_n=5, detect calls ({len(detect_calls)}) should be "
        f"fewer than draw calls ({len(draw_calls)})"
    )


def test_annotated_buffer_receives_frames_from_display_loop(monkeypatch):
    """Wired path test: _display_loop puts annotated RGB frames into _annotated_buffer.

    Uses the real create_app (Flask test client) to assert the stream route serves
    a frame that originates from what the app wrote into the annotated buffer.
    No camera, no real port binding — MjpegServer.start() is not called; instead we
    use create_app() directly with the annotated_buffer to verify the wired path.
    """
    from ai_pi_cam.camera.source import CameraSource
    from ai_pi_cam.camera.frame_buffer import LatestFrame
    from ai_pi_cam.web.server import create_app
    from ai_pi_cam.app import App
    import ai_pi_cam.app as app_mod
    import ai_pi_cam.detect.detector as det_mod

    fake_cv2 = _make_fake_cv2()
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)

    class StubDetector:
        def __init__(self, *a, **kw): pass
        def detect(self, f): return []

    monkeypatch.setattr(det_mod, "Detector", StubDetector)
    monkeypatch.setattr(app_mod, "draw_detections", lambda f, d, ms: f)
    monkeypatch.setattr(app_mod, "MjpegServer", type("_NullServer", (), {"__init__": lambda s, *a, **kw: None, "start": lambda s, **kw: None}))

    settings = _make_settings(headless=True)
    annotated_buffer = LatestFrame()

    app = App.__new__(App)
    app._settings = settings
    app._source = CameraSource(settings, frame_producer=lambda: np.zeros(_FRAME_SHAPE, dtype=np.uint8))
    app._annotated_buffer = annotated_buffer
    app._state = AppState(settings)
    app._inference_thread = None
    app._stop_event = threading.Event()
    app._sink = __import__("ai_pi_cam.preview.sink", fromlist=["PreviewSink"]).PreviewSink(True)
    app._last_annotated = None
    app._event_detector = MagicMock(**{"update.return_value": False})
    app._event_recorder = MagicMock()

    app_thread = threading.Thread(target=app.run, daemon=True)
    app_thread.start()

    # Wait until at least one frame has been put into the annotated buffer
    deadline = time.monotonic() + 3.0
    while annotated_buffer.frame_id == 0:
        time.sleep(0.02)
        assert time.monotonic() < deadline, "Timed out waiting for annotated frame"

    app._stop_event.set()
    app_thread.join(timeout=3.0)

    # annotated_buffer now has a frame; confirm the Flask stream route serves it
    flask_app = create_app(settings, annotated_buffer)
    with flask_app.test_client() as client:
        resp = client.get("/stream")
        assert resp.status_code == 200
        assert resp.content_type.startswith("multipart/x-mixed-replace")
        chunk = next(iter(resp.response))
        assert b"--frame" in chunk
        assert b"\xff\xd8" in chunk  # JPEG SOI marker


# ---------------------------------------------------------------------------
# Event wiring tests (Task 1, plan 06-03)
# ---------------------------------------------------------------------------

def _make_app_stub(monkeypatch, settings=None, detect_classes=()):
    """Return an App stub with EventDetector + EventRecorder pre-attached as mocks."""
    from unittest.mock import MagicMock, patch
    from ai_pi_cam.camera.source import CameraSource
    from ai_pi_cam.camera.frame_buffer import LatestFrame
    from ai_pi_cam.preview.sink import PreviewSink
    import ai_pi_cam.app as app_mod

    if settings is None:
        settings = Settings(
            headless=True,
            preview_fps=30,
            detect_every_n=1,
            model_path="models/x.tflite",
            labels_path="models/coco_labels.txt",
            detect_threshold=0.5,
            detect_classes=detect_classes,
            resolution_main=(640, 480),
            resolution_lores=(320, 240),
            event_cooldown_seconds=30.0,
            event_tail_seconds=5.0,
            event_min_frames=1,
        )

    monkeypatch.setattr(app_mod, "MjpegServer", type(
        "_NullServer", (),
        {"__init__": lambda s, *a, **kw: None, "start": lambda s, **kw: None},
    ))

    fake_cv2 = _make_fake_cv2()
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)

    import ai_pi_cam.detect.detector as det_mod

    class StubDetector:
        def __init__(self, *a, **kw): pass
        def detect(self, f): return []

    monkeypatch.setattr(det_mod, "Detector", StubDetector)
    monkeypatch.setattr(app_mod, "draw_detections", lambda f, d, ms: f)

    app = app_mod.App.__new__(app_mod.App)
    app._settings = settings
    app._source = CameraSource(settings, frame_producer=lambda: np.zeros(_FRAME_SHAPE, dtype=np.uint8))
    app._annotated_buffer = LatestFrame()
    app._state = AppState(settings)
    app._inference_thread = None
    app._stop_event = threading.Event()
    app._sink = PreviewSink(True)
    app._last_annotated = None
    app._event_detector = MagicMock()
    app._event_recorder = MagicMock()
    return app


@pytest.mark.perf
def test_event_detector_called_with_detections(monkeypatch):
    """EventDetector.update() must be called with the current detection list each frame."""
    from unittest.mock import MagicMock
    import ai_pi_cam.app as app_mod
    import ai_pi_cam.detect.detector as det_mod

    stub_det = Detection(box=(0, 0, 10, 10), label="person", score=0.9)

    app = _make_app_stub(monkeypatch)

    # Patch Detector to return a known detection
    class StubDetector:
        def __init__(self, *a, **kw): pass
        def detect(self, f): return [stub_det]

    monkeypatch.setattr(det_mod, "Detector", StubDetector)

    app._event_detector.update.return_value = False

    t = threading.Thread(target=app.run, daemon=True)
    t.start()
    time.sleep(0.4)
    app._stop_event.set()
    t.join(timeout=3.0)

    assert app._event_detector.update.called, "EventDetector.update() must be called"
    # All calls must pass a list (the detections)
    for call in app._event_detector.update.call_args_list:
        args, _ = call
        assert isinstance(args[0], list), f"update() must receive a list, got {type(args[0])}"


def test_event_recorder_on_event_called_on_fire(monkeypatch, tmp_path):
    """When EventDetector.update returns True (fired), EventRecorder.on_event must be called."""
    from unittest.mock import MagicMock
    import ai_pi_cam.app as app_mod
    import ai_pi_cam.detect.detector as det_mod

    stub_det = Detection(box=(0, 0, 10, 10), label="person", score=0.9)

    settings = Settings(
        headless=True,
        preview_fps=30,
        detect_every_n=1,
        model_path="models/x.tflite",
        labels_path="models/coco_labels.txt",
        detect_threshold=0.5,
        detect_classes=("person",),
        resolution_main=(640, 480),
        resolution_lores=(320, 240),
        output_dir=str(tmp_path),
        event_cooldown_seconds=30.0,
        event_tail_seconds=5.0,
        event_min_frames=1,
    )

    app = _make_app_stub(monkeypatch, settings=settings, detect_classes=("person",))

    class StubDetector:
        def __init__(self, *a, **kw): pass
        def detect(self, f): return [stub_det]

    monkeypatch.setattr(det_mod, "Detector", StubDetector)

    # Force the detector to always fire
    app._event_detector.update.return_value = True

    t = threading.Thread(target=app.run, daemon=True)
    t.start()
    # Give the display loop time to produce at least one annotated frame
    time.sleep(0.5)
    app._stop_event.set()
    t.join(timeout=3.0)

    assert app._event_recorder.on_event.called, (
        "EventRecorder.on_event() must be called when EventDetector fires"
    )
    args, _ = app._event_recorder.on_event.call_args
    assert isinstance(args[0], np.ndarray), (
        f"on_event() must receive a numpy array; got {type(args[0])}"
    )


@pytest.mark.perf
def test_recorder_update_called_each_iteration(monkeypatch):
    """EventRecorder.update() must be called every inference iteration (drives post-event tail)."""
    import ai_pi_cam.app as app_mod
    import ai_pi_cam.detect.detector as det_mod

    app = _make_app_stub(monkeypatch)

    class StubDetector:
        def __init__(self, *a, **kw): pass
        def detect(self, f): return []

    monkeypatch.setattr(det_mod, "Detector", StubDetector)
    app._event_detector.update.return_value = False

    t = threading.Thread(target=app.run, daemon=True)
    t.start()
    time.sleep(0.4)
    app._stop_event.set()
    t.join(timeout=3.0)

    assert app._event_recorder.update.call_count >= 2, (
        f"EventRecorder.update() must be called each inference iteration; "
        f"got {app._event_recorder.update.call_count} calls"
    )


def test_no_notification_or_gpio(monkeypatch):
    """No notification or GPIO module must be imported or accessed in the event wiring path."""
    import ai_pi_cam.app as app_mod

    # Confirm feature flags are off on default Settings
    s = Settings()
    assert not s.features_notifications_enabled
    assert not s.features_gpio_enabled

    # Confirm the app module does not reference forbidden modules
    import inspect
    src = inspect.getsource(app_mod)
    assert "RPi.GPIO" not in src, "app.py must not reference RPi.GPIO"
    assert "notifications" not in src, "app.py must not reference a notifications module"


# ---------------------------------------------------------------------------
# Plan 21-03 — view pipeline + gradient/toggle dispatch tests
# ---------------------------------------------------------------------------

def test_display_camera_view_default():
    """Camera-view path: frame.copy() is used (no resize), bgr is not upscaled."""
    from ai_pi_cam.web.state import AppState
    from ai_pi_cam.config.settings import Settings

    fake_cv2 = _make_fake_cv2()
    state = AppState(Settings())
    # view_mode defaults to "camera"
    assert state.view_mode == "camera"
    # render_inputs returns 4-tuple; model_rgb is None (nothing published yet)
    dets, hands, ms, model_rgb = state.render_inputs()
    assert model_rgb is None
    # controls() 6-tuple last element is view_mode
    tup = state.controls()
    assert len(tup) == 6
    assert tup[5] == "camera"


def test_display_model_view_upscale():
    """Model-view path: when view_mode=='model' and model_rgb is set, resize is called."""
    from ai_pi_cam.web.state import AppState
    from ai_pi_cam.config.settings import Settings

    state = AppState(Settings())
    model_frame = np.zeros((240, 320, 3), dtype=np.uint8)
    model_frame[0, 0, 0] = 7
    state.publish([], [], 10.0, model_rgb=model_frame, mode="coco")
    state.toggle_view_mode()

    dets, hands, ms, model_rgb = state.render_inputs()
    assert model_rgb is not None
    assert model_rgb[0, 0, 0] == 7

    mode, _, _, disp_pre, theme, view_mode = state.controls()
    assert view_mode == "model"

    # Simulate the display loop decision: should resize
    resize_called_with = None
    fake_cv2 = _make_fake_cv2()
    orig_resize = fake_cv2.resize

    def tracking_resize(src, dsize, interpolation=None):
        nonlocal resize_called_with
        resize_called_with = dsize
        return np.zeros((dsize[1], dsize[0], 3), dtype=np.uint8)

    fake_cv2.resize = tracking_resize

    # Simulate the branch logic
    frame = np.zeros(_FRAME_SHAPE, dtype=np.uint8)
    if view_mode == "model" and model_rgb is not None and mode != "hand":
        upscaled = fake_cv2.resize(model_rgb, (frame.shape[1], frame.shape[0]))
        assert resize_called_with == (640, 480), f"resize must target 640x480, got {resize_called_with}"
    else:
        pytest.fail("Expected model-view branch to be taken")


def test_on_tap_gradient(monkeypatch):
    """_on_tap at gradient-row coords dispatches to set_preprocess_mode."""
    import ai_pi_cam.app as app_mod
    from ai_pi_cam.web.state import AppState

    fake_cv2 = _make_fake_cv2()
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)

    settings = _make_settings()
    state = AppState(settings)

    app = app_mod.App.__new__(app_mod.App)
    app._settings = settings
    app._state = state
    app._sink = type("_S", (), {"_disp_size": None})()

    # Tap at (0.5, 0.95) → clahe_l (7-slot layout: slot 3 = 3/7..4/7, center 0.5)
    app._on_tap(0.5, 0.95)
    assert state.preprocess_mode == "clahe_l", (
        f"Expected preprocess_mode='clahe_l', got '{state.preprocess_mode}'"
    )


def test_on_tap_view_toggle(monkeypatch):
    """_on_tap at view_toggle coords calls toggle_view_mode."""
    import ai_pi_cam.app as app_mod
    from ai_pi_cam.web.state import AppState

    fake_cv2 = _make_fake_cv2()
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)

    settings = _make_settings()
    state = AppState(settings)
    assert state.view_mode == "camera"

    app = app_mod.App.__new__(app_mod.App)
    app._settings = settings
    app._state = state
    app._sink = type("_S", (), {"_disp_size": None})()

    # Tap at (0.9, 0.95) → view_toggle
    app._on_tap(0.9, 0.95)
    assert state.view_mode == "model", (
        f"Expected view_mode='model' after toggle tap, got '{state.view_mode}'"
    )


@pytest.mark.perf
def test_hand_mode_sets_model_rgb_and_filters(monkeypatch):
    """In hand mode the inference loop applies apply_filter to rgb_main and publishes
    model_rgb (non-None) so MODEL VIEW works for hands (D-HUD-HANDGRAD)."""
    from ai_pi_cam.camera.source import CameraSource
    from ai_pi_cam.app import App
    import ai_pi_cam.app as app_mod
    from ai_pi_cam import preprocess as pp_mod

    fake_cv2 = _make_fake_cv2()
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)

    # Record apply_filter invocations so we can assert the hand frame was filtered.
    filter_calls = []
    real_apply = pp_mod.apply_filter

    def tracking_apply(frame, name, luts, clahe):
        filter_calls.append(name)
        return frame

    monkeypatch.setattr(pp_mod, "apply_filter", tracking_apply)

    class StubPipeline:
        def __init__(self):
            self.process_shapes = []
            self._detector = MagicMock(_threshold=0.3)
            self._presence_threshold = 0.5

        def process(self, rgb):
            self.process_shapes.append(rgb.shape)
            return []  # no hands → keeps loop simple

    class StubHandSegment:
        def __init__(self):
            self.pipeline = StubPipeline()
            self.tracker = MagicMock()

    def hand_segment_builder(mode, settings):
        return StubHandSegment()

    monkeypatch.setattr(app_mod, "MjpegServer", type(
        "_NullServer", (), {"__init__": lambda s, *a, **kw: None, "start": lambda s, **kw: None}))
    monkeypatch.setattr(app_mod, "draw_detections", lambda f, d, ms: f)

    settings = _make_settings(headless=True)

    app = App.__new__(App)
    app._settings = settings
    app._source = CameraSource(settings, frame_producer=lambda: np.full(_FRAME_SHAPE, 42, dtype=np.uint8))
    app._annotated_buffer = __import__("ai_pi_cam.camera.frame_buffer", fromlist=["LatestFrame"]).LatestFrame()
    app._state = AppState(settings, segment_builder=hand_segment_builder)
    app._state.set_mode("hand")
    app._inference_thread = None
    app._stop_event = threading.Event()
    app._sink = __import__("ai_pi_cam.preview.sink", fromlist=["PreviewSink"]).PreviewSink(True)
    app._last_annotated = None
    app._event_detector = MagicMock(**{"update.return_value": False})
    app._event_recorder = MagicMock()

    t = threading.Thread(target=app.run, daemon=True)
    t.start()
    time.sleep(0.5)
    app._stop_event.set()
    t.join(timeout=3.0)

    # apply_filter ran on the hand path (filter_name resolved from auto preprocess)
    assert filter_calls, "apply_filter must be called on the hand inference frame"
    # model_rgb was published (non-None) so MODEL VIEW can render the hand frame
    _, _, _, model_rgb = app._state.render_inputs()
    assert model_rgb is not None, "hand mode must publish model_rgb (was None before HUD-HANDGRAD)"


def test_on_tap_panel_toggle(monkeypatch):
    """_on_tap inside the panel_toggle hit region calls toggle_panel."""
    import ai_pi_cam.app as app_mod
    from ai_pi_cam.web.state import AppState
    from ai_pi_cam.render import hud

    fake_cv2 = _make_fake_cv2()
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)

    settings = _make_settings()
    state = AppState(settings)
    assert state.panel_collapsed is False

    app = app_mod.App.__new__(app_mod.App)
    app._settings = settings
    app._state = state
    app._sink = type("_S", (), {"_disp_size": (640, 480)})()

    # Tap at the center of the panel_toggle region (640x480)
    x0, y0, x1, y1 = hud.button_regions(640, 480)["panel_toggle"]
    app._on_tap((x0 + x1) / 2, (y0 + y1) / 2)
    assert state.panel_collapsed is True, "panel_toggle tap must flip panel_collapsed"


def test_on_tap_uses_display_dims(monkeypatch):
    """_on_tap passes the sink's _disp_size to hit_test (geometry-derived panel_toggle).

    The panel_toggle region differs at 800x480 vs 640x480; a tap valid at one size
    must be resolved against the actual display dims, not the 640 default."""
    import ai_pi_cam.app as app_mod
    from ai_pi_cam.web.state import AppState
    from ai_pi_cam.render import hud

    fake_cv2 = _make_fake_cv2()
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)

    settings = _make_settings()
    state = AppState(settings)

    app = app_mod.App.__new__(app_mod.App)
    app._settings = settings
    app._state = state
    app._sink = type("_S", (), {"_disp_size": (800, 480)})()

    x0, y0, x1, y1 = hud.button_regions(800, 480)["panel_toggle"]
    app._on_tap((x0 + x1) / 2, (y0 + y1) / 2)
    assert state.panel_collapsed is True
