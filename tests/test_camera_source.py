import sys
import threading
import time

import numpy as np
import pytest

from ai_pi_cam.camera.source import CameraSource
from ai_pi_cam.config.settings import Settings


def _make_producer(shape=(480, 640, 3)):
    def producer():
        return np.zeros(shape, dtype="uint8")
    return producer


def _cleanup(cs):
    try:
        cs.stop()
    except Exception:
        pass


def test_import_no_picamera2():
    import ai_pi_cam.camera.source  # noqa: F401  (import side effects are the subject of this test)
    assert "picamera2" not in sys.modules


def test_single_instance_guard():
    s = Settings()
    cs = CameraSource(s, frame_producer=_make_producer())
    try:
        with pytest.raises(RuntimeError):
            CameraSource(s, frame_producer=_make_producer())
    finally:
        _cleanup(cs)


def test_put_and_get_via_producer():
    s = Settings()
    expected = np.full((480, 640, 3), 42, dtype="uint8")
    cs = CameraSource(s, frame_producer=lambda: expected.copy())
    try:
        cs.start()
        frame, fid, ts = cs.frame_buffer.get(0)
        assert fid >= 1
        assert frame.shape == expected.shape
    finally:
        _cleanup(cs)


def test_two_readers_get_newest():
    s = Settings()
    cs = CameraSource(s, frame_producer=_make_producer())
    results_a = []
    results_b = []
    stop = threading.Event()

    def reader(collected):
        last = 0
        while not stop.is_set():
            _, fid, _ = cs.frame_buffer.get(last)
            collected.append(fid)
            last = fid

    try:
        cs.start()
        ta = threading.Thread(target=reader, args=(results_a,))
        tb = threading.Thread(target=reader, args=(results_b,))
        ta.start()
        tb.start()
        time.sleep(0.5)
        # WR-01: stop the PRODUCER before asserting. The old test asserted both
        # readers ended on the SAME frame_id while frames were still being produced
        # — inherently racy (the two reader threads can be scheduled differently),
        # and it was the session-long "1 failed" noise.
        stop.set()
        cs.stop()
        # One post-stop wakeup so any reader parked in a blocking get() (whose
        # last_id already == newest) returns once, then re-checks `stop` and exits.
        # Without it the unbounded get() would never wake and the join() would leak
        # the thread (frame_buffer.get has no timeout — that's the web-fixer's BL-01).
        cs.frame_buffer.put(np.zeros((480, 640, 3), dtype="uint8"))
        ta.join(timeout=2.0)
        tb.join(timeout=2.0)
        assert not ta.is_alive() and not tb.is_alive(), "reader thread did not exit"
    finally:
        _cleanup(cs)

    assert len(results_a) >= 5, f"reader A only got {len(results_a)} frames"
    assert len(results_b) >= 5, f"reader B only got {len(results_b)} frames"
    # Each reader observes a STRICTLY-INCREASING id sequence: get(last) only returns
    # once frame_id > last, so it never repeats or rewinds. Ids MAY skip (a slow
    # reader sees only the newest, not every intermediate frame) — that's the "get
    # newest" contract, so we assert monotonicity, not gap-freeness. We do NOT
    # require both readers to end on the same id — scheduling differs.
    for name, results in (("A", results_a), ("B", results_b)):
        for prev, cur in zip(results, results[1:]):
            assert cur > prev, f"reader {name} not strictly increasing: {prev} -> {cur}"


def test_no_second_camera_open():
    # Covered by single-instance guard: only one CameraSource can be active.
    s = Settings()
    cs = CameraSource(s, frame_producer=_make_producer())
    try:
        assert CameraSource._active is True
        with pytest.raises(RuntimeError):
            CameraSource(s, frame_producer=_make_producer())
    finally:
        _cleanup(cs)
    assert CameraSource._active is False


def test_settings_resolution_used():
    s = Settings(resolution_main=(320, 240), resolution_lores=(160, 120))
    cs = CameraSource(s, frame_producer=lambda: np.zeros((240, 320, 3), dtype="uint8"))
    try:
        cs.start()
        # Give the loop one cycle
        _, fid, _ = cs.frame_buffer.get(0)
        assert fid >= 1
        assert cs.latest_lores is not None
    finally:
        _cleanup(cs)


def test_stop_clears_active():
    s = Settings()
    cs = CameraSource(s, frame_producer=_make_producer())
    cs.start()
    cs.stop()
    assert CameraSource._active is False
    # Second construction must now succeed
    cs2 = CameraSource(s, frame_producer=_make_producer())
    try:
        assert CameraSource._active is True
    finally:
        _cleanup(cs2)


# ---------------------------------------------------------------------------
# Clip API tests (Task 2 — TDD RED/GREEN)
# ---------------------------------------------------------------------------

def _make_mock_camera():
    """Return a MagicMock that looks enough like Picamera2 for clip tests."""
    from unittest.mock import MagicMock
    return MagicMock()


def test_start_clip_calls_start_recording(tmp_path):
    from unittest.mock import MagicMock, patch
    s = Settings()
    cs = CameraSource(s, frame_producer=_make_producer())
    try:
        mock_cam = _make_mock_camera()
        cs._camera = mock_cam

        mock_encoder_cls = MagicMock()
        mock_encoder = MagicMock()
        mock_encoder_cls.return_value = mock_encoder
        mock_file_output_cls = MagicMock()
        mock_file_output = MagicMock()
        mock_file_output_cls.return_value = mock_file_output

        with patch.dict("sys.modules", {
            "picamera2.encoders": type(sys)("picamera2.encoders"),
            "picamera2.outputs": type(sys)("picamera2.outputs"),
        }):
            import sys as _sys
            _sys.modules["picamera2.encoders"].H264Encoder = mock_encoder_cls
            _sys.modules["picamera2.outputs"].FfmpegOutput = mock_file_output_cls
            assert cs.start_clip(str(tmp_path / "out.mp4")) is True

        mock_cam.start_recording.assert_called_once()
        call_kwargs = mock_cam.start_recording.call_args
        assert call_kwargs.kwargs.get("name") == "main" or (
            len(call_kwargs.args) >= 1
        )
    finally:
        _cleanup(cs)


def test_stop_clip_calls_stop_encoder(tmp_path):
    import sys as _sys
    from unittest.mock import MagicMock, patch
    s = Settings()
    cs = CameraSource(s, frame_producer=_make_producer())
    try:
        mock_cam = _make_mock_camera()
        cs._camera = mock_cam

        mock_encoder_cls = MagicMock()
        mock_encoder = MagicMock()
        mock_encoder_cls.return_value = mock_encoder
        mock_file_output_cls = MagicMock()

        with patch.dict(_sys.modules, {
            "picamera2.encoders": type(_sys)("picamera2.encoders"),
            "picamera2.outputs": type(_sys)("picamera2.outputs"),
        }):
            _sys.modules["picamera2.encoders"].H264Encoder = mock_encoder_cls
            _sys.modules["picamera2.outputs"].FfmpegOutput = mock_file_output_cls
            cs.start_clip(str(tmp_path / "out.mp4"))
            cs.stop_clip()

        mock_cam.stop_encoder.assert_called_once_with(mock_encoder)
        assert cs._clip_encoder is None
    finally:
        _cleanup(cs)


def test_start_clip_noop_when_camera_none():
    s = Settings()
    cs = CameraSource(s, frame_producer=_make_producer())
    try:
        assert cs._camera is None
        # WR-03: no camera → start_clip is a no-op and must report it didn't start.
        assert cs.start_clip("/tmp/noop.mp4") is False
        assert cs._clip_encoder is None
    finally:
        _cleanup(cs)


def test_stop_clip_noop_when_no_clip_running():
    s = Settings()
    cs = CameraSource(s, frame_producer=_make_producer())
    try:
        cs.stop_clip()
        assert cs._clip_encoder is None
    finally:
        _cleanup(cs)


def test_no_double_encoder(tmp_path):
    import sys as _sys
    from unittest.mock import MagicMock, patch
    s = Settings()
    cs = CameraSource(s, frame_producer=_make_producer())
    try:
        mock_cam = _make_mock_camera()
        cs._camera = mock_cam

        mock_encoder_cls = MagicMock()
        mock_encoder_cls.return_value = MagicMock()
        mock_file_output_cls = MagicMock()

        with patch.dict(_sys.modules, {
            "picamera2.encoders": type(_sys)("picamera2.encoders"),
            "picamera2.outputs": type(_sys)("picamera2.outputs"),
        }):
            _sys.modules["picamera2.encoders"].H264Encoder = mock_encoder_cls
            _sys.modules["picamera2.outputs"].FfmpegOutput = mock_file_output_cls
            assert cs.start_clip(str(tmp_path / "first.mp4")) is True
            # WR-03: second call is a no-op (encoder already running) → returns False.
            assert cs.start_clip(str(tmp_path / "second.mp4")) is False

        mock_cam.start_recording.assert_called_once()
    finally:
        _cleanup(cs)


def test_start_clip_handles_start_recording_exception(tmp_path):
    # WR-04: start_recording raising must not wedge the recorder — start_clip
    # returns False and leaves _clip_encoder None (so retries are possible).
    import sys as _sys
    from unittest.mock import MagicMock, patch
    s = Settings()
    cs = CameraSource(s, frame_producer=_make_producer())
    try:
        mock_cam = _make_mock_camera()
        mock_cam.start_recording.side_effect = RuntimeError("encoder boom")
        cs._camera = mock_cam

        mock_encoder_cls = MagicMock()
        mock_encoder_cls.return_value = MagicMock()
        mock_file_output_cls = MagicMock()

        with patch.dict(_sys.modules, {
            "picamera2.encoders": type(_sys)("picamera2.encoders"),
            "picamera2.outputs": type(_sys)("picamera2.outputs"),
        }):
            _sys.modules["picamera2.encoders"].H264Encoder = mock_encoder_cls
            _sys.modules["picamera2.outputs"].FfmpegOutput = mock_file_output_cls
            assert cs.start_clip(str(tmp_path / "boom.mp4")) is False

        assert cs._clip_encoder is None
    finally:
        _cleanup(cs)
