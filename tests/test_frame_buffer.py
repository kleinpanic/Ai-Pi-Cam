import sys
import threading
import time

import numpy as np
import pytest

from ai_pi_cam.camera.frame_buffer import LatestFrame


def test_put_increments_frame_id():
    buf = LatestFrame()
    assert buf.frame_id == 0
    buf.put(np.zeros((480, 640, 3), dtype="uint8"))
    assert buf.frame_id == 1
    buf.put(np.zeros((480, 640, 3), dtype="uint8"))
    assert buf.frame_id == 2


def test_get_returns_newest_frame():
    buf = LatestFrame()
    frame_a = np.full((480, 640, 3), 1, dtype="uint8")
    frame_b = np.full((480, 640, 3), 2, dtype="uint8")
    buf.put(frame_a)
    buf.put(frame_b)
    frame, fid, ts = buf.get(0)
    assert fid == 2
    assert np.array_equal(frame, frame_b)


def test_get_blocks_until_put():
    buf = LatestFrame()
    result = {}
    ready = threading.Event()

    def consumer():
        ready.set()
        frame, fid, ts = buf.get(0)
        result["fid"] = fid
        result["frame"] = frame

    t = threading.Thread(target=consumer)
    t.start()
    ready.wait()
    time.sleep(0.02)
    expected = np.full((480, 640, 3), 42, dtype="uint8")
    buf.put(expected)
    t.join(timeout=2.0)
    assert not t.is_alive(), "consumer thread did not unblock"
    assert result["fid"] == 1
    assert np.array_equal(result["frame"], expected)


def test_stale_drop():
    buf = LatestFrame()
    buf.put(np.full((480, 640, 3), 1, dtype="uint8"))
    buf.put(np.full((480, 640, 3), 2, dtype="uint8"))
    frame, fid, ts = buf.get(1)
    assert fid == 2


def test_monotonic_frame_id():
    buf = LatestFrame()
    ids = []
    for i in range(10):
        buf.put(np.zeros((480, 640, 3), dtype="uint8"))
        ids.append(buf.frame_id)
    assert ids == list(range(1, 11))


def test_timestamp_set():
    buf = LatestFrame()
    before = time.monotonic()
    buf.put(np.zeros((480, 640, 3), dtype="uint8"))
    _, _, ts = buf.get(0)
    after = time.monotonic()
    assert before <= ts <= after


def test_get_timeout_returns_none_without_advancing():
    """BL-01: get() with a timeout must return (None, last_id, ts) when no newer
    frame arrives, so a stream worker can re-loop instead of parking forever."""
    buf = LatestFrame()
    buf.put(np.full((4, 4, 3), 1, dtype="uint8"))
    # last_id == current frame_id (1): no newer frame, must time out
    start = time.monotonic()
    frame, fid, ts = buf.get(1, timeout=0.05)
    elapsed = time.monotonic() - start
    assert frame is None
    assert fid == 1, "stale/None return must not advance last_id"
    assert 0.04 <= elapsed < 1.0, f"get() did not honor timeout (elapsed {elapsed:.3f}s)"


def test_get_timeout_returns_frame_when_available():
    """get() with a timeout still returns the frame immediately if one is newer."""
    buf = LatestFrame()
    expected = np.full((4, 4, 3), 7, dtype="uint8")
    buf.put(expected)
    frame, fid, ts = buf.get(0, timeout=1.0)
    assert fid == 1
    assert np.array_equal(frame, expected)


def test_get_default_still_blocks():
    """Backward-compat: get(last_id) with no timeout keeps the blocking contract."""
    buf = LatestFrame()
    result = {}
    ready = threading.Event()

    def consumer():
        ready.set()
        result["fid"] = buf.get(0)[1]

    t = threading.Thread(target=consumer)
    t.start()
    ready.wait()
    time.sleep(0.02)
    assert "fid" not in result, "get() returned before any frame was put"
    buf.put(np.zeros((4, 4, 3), dtype="uint8"))
    t.join(timeout=2.0)
    assert result["fid"] == 1


@pytest.mark.perf
def test_two_concurrent_readers():
    buf = LatestFrame()
    received_a = []
    received_b = []
    stop = threading.Event()

    def producer():
        fid = 0
        while not stop.is_set():
            buf.put(np.zeros((480, 640, 3), dtype="uint8"))
            fid += 1
            time.sleep(1 / 50)

    def consumer(collected):
        last = 0
        while not stop.is_set():
            frame, fid, ts = buf.get(last)
            collected.append(fid)
            last = fid

    p = threading.Thread(target=producer)
    ca = threading.Thread(target=consumer, args=(received_a,))
    cb = threading.Thread(target=consumer, args=(received_b,))
    p.start()
    ca.start()
    cb.start()
    time.sleep(0.5)
    stop.set()
    # Unblock any waiting consumers after stop is set
    buf.put(np.zeros((480, 640, 3), dtype="uint8"))
    p.join(timeout=2.0)
    ca.join(timeout=2.0)
    cb.join(timeout=2.0)

    assert len(received_a) >= 5, f"consumer A only got {len(received_a)} frames"
    assert len(received_b) >= 5, f"consumer B only got {len(received_b)} frames"
    assert received_a[-1] == received_b[-1], "consumers did not end on same newest frame"


def test_no_picamera2_import():
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "frame_buffer_isolated",
        Path(__file__).parent.parent / "src" / "ai_pi_cam" / "camera" / "frame_buffer.py",
    )
    mod = importlib.util.module_from_spec(spec)
    before = set(sys.modules.keys())
    spec.loader.exec_module(mod)
    after = set(sys.modules.keys())
    new_modules = after - before
    picamera2_mods = [m for m in new_modules if "picamera2" in m or "libcamera" in m]
    assert picamera2_mods == [], f"unexpected imports: {picamera2_mods}"
