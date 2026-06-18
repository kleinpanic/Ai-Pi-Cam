import re
import time
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from ai_pi_cam.events.recorder import EventRecorder
from ai_pi_cam.config.settings import Settings


def _make_settings(tmp_path):
    return Settings(output_dir=str(tmp_path), event_tail_seconds=5.0)


def _make_recorder(tmp_path, clock=None):
    s = _make_settings(tmp_path)
    camera = MagicMock()
    camera.start_clip = MagicMock()
    camera.stop_clip = MagicMock()
    kw = {"clock": clock} if clock is not None else {}
    return EventRecorder(s, camera, **kw), camera


def _black_frame():
    return np.zeros((480, 640, 3), dtype=np.uint8)


def test_snapshot_written(tmp_path):
    rec, _ = _make_recorder(tmp_path)
    rec.on_event(_black_frame())
    jpgs = list(tmp_path.glob("*.jpg"))
    assert len(jpgs) == 1
    with open(jpgs[0], "rb") as f:
        assert f.read(2) == b"\xff\xd8"


def test_snapshot_filename_is_timestamped(tmp_path):
    rec, _ = _make_recorder(tmp_path)
    rec.on_event(_black_frame())
    jpgs = list(tmp_path.glob("*.jpg"))
    assert len(jpgs) == 1
    # 14-digit timestamp + "_" + 6-digit sub-second (WR-05 collision fix).
    assert re.match(r"^\d{14}_\d{6}\.jpg$", jpgs[0].name)


def test_snapshot_creates_output_dir(tmp_path):
    sub = tmp_path / "events" / "captures"
    s = Settings(output_dir=str(sub), event_tail_seconds=5.0)
    camera = MagicMock()
    camera.start_clip = MagicMock()
    camera.stop_clip = MagicMock()
    rec = EventRecorder(s, camera)
    assert not sub.exists()
    rec.on_event(_black_frame())
    assert sub.exists()
    assert len(list(sub.glob("*.jpg"))) == 1


def test_clip_started_on_event(tmp_path):
    rec, camera = _make_recorder(tmp_path)
    rec.on_event(_black_frame())
    camera.start_clip.assert_called_once()
    call_args = camera.start_clip.call_args[0]
    assert call_args[0].endswith(".mp4")


def test_clip_stops_after_tail(tmp_path):
    t = [0.0]
    clock = lambda: t[0]
    rec, camera = _make_recorder(tmp_path, clock=clock)

    t[0] = 0.0
    rec.on_event(_black_frame())

    t[0] = 2.0
    rec.update()
    camera.stop_clip.assert_not_called()

    t[0] = 6.0
    rec.update()
    camera.stop_clip.assert_called_once()


def test_no_double_start(tmp_path):
    t = [0.0]
    clock = lambda: t[0]
    rec, camera = _make_recorder(tmp_path, clock=clock)

    t[0] = 0.0
    rec.on_event(_black_frame())

    t[0] = 1.0
    rec.on_event(_black_frame())

    camera.start_clip.assert_called_once()


def test_note_activity_extends_tail(tmp_path):
    # WR-02 / EVT-03: continued detection should push the tail deadline out.
    t = [0.0]
    clock = lambda: t[0]
    rec, camera = _make_recorder(tmp_path, clock=clock)

    t[0] = 0.0
    rec.on_event(_black_frame())  # tail_deadline = 5.0

    # At t=4 a fresh detection arrives; tail should extend to 4 + 5 = 9.
    t[0] = 4.0
    rec.note_activity()

    # Original deadline (5.0) would have stopped the clip; extended one must not.
    t[0] = 6.0
    rec.update()
    camera.stop_clip.assert_not_called()

    # Past the extended deadline (9.0) it finally stops.
    t[0] = 9.5
    rec.update()
    camera.stop_clip.assert_called_once()


def test_note_activity_noop_when_not_recording(tmp_path):
    rec, _ = _make_recorder(tmp_path)
    assert rec._recording is False
    rec.note_activity()  # must not raise / must not start recording
    assert rec._recording is False
    assert rec._tail_deadline is None


def test_no_recording_state_when_start_clip_noop(tmp_path):
    # WR-03: start_clip returning falsy (no camera) must NOT enter recording state,
    # else update() would later call stop_clip on a clip that never started.
    s = _make_settings(tmp_path)
    camera = MagicMock()
    camera.start_clip = MagicMock(return_value=False)
    camera.stop_clip = MagicMock()
    rec = EventRecorder(s, camera)

    rec.on_event(_black_frame())

    assert rec._recording is False
    assert rec._tail_deadline is None
    # Snapshot is still written even though the clip didn't start.
    assert len(list(tmp_path.glob("*.jpg"))) == 1
    rec.update()
    camera.stop_clip.assert_not_called()
