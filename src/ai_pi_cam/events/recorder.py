import logging
import pathlib
import time
from datetime import datetime

import numpy as np
from PIL import Image

log = logging.getLogger(__name__)


class EventRecorder:
    def __init__(self, settings, camera_source, clock=time.time):
        self._settings = settings
        self._camera_source = camera_source
        self._clock = clock
        self._output_dir = pathlib.Path(settings.output_dir).resolve()
        self._recording = False
        self._tail_deadline = None

    def on_event(self, annotated_frame: np.ndarray) -> None:
        if self._recording:
            return
        self._output_dir.mkdir(parents=True, exist_ok=True)
        # Sub-second (%f) granularity so two events in the same wall-clock second
        # don't collide and overwrite each other's snapshot/clip.
        ts = datetime.fromtimestamp(self._clock()).strftime("%Y%m%d%H%M%S_%f")
        snapshot_path = self._output_dir / (ts + ".jpg")
        Image.fromarray(annotated_frame).save(str(snapshot_path))
        # .mp4 (FfmpegOutput) — raw .h264 from FileOutput is not playable.
        clip_path = self._output_dir / (ts + ".mp4")
        started = self._camera_source.start_clip(str(clip_path))
        if not started:
            # No camera / encoder busy: don't claim we're recording, or update()
            # would later call stop_clip() against a clip that never started.
            log.warning("start_clip returned no-op; not entering recording state")
            return
        self._recording = True
        self._tail_deadline = self._clock() + self._settings.event_tail_seconds

    def note_activity(self) -> None:
        """Extend the post-event tail while detections persist (EVT-03)."""
        if not self._recording:
            return
        self._tail_deadline = self._clock() + self._settings.event_tail_seconds

    def update(self) -> None:
        if not self._recording:
            return
        if self._clock() >= self._tail_deadline:
            self._camera_source.stop_clip()
            self._recording = False
            self._tail_deadline = None
