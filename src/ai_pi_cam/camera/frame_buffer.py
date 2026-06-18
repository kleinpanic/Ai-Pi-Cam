import threading
import time


class LatestFrame:
    def __init__(self):
        self._frame = None
        self._frame_id = 0
        self._timestamp = 0.0
        self._cond = threading.Condition()

    @property
    def frame_id(self):
        with self._cond:
            return self._frame_id

    def put(self, frame):
        with self._cond:
            self._frame_id += 1
            self._frame = frame
            self._timestamp = time.monotonic()
            self._cond.notify_all()

    def get(self, last_id=0, timeout=None):
        """Return (frame, frame_id, timestamp) once a frame newer than last_id
        is available. If `timeout` (seconds) elapses first, return
        (None, last_id, timestamp) so callers can re-loop and notice a dead
        client instead of parking a worker thread forever (BL-01)."""
        with self._cond:
            if not self._cond.wait_for(lambda: self._frame_id > last_id, timeout):
                return None, last_id, self._timestamp
            return self._frame, self._frame_id, self._timestamp
