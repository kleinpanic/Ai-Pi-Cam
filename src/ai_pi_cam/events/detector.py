import time
from enum import Enum, auto
from typing import Callable, List

from ai_pi_cam.detect.labels import Detection


class _State(Enum):
    IDLE = auto()
    COOLDOWN = auto()


class EventDetector:
    """
    Debounce + cooldown FSM that turns a stream of Detection[] frames into
    discrete fired events.

    States: IDLE → (N consecutive qualifying frames) → emit event → COOLDOWN
            COOLDOWN → (cooldown_seconds elapsed) → IDLE

    The clock is injectable so tests use a fake clock with no real sleeps.
    """

    def __init__(self, settings, clock: Callable[[], float] = time.time):
        self._settings = settings
        self._clock = clock
        self._state = _State.IDLE
        self._consecutive = 0
        self._fire_time: float | None = None

    def update(self, detections: List[Detection]) -> bool:
        """
        Process one frame of detections.
        Returns True if an event fired this call, False otherwise.
        """
        now = self._clock()

        if self._state is _State.COOLDOWN:
            if now - self._fire_time >= self._settings.event_cooldown_seconds:
                self._state = _State.IDLE
                self._consecutive = 0
            else:
                return False

        # IDLE state
        if self._qualifies(detections):
            self._consecutive += 1
        else:
            self._consecutive = 0

        if self._consecutive >= self._settings.event_min_frames:
            self._fire_time = now
            self._state = _State.COOLDOWN
            self._consecutive = 0
            return True

        return False

    def _qualifies(self, detections: List[Detection]) -> bool:
        if not detections:
            return False
        allowed = self._settings.detect_classes
        if not allowed:
            return True
        return any(d.label in allowed for d in detections)
