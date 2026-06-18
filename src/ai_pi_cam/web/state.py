import threading


class AppState:
    """Shared, mutable runtime state between the inference/display loops and the
    web control panel. The web API mutates mode/thresholds; the inference loop
    reads them each tick and writes back detections/hands/timing for the UI to poll.
    All access is guarded by a single lock — fields are small scalars/short lists."""

    VALID_MODES = ("coco", "hand", "people", "face", "animal")
    VALID_PREPROCESS_MODES = (
        "none", "auto", "gamma_brighten", "gamma_darken", "clahe_l", "grayscale",
        "gamma_strong_bright", "gamma_strong_dark", "sat_boost", "hist_eq",
        "otsu_thresh", "canny_edge",
    )
    VALID_HUD_THEMES = ("phosphor", "amber", "mono")

    def __init__(self, settings, segment_builder=None):
        self._lock = threading.Lock()
        self._settings = settings
        self.mode = settings.detect_mode if settings.detect_mode in self.VALID_MODES else "coco"
        self.det_threshold = float(settings.detect_threshold)
        self.hand_threshold = float(settings.hand_threshold)
        self.detections = []   # list[Detection]
        self.hands = []        # list[Hand]
        self.inference_ms = 0.0
        self.preprocess_mode = (
            settings.preprocess_mode
            if settings.preprocess_mode in self.VALID_PREPROCESS_MODES
            else "auto"
        )
        self.hud_theme = (
            settings.hud_theme
            if settings.hud_theme in self.VALID_HUD_THEMES
            else "phosphor"
        )
        self.view_mode = "camera"
        self.panel_collapsed = False
        self._model_frame = None   # numpy ndarray | None; 320x240 uint8 RGB copy
        self.model_loading: bool = False
        self._active_segment = None
        self._load_thread: threading.Thread | None = None
        # C-1: monotonic generation counter bumped under _lock on every mode switch.
        # A background loader captures its gen at launch and only activates/caches if
        # it is still the current generation — so a slow stale load cannot overwrite a
        # newer active segment or evict it from the cache.
        self._load_gen = 0
        # C-1: in-flight loader threads, joined on shutdown so a slow daemon loader
        # is not left untracked when two rapid set_mode calls race.
        self._inflight = set()  # set[threading.Thread]
        # C-2: ids of segments whose stateful trackers must be reset by the inference
        # loop the next time it observes them — reset is deferred to the single thread
        # that calls update() so reset()/update() never run concurrently on one tracker.
        self._pending_reset = set()  # set[int] of id(segment)

        # Deferred import of segment helpers to keep this module importable without LiteRT
        if segment_builder is not None:
            self._segment_builder = segment_builder
        else:
            from ..detect.segments import _build_segment  # noqa: PLC0415
            self._segment_builder = _build_segment

        from ..detect.segments import ModelCache, _SEGMENT_KEY  # noqa: PLC0415
        self._cache = ModelCache(max_size=2)
        self._SEGMENT_KEY = _SEGMENT_KEY

    # --- inference loop writers -------------------------------------------------
    def publish(self, detections, hands, inference_ms, model_rgb=None, *, mode):
        with self._lock:
            # TOCTOU guard: an inference tick that STARTED in a prior mode can finish
            # (~200ms later, after a slow pipeline.process) AFTER the user switched mode
            # and set_mode() cleared the lists. Without this check publish() would
            # re-populate the cleared hands/detections → stale artifacts bleed into the
            # new mode (e.g. a "LEFT HAND" lingering in OBJECTS). Drop the stale tick.
            if mode != self.mode:
                return
            if detections is not None:
                self.detections = detections
            if hands is not None:
                self.hands = hands
            self.inference_ms = inference_ms
            if model_rgb is not None:
                import numpy as _np  # deferred — avoid module-level numpy dependency
                self._model_frame = _np.array(model_rgb, copy=True)

    def controls(self):
        """Snapshot of the live-tunable controls for the inference and display loops."""
        with self._lock:
            return self.mode, self.det_threshold, self.hand_threshold, self.preprocess_mode, self.hud_theme, self.view_mode

    def render_inputs(self):
        """Snapshot of what the display loop draws."""
        with self._lock:
            return list(self.detections), list(self.hands), self.inference_ms, self._model_frame

    def start_initial_load(self):
        """Trigger a background load for the current mode if no segment is loaded yet.
        Called by App.run() before the inference thread starts. Unlike set_mode() this
        is not a no-op when mode matches — it checks the segment is actually present."""
        with self._lock:
            if self._active_segment is not None or self.model_loading:
                return  # already loaded or loading
            mode = self.mode
            self.model_loading = True
            gen = self._bump_gen_locked()
            self._spawn_loader_locked(mode, gen)

    def _bump_gen_locked(self):
        """Advance the load generation and return the new value. Caller holds _lock."""
        self._load_gen += 1
        return self._load_gen

    def _spawn_loader_locked(self, mode, gen):
        """Start a background loader for (mode, gen) and track it. Caller holds _lock."""
        t = threading.Thread(target=self._load_segment, args=(mode, gen), daemon=True)
        self._load_thread = t
        self._inflight.add(t)
        t.start()

    def join_loaders(self, timeout=2.0):
        """Join all in-flight loader threads (shutdown). Safe to call repeatedly."""
        with self._lock:
            threads = list(self._inflight)
        for t in threads:
            t.join(timeout=timeout)

    def active_segment_snapshot(self):
        """Return (active_segment, model_loading) under lock."""
        with self._lock:
            return self._active_segment, self.model_loading

    def model_loading_snapshot(self):
        """Return current model_loading bool under lock."""
        with self._lock:
            return self.model_loading

    # --- web API mutators -------------------------------------------------------
    def set_mode(self, mode):
        if mode not in self.VALID_MODES:
            return False
        with self._lock:
            if mode == self.mode:
                return True  # no-op: already in this mode (loading or loaded)
            self.mode = mode
            self.detections = []
            self.hands = []
            self._model_frame = None
            # C-1: bump the generation for every switch — this both invalidates any
            # in-flight loader from a prior mode and gives a new loader its gen tag.
            gen = self._bump_gen_locked()
            seg_key = self._SEGMENT_KEY[mode]
            cached = self._cache.get(seg_key)
            if cached is not None:
                self._active_segment = cached
                # C-2: defer the tracker reset to the inference loop (single update()
                # thread) instead of reset()-ing here, where the loop may be mid-update
                # on the same tracker → list-changed-size / ID corruption.
                self._mark_pending_reset_locked(cached)
                self.model_loading = False
                return True
            # Cache miss: start background load
            self.model_loading = True
            self._active_segment = None
            self._spawn_loader_locked(mode, gen)
        return True

    def _mark_pending_reset_locked(self, seg):
        """Flag a segment so the inference loop resets its trackers next tick. Caller
        holds _lock. Uses id() because segment objects aren't hashable by value."""
        self._pending_reset.add(id(seg))

    def take_pending_reset(self, seg):
        """Called by the inference loop with the segment it is about to use. If that
        segment was flagged for reset, clear the flag and return True so the LOOP
        performs reset() — keeping reset()/update() on one thread (C-2)."""
        if seg is None:
            return False
        with self._lock:
            if id(seg) in self._pending_reset:
                self._pending_reset.discard(id(seg))
                return True
        return False

    def _reset_segment_trackers(self, seg):
        """Reset stateful pure-Python tracker objects on a segment so stale IDs
        from the previous session do not bleed into the re-activated one.
        Uses hasattr guards so MagicMock stubs in tests don't need reset() defined.

        C-2: this runs ONLY on the inference-loop thread (via take_pending_reset) or
        before the loop exists (initial load), never concurrently with update()."""
        if hasattr(seg, "person_tracker") and hasattr(seg.person_tracker, "reset"):
            seg.person_tracker.reset()
        if hasattr(seg, "tracker") and hasattr(seg.tracker, "reset"):
            seg.tracker.reset()

    def _load_segment(self, mode, gen):
        """Background thread: construct segment and activate it if still the current gen."""
        try:
            seg = self._segment_builder(mode, self._settings)
        except Exception as exc:  # noqa: BLE001
            print(f"[state] segment build failed for mode={mode!r}: {exc!r}")
            with self._lock:
                if gen == self._load_gen:
                    self.model_loading = False
                self._inflight.discard(threading.current_thread())
            return
        seg_key = self._SEGMENT_KEY[mode]
        with self._lock:
            self._inflight.discard(threading.current_thread())
            # C-1: stale-load guard by generation, not mode. A same-mode re-switch
            # (or a later switch back) bumps the gen, so an old loader that finishes
            # late must NOT activate, and must NOT put() into the shared cache where
            # an eviction could drop the live _active_segment.
            if gen != self._load_gen:
                return
            self._cache.put(seg_key, seg)
            self._active_segment = self._cache.get(seg_key)
            # seg is freshly built here (loaders only run on cache-miss), so no
            # inference tick can be mid-update on it yet — resetting inline is safe
            # and avoids a deferred-reset round-trip through the loop.
            self._reset_segment_trackers(self._active_segment)
            self.model_loading = False

    def set_preprocess_mode(self, mode):
        if mode not in self.VALID_PREPROCESS_MODES:
            return False
        with self._lock:
            self.preprocess_mode = mode
        return True

    def set_hud_theme(self, theme):
        if theme not in self.VALID_HUD_THEMES:
            return False
        with self._lock:
            self.hud_theme = theme
        return True

    def toggle_view_mode(self):
        with self._lock:
            self.view_mode = "model" if self.view_mode == "camera" else "camera"

    def toggle_panel(self):
        with self._lock:
            self.panel_collapsed = not self.panel_collapsed

    def panel_state(self):
        with self._lock:
            return self.panel_collapsed

    def set_threshold(self, target, value):
        try:
            v = max(0.05, min(0.95, float(value)))
        except (TypeError, ValueError):
            return False
        with self._lock:
            if target == "hand":
                self.hand_threshold = v
            elif target == "det":
                self.det_threshold = v
            else:
                return False
        return True

    # --- web API reader ---------------------------------------------------------
    def snapshot(self):
        with self._lock:
            fps = (1000.0 / self.inference_ms) if self.inference_ms > 0 else 0.0
            return {
                "mode": self.mode,
                "det_threshold": round(self.det_threshold, 2),
                "hand_threshold": round(self.hand_threshold, 2),
                "inference_ms": round(self.inference_ms, 1),
                "fps": round(fps, 1),
                "preprocess_mode": self.preprocess_mode,
                "hud_theme": self.hud_theme,
                "detections": [
                    {"label": d.label, "score": round(float(d.score), 2)}
                    for d in self.detections
                ],
                "hands": [
                    {"handedness": h.handedness, "score": round(float(h.score), 2)}
                    for h in self.hands
                ],
                "view_mode": self.view_mode,
                "model_loading": self.model_loading,
                "panel_collapsed": self.panel_collapsed,
            }
