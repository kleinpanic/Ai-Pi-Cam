import threading
import time

from .camera.frame_buffer import LatestFrame
from .camera.source import CameraSource
from .config.settings import Settings
from .events.detector import EventDetector
from .events.recorder import EventRecorder
from .integrations import CloudUploader, GpioTrigger, Notifier
from .preview.sink import PreviewSink
from .render import hud
from .render.annotator import draw_detections, draw_hands
from .web.server import MjpegServer
from .web.state import AppState


class App:
    def __init__(self, settings: Settings):
        self._settings = settings
        self._source = CameraSource(settings)
        self._annotated_buffer = LatestFrame()
        self._state = AppState(settings)
        self._inference_thread = None
        self._stop_event = threading.Event()
        self._sink = PreviewSink(settings.headless, on_tap=self._on_tap)
        self._last_annotated = None
        self._event_detector = EventDetector(settings)
        self._event_recorder = EventRecorder(settings, self._source)

    def _on_tap(self, nx, ny):
        """Touchscreen tap on the preview → dispatch to mode, gradient, view-toggle, or panel-toggle."""
        # hit_test must use the DISPLAY dims (panel_toggle region is geometry-derived
        # from w,h) so taps map to the same rects draw_hud rendered at display res.
        disp = getattr(self._sink, "_disp_size", None) if hasattr(self, "_sink") else None
        w_disp, h_disp = disp if disp else (640, 480)
        key = hud.hit_test(nx, ny, w_disp, h_disp)
        if key is None:
            return
        if key in AppState.VALID_MODES:
            self._state.set_mode(key)
        elif key in hud.GRADIENT_MODES:
            self._state.set_preprocess_mode(key)
        elif key == "view_toggle":
            self._state.toggle_view_mode()
        elif key == "panel_toggle":
            self._state.toggle_panel()

    def run(self):
        MjpegServer(self._settings, self._annotated_buffer, self._state).start(daemon=True)
        print(f"[web] control panel → http://{self._settings.web_host}:{self._settings.web_port}/")
        self._source.start()
        # Trigger initial segment load before inference thread starts; the thread will
        # spin on active_segment_snapshot() for ~100-200 ms while the background loader
        # runs, showing "LOADING <MODE>" on the HUD briefly.
        self._state.start_initial_load()
        self._inference_thread = threading.Thread(target=self._inference_loop, daemon=True)
        self._inference_thread.start()
        try:
            self._display_loop()
        finally:
            self._stop_event.set()
            import numpy as np  # noqa: PLC0415
            h, w = self._settings.resolution_main[1], self._settings.resolution_main[0]
            self._source.frame_buffer.put(np.zeros((h, w, 3), dtype="uint8"))
            self._annotated_buffer.put(np.zeros((h, w, 3), dtype="uint8"))
            self._source.stop()
            self._sink.close()
            # C-1: join any in-flight background segment loaders so a slow daemon
            # loader is not left running untracked past shutdown.
            self._state.join_loaders()

    def _inference_loop(self):
        import cv2  # noqa: PLC0415 — Pi-only; deferred so host tests don't need cv2
        from . import preprocess  # noqa: PLC0415
        from .detect.detector import COCO_ANIMAL_CLASSES  # noqa: PLC0415

        luts = {
            "brighten":      preprocess.build_gamma_lut(self._settings.preprocess_gamma_brighten),
            "darken":        preprocess.build_gamma_lut(self._settings.preprocess_gamma_darken),
            "strong_bright": preprocess.build_gamma_lut(2.5),
            "strong_dark":   preprocess.build_gamma_lut(0.35),
        }
        # CLAHE is opt-in (rarely selected); cv2.createCLAHE is absent in the host-test
        # cv2 stub. Build it lazily on first actual clahe_l use, not at startup — so the
        # default (gamma/auto) path never touches createCLAHE.
        clahe_obj = None
        frame_counter = 0
        last_lores = None
        while not self._stop_event.is_set():
            # Read active segment each tick — MUST NOT be cached in a local before the loop.
            # Holding a local reference to seg would keep the old segment's refcount > 0,
            # preventing release even after AppState swaps to a new segment. (RESEARCH.md Pitfall 1)
            seg, loading = self._state.active_segment_snapshot()
            if seg is None or loading:
                self._stop_event.wait(0.01)
                continue
            # C-2: a mode switch may have re-activated a cached segment whose trackers
            # carry stale IDs. The switch thread deferred the reset to us (the only
            # thread that calls update()) so reset()/update() never overlap on one
            # tracker. Perform the deferred reset here, before this tick uses seg.
            if self._state.take_pending_reset(seg):
                self._state._reset_segment_trackers(seg)

            lores = self._source.latest_lores
            if lores is None:
                self._stop_event.wait(0.01)
                continue
            if lores is last_lores:
                self._stop_event.wait(0.001)
                continue
            last_lores = lores
            frame_counter += 1
            if frame_counter % self._settings.detect_every_n != 0:
                continue

            mode, det_th, hand_th, pre_mode, _, _ = self._state.controls()
            # Apply live-tunable thresholds. The user-facing "hand" control drives the
            # PRESENCE gate (the real "is this a hand" decision); palm recall is kept
            # generous so candidate hands aren't dropped before the presence check. [BL-02]
            #
            # H-1: write thresholds ONLY to `seg`, the segment snapshotted at the top of
            # this tick and held as a local ref for the whole tick. The inference loop is
            # the sole owner of these writes; a concurrent mode swap cannot redirect them
            # into an evicting segment because `seg` is pinned for this iteration (its
            # refcount stays > 0 until the next active_segment_snapshot()). The writes are
            # idempotent per-tick scalars, so a stale-by-one-tick seg is harmless.
            if hasattr(seg, "pipeline"):
                seg.pipeline._detector._threshold = 0.3
                seg.pipeline._presence_threshold = hand_th
            elif hasattr(seg, "detector"):
                seg.detector._threshold = det_th

            rgb = cv2.cvtColor(lores, cv2.COLOR_YUV2RGB_I420)  # lores YUV420 → RGB
            if pre_mode == "auto":
                mean_g, _ = preprocess.compute_luma_stat(rgb)
            else:
                mean_g = 0  # unused; select_filter returns pre_mode unchanged for non-auto
            filter_name = preprocess.select_filter(
                mean_g, pre_mode,
                self._settings.preprocess_auto_low,
                self._settings.preprocess_auto_high,
            )
            if filter_name == "clahe_l" and clahe_obj is None:
                clahe_obj = cv2.createCLAHE(
                    clipLimit=self._settings.preprocess_clahe_clip,
                    tileGridSize=(self._settings.preprocess_clahe_tile, self._settings.preprocess_clahe_tile),
                )
            rgb = preprocess.apply_filter(rgb, filter_name, luts, clahe_obj)
            model_rgb = rgb  # snapshot before detector modifies anything
            t0 = time.perf_counter()
            detections = None
            hands = None
            event_dets = None  # raw pre-tracker labels for EventDetector (BL-01)
            if mode in ("coco", "people", "animal"):
                detections = seg.detector.detect(rgb)
                if mode == "people":  # people mode = person class only
                    raw_people = [d for d in detections if d.label == "person"]
                    event_dets = raw_people  # BL-01: pass raw "person" labels to event FSM
                    detections = seg.person_tracker.update(raw_people, rgb)
                elif mode == "animal":
                    # Animals run on the full-res main frame — the lores 320x240 downscale
                    # squashes a rotated/sideways cat into person:0.50 (wrong class win).
                    # At 640x480 the same cat scores cat:0.62 and passes threshold (ANI-RES).
                    # picamera2 "RGB888" delivers BGR; convert to true RGB before detect —
                    # same pattern as hand branch (swapped channels → scores ~0.1, ANI-RES pitfall 1).
                    main_bgr = self._source.latest_main
                    if main_bgr is None:
                        detections = []  # WR-04: fall through to publish() — do NOT continue
                    else:
                        animal_rgb = cv2.cvtColor(main_bgr, cv2.COLOR_BGR2RGB)
                        detections = seg.detector.detect(animal_rgb)
                        detections = [d for d in detections if d.label in COCO_ANIMAL_CLASSES]
            if mode == "face":
                # Faces run on the SAME lores→RGB frame as coco — a face is large
                # enough to survive the downscale (unlike a hand). FaceTracker assigns
                # stable per-session ordinal IDs (face-1, face-2, ...) before publish;
                # rgb is passed so the tracker can compute 16x16 patch descriptors for
                # re-acquisition. Both detector and tracker use the same lores→RGB frame.
                raw = seg.detector.detect(rgb)
                event_dets = raw  # BL-01: pass raw face labels to event FSM
                detections = seg.tracker.update(raw, rgb)
            if mode == "hand":
                # Hands run on the full-res main frame — a hand is too small at lores.
                # picamera2 "RGB888" actually delivers BGR channel order, so convert to
                # true RGB before the detector — else the palm model sees swapped colors
                # and scores ~0.1 instead of ~0.7 (the live "no hands" bug).
                main_bgr = self._source.latest_main
                if main_bgr is not None:
                    rgb_main = cv2.cvtColor(main_bgr, cv2.COLOR_BGR2RGB)
                    # Apply the selected gradient to the hand inference frame so the
                    # CV-transform experiment surface (HUD-HANDGRAD) works for hands too.
                    # filter_name + clahe_obj were resolved above the mode dispatch; the
                    # clahe_l lazy-init already ran when filter_name=="clahe_l".
                    rgb_main = preprocess.apply_filter(rgb_main, filter_name, luts, clahe_obj)
                    hands = seg.pipeline.process(rgb_main)
                    if hands:
                        hands = seg.tracker.update(hands, rgb_main)
                    model_rgb = rgb_main  # expose filtered hand frame for MODEL VIEW
                else:
                    hands = []
                    model_rgb = None
            ms = (time.perf_counter() - t0) * 1000
            self._state.publish(detections, hands, ms, model_rgb=model_rgb, mode=mode)

            # Event FSM consumes raw pre-tracker detections so detect_classes filters
            # on original COCO labels ("person", not "person-1"). (BL-01)
            ev_input = event_dets if event_dets is not None else (detections or [])
            fired = self._event_detector.update(ev_input)
            if fired and self._last_annotated is not None:
                self._event_recorder.on_event(self._last_annotated)
                event_label = detections[0].label if detections else "event"
                snapshot_hint = f"{self._settings.output_dir}latest.jpg"
                Notifier.notify(event_label, snapshot_hint, self._settings)
                CloudUploader.upload(snapshot_hint, self._settings)
                GpioTrigger.trigger(event_label, self._settings)
            elif self._event_detector._qualifies(ev_input):
                # EVT-03: subject still in frame during the post-event tail —
                # push the deadline so the clip keeps recording (no-op if not recording).
                self._event_recorder.note_activity()
            self._event_recorder.update()

    def _display_loop(self):
        import cv2  # noqa: PLC0415 — Pi-only; deferred so host tests don't need cv2
        from . import preprocess  # noqa: PLC0415

        disp_luts = {
            "brighten": preprocess.build_gamma_lut(self._settings.preprocess_gamma_brighten),
            "darken": preprocess.build_gamma_lut(self._settings.preprocess_gamma_darken),
        }
        min_interval = 1.0 / max(1, getattr(self._settings, "preview_fps", 15))
        last_show = 0.0
        last_id = 0
        last_theme = None
        while not self._stop_event.is_set():
            frame, last_id, _ = self._source.frame_buffer.get(last_id)
            if self._stop_event.is_set():
                break
            now = time.perf_counter()
            if now - last_show < min_interval:
                continue
            last_show = now
            try:
                dets, hands, ms, model_rgb = self._state.render_inputs()
                mode, _, _, disp_pre, theme, view_mode = self._state.controls()
                fps = (1000.0 / ms) if ms > 0 else 0.0
                # VIEW-DIAG: display was always raw camera by default (preprocess_display_filter=False
                # in settings, no preprocess: section in config.yaml). The "color enhancements got
                # removed" report was a web-panel session reset — inference gradient does not affect
                # the camera view. Model-view (below) shows the actual filtered lores frame for
                # diagnostic A/B comparison.
                #
                # BLUE CAST FIX: picamera2 "RGB888" delivers BGR byte order in memory despite the
                # format name. The prior cv2.cvtColor(frame, COLOR_RGB2BGR) treated BGR as RGB and
                # swapped R↔B, producing a blue skin cast. The frame is already BGR — no conversion
                # needed for the clean camera view path. See TROUBLESHOOTING.md §7.
                if view_mode == "model" and model_rgb is not None:
                    upscaled = cv2.resize(model_rgb, (frame.shape[1], frame.shape[0]),
                                          interpolation=cv2.INTER_LINEAR)
                    bgr = cv2.cvtColor(upscaled, cv2.COLOR_RGB2BGR)
                    # model frame is already filtered; skip display-filter branch
                else:
                    bgr = frame.copy()  # frame is already BGR (picamera2 RGB888 = BGR in memory)
                    if disp_pre == "grayscale":
                        # Display-only B&W: gray the camera image but draw boxes/HUD in color on
                        # top. NEVER touches the inference frame (RGB-trained models) — grayscale
                        # is a no-op in apply_filter; this is purely the preview/stream aesthetic.
                        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                        bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
                    elif self._settings.preprocess_display_filter:
                        if disp_pre not in ("clahe_l", "none", "auto"):
                            bgr = preprocess.apply_filter(bgr, disp_pre, disp_luts, None)
                annotated = draw_detections(bgr, dets, 0)  # boxes only; HUD shows fps
                if hands:
                    annotated = draw_hands(annotated, hands)
                if theme != last_theme:
                    hud.set_palette(theme)
                    last_theme = theme
                # Resize to the DISPLAY resolution BEFORE draw_hud so HUD geometry is
                # computed at display res (fixes DSI 800px cut-off — D-HUD-DSI). show()
                # then no-ops its own resize since the frame already matches _screen.
                annotated = self._sink.resize_for_display(annotated)
                annotated = hud.draw_hud(annotated, mode, fps, dets, hands,
                                         preprocess_mode=disp_pre, view_mode=view_mode,
                                         model_loading=self._state.model_loading_snapshot(),
                                         panel_collapsed=self._state.panel_state())
                self._sink.show(annotated)
                annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                self._annotated_buffer.put(annotated_rgb)
                self._last_annotated = annotated_rgb
            except Exception as exc:  # one bad frame must not kill the preview/web stream
                print(f"[display] frame error: {exc!r}")
