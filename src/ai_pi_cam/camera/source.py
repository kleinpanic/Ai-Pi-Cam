import logging
import threading

from .frame_buffer import LatestFrame

log = logging.getLogger(__name__)


class CameraSource:
    _active = False
    _instance_lock = threading.Lock()

    def __init__(self, settings, frame_producer=None):
        with CameraSource._instance_lock:
            if CameraSource._active:
                raise RuntimeError("CameraSource already active")
            CameraSource._active = True

        self._settings = settings
        self._frame_producer = frame_producer
        self._frame_buffer = LatestFrame()
        self._latest_lores = None
        self._latest_main = None
        self._stop_event = threading.Event()
        self._thread = None
        self._camera = None
        self._clip_encoder = None

    @property
    def frame_buffer(self):
        return self._frame_buffer

    @property
    def latest_lores(self):
        return self._latest_lores

    @property
    def latest_main(self):
        return self._latest_main

    def start(self):
        self._stop_event.clear()
        if self._frame_producer is not None:
            self._thread = threading.Thread(target=self._run_synthetic, daemon=True)
        else:
            self._thread = threading.Thread(target=self._run_real, daemon=True)
        self._thread.start()

    def stop(self):
        try:
            self._stop_event.set()
            if self._thread is not None:
                self._thread.join(timeout=5.0)
                self._thread = None
            self._stop_real()
        finally:
            with CameraSource._instance_lock:
                CameraSource._active = False

    def _run_synthetic(self):
        interval = 1.0 / max(1, self._settings.preview_fps)
        while not self._stop_event.is_set():
            frame = self._frame_producer()
            self._frame_buffer.put(frame)
            self._latest_lores = frame
            self._latest_main = frame  # [BL-01] so hand mode works on the synthetic source
            self._stop_event.wait(interval)

    def _run_real(self):
        self._start_real()
        try:
            while not self._stop_event.is_set():
                main = self._camera.capture_array("main")
                lores = self._camera.capture_array("lores")
                self._frame_buffer.put(main)
                self._latest_lores = lores
                self._latest_main = main
        finally:
            self._stop_real()

    def _start_real(self):
        from picamera2 import Picamera2  # noqa: PLC0415 — Pi-only import

        w_main, h_main = self._settings.resolution_main
        w_lores, h_lores = self._settings.resolution_lores

        cam = Picamera2()
        # Adaptive exposure for varied environments: meter the CENTRE (the subject),
        # not the whole scene, so a bright window behind the user doesn't crush their
        # hands/face to a dark silhouette; +EV nudge brightens backlit foregrounds.
        # AE stays enabled, so it still adapts to dim and bright rooms automatically.
        ctrls = {"FrameRate": float(self._settings.preview_fps)}
        try:
            from libcamera import controls as _lc  # noqa: PLC0415 — Pi-only
            ctrls["AeEnable"] = True
            ctrls["AeMeteringMode"] = _lc.AeMeteringModeEnum.CentreWeighted
            ctrls["ExposureValue"] = float(getattr(self._settings, "exposure_ev", 0.7))
            # AWB explicit enable: ensures white-balance adapts to scene color temperature.
            # Without this, some libcamera versions may default AWB off, causing color casts.
            ctrls["AwbEnable"] = True
        except Exception:
            pass  # libcamera controls unavailable → fall back to default AE/AWB
        config = cam.create_video_configuration(
            main={"size": (w_main, h_main), "format": "RGB888"},
            lores={"size": (w_lores, h_lores), "format": "YUV420"},
            controls=ctrls,
        )
        cam.configure(config)
        cam.start()
        self._camera = cam

    def start_clip(self, path: str, bitrate: int = 1_000_000) -> bool:
        """Start recording a playable .mp4 clip. Returns True iff recording started."""
        if self._camera is None or self._clip_encoder is not None:
            return False
        # FfmpegOutput muxes H264 into a playable .mp4 container (raw .h264 from
        # FileOutput is not playable). Verified available against pinned picamera2
        # 0.3.34 on trixie; requires the `ffmpeg` apt package (see bootstrap_pi.sh).
        from picamera2.encoders import H264Encoder  # noqa: PLC0415 — Pi-only import
        from picamera2.outputs import FfmpegOutput  # noqa: PLC0415 — Pi-only import
        encoder = H264Encoder(bitrate)
        try:
            self._camera.start_recording(encoder, FfmpegOutput(path), name="main")
        except Exception:
            log.exception("start_clip failed for %s", path)
            return False
        self._clip_encoder = encoder
        return True

    def stop_clip(self) -> None:
        if self._camera is None or self._clip_encoder is None:
            return
        try:
            self._camera.stop_encoder(self._clip_encoder)
        except Exception:
            pass
        finally:
            self._clip_encoder = None

    def _stop_real(self):
        if self._camera is not None:
            self.stop_clip()
            try:
                self._camera.stop()
                self._camera.close()
            except Exception:
                pass
            finally:
                self._camera = None
