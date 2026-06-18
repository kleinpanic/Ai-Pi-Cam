import os
import re
import subprocess


def _detect_screen_size():
    """Return (w, h) of the primary X display via xrandr, or None if undetectable.
    Used to scale the preview to fill the panel exactly (no letterbox padding)."""
    try:
        out = subprocess.run(
            ["xrandr"], capture_output=True, text=True, timeout=3
        ).stdout
    except Exception:
        return None
    # the active mode is the line marked with '*'
    m = re.search(r"(\d+)x(\d+)\s+[\d.]+\*", out)
    if m:
        return (int(m.group(1)), int(m.group(2)))
    return None


class PreviewSink:
    """Display annotated frames in a cv2 window, guarded by headless flag and DISPLAY env var.

    When headless=True or DISPLAY is unset (SSH without X forwarding / service mode),
    show() and close() are no-ops — the detection loop continues running without a window.
    cv2 is imported inside the method body so the module remains importable on hosts
    where cv2 is not installed (it arrives via apt on the Pi only).
    """

    WINDOW_NAME = "Ai-Pi-Cam"

    def __init__(self, headless: bool, fullscreen: bool = True, on_tap=None):
        self._headless = headless
        self._fullscreen = fullscreen
        self._on_tap = on_tap  # callback(nx, ny) in normalized [0,1] window coords
        self._inited = False
        self._screen = None  # (w,h) target to fill the panel; resolved on first show
        self._disp_size = None  # (w,h) of the displayed image, for tap normalization

    def _active(self) -> bool:
        return not self._headless and bool(os.environ.get("DISPLAY"))

    def _mouse_cb(self, event, x, y, flags, param):
        import cv2  # noqa: PLC0415
        if event == cv2.EVENT_LBUTTONDOWN and self._on_tap and self._disp_size:
            dw, dh = self._disp_size
            if dw > 0 and dh > 0:
                self._on_tap(x / dw, y / dh)

    def resize_for_display(self, frame):
        """Resize frame to the detected display resolution if known.

        Called by _display_loop BEFORE draw_hud so the HUD geometry (font scale,
        panel/button rects) is computed at the real display size — fixes the DSI
        cut-off where draw_hud ran at 640x480 then the whole composited frame was
        upscaled, distorting the HUD. Returns the original frame unchanged when the
        screen size is not yet detected or already matches."""
        import cv2  # noqa: PLC0415
        if self._screen is not None and self._screen != (frame.shape[1], frame.shape[0]):
            return cv2.resize(frame, self._screen)
        return frame

    def show(self, frame) -> None:
        """Display frame in a cv2 window.
        No-op when headless=True or DISPLAY is not set.
        On the first frame, opens a resizable window and (by default) fullscreens it
        so the feed scales to fill the attached display — sized by the WM, which fixes
        overflow on small panels (e.g. the 800x480 DSI touchscreen)."""
        if not self._active():
            return
        import cv2  # noqa: PLC0415 — deferred: not available on non-Pi hosts
        if not self._inited:
            cv2.namedWindow(self.WINDOW_NAME, cv2.WINDOW_NORMAL)
            if self._fullscreen:
                cv2.setWindowProperty(
                    self.WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN
                )
                self._screen = _detect_screen_size()
            if self._on_tap is not None:
                cv2.setMouseCallback(self.WINDOW_NAME, self._mouse_cb)
            self._inited = True
        # Scale the frame to the panel size so the feed fills the whole screen
        # (no letterbox/white padding). Skip if screen size couldn't be detected.
        if self._screen is not None and (
            self._screen != (frame.shape[1], frame.shape[0])
        ):
            frame = cv2.resize(frame, self._screen)
        self._disp_size = (frame.shape[1], frame.shape[0])
        cv2.imshow(self.WINDOW_NAME, frame)
        cv2.waitKey(1)

    def close(self) -> None:
        """Destroy the preview window if it was opened."""
        if not self._active():
            return
        try:
            import cv2  # noqa: PLC0415
            cv2.destroyWindow(self.WINDOW_NAME)
        except Exception:
            pass
