import io
import os
import threading

from flask import Flask, Response, jsonify, request
from PIL import Image

from ..camera.frame_buffer import LatestFrame
from ..config.settings import Settings

_PANEL_PATH = os.path.join(os.path.dirname(__file__), "control_panel.html")

# Minimal fallback page (also used when the panel file is missing).
_FALLBACK_HTML = """\
<!DOCTYPE html><html><head><title>Ai-Pi-Cam</title></head>
<body style="margin:0;background:#000"><img src="/stream" style="width:100%"></body></html>
"""


def _index_html():
    try:
        with open(_PANEL_PATH, encoding="utf-8") as f:
            return f.read()
    except OSError:
        return _FALLBACK_HTML


_STREAM_GET_TIMEOUT = 1.0  # seconds; bounds the wait so a stalled producer
# does not park a stream worker forever and a disconnected client's next yield
# can fail and unwind the thread (BL-01).


def _generate(frame_buffer: LatestFrame):
    last_id = 0
    while True:
        frame, new_id, _ = frame_buffer.get(last_id, timeout=_STREAM_GET_TIMEOUT)
        # On timeout get() returns (None, last_id, ts); skip without advancing or
        # encoding so we neither busy-encode a stale frame (WR-02) nor crash on
        # a None frame. The loop re-waits, and a dead client's next yield fails.
        if frame is None or new_id == last_id:
            continue
        last_id = new_id
        buf = io.BytesIO()
        Image.fromarray(frame).convert("RGB").save(buf, format="JPEG", quality=85)
        jpeg_bytes = buf.getvalue()
        yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg_bytes + b"\r\n"


def _json_body():
    """Request JSON as a dict; anything else (missing, malformed, a list) is {}."""
    data = request.get_json(silent=True)
    return data if isinstance(data, dict) else {}


def create_app(settings: Settings, frame_buffer: LatestFrame, state=None) -> Flask:
    app = Flask(__name__)

    @app.route("/stream")
    def stream():
        return Response(
            _generate(frame_buffer),
            mimetype="multipart/x-mixed-replace; boundary=frame",
        )

    @app.route("/")
    def index():
        return _index_html(), 200, {"Content-Type": "text/html; charset=utf-8"}

    @app.route("/api/state")
    def api_state():
        return jsonify(state.snapshot() if state is not None else {})

    @app.route("/api/mode", methods=["POST"])
    def api_mode():
        if state is None:
            return jsonify({"ok": False}), 503
        data = _json_body()
        ok = state.set_mode(data.get("mode"))
        status = 200 if ok else 400
        return jsonify({"ok": ok, "mode": data.get("mode")}), status

    @app.route("/api/threshold", methods=["POST"])
    def api_threshold():
        if state is None:
            return jsonify({"ok": False}), 503
        data = _json_body()
        ok = state.set_threshold(data.get("target"), data.get("value"))
        status = 200 if ok else 400
        return jsonify({"ok": ok}), status

    @app.route("/api/preprocess", methods=["POST"])
    def api_preprocess():
        if state is None:
            return jsonify({"ok": False}), 503
        data = _json_body()
        mode = data.get("mode")
        ok = state.set_preprocess_mode(mode)
        if ok:
            return jsonify({"ok": True, "mode": mode})
        return jsonify({"ok": False, "error": "invalid mode"}), 400

    @app.route("/api/theme", methods=["POST"])
    def api_theme():
        if state is None:
            return jsonify({"ok": False}), 503
        data = _json_body()
        theme = data.get("theme")
        ok = state.set_hud_theme(theme)
        if ok:
            return jsonify({"ok": True, "theme": theme})
        return jsonify({"ok": False, "error": "invalid theme"}), 400

    @app.route("/api/view_toggle", methods=["POST"])
    def api_view_toggle():
        if state is None:
            return jsonify({"ok": False}), 503
        state.toggle_view_mode()
        return jsonify({"ok": True, "view_mode": state.controls()[5]})

    return app


class MjpegServer:
    def __init__(self, settings: Settings, frame_buffer: LatestFrame, state=None):
        self.host = settings.web_host
        self.port = settings.web_port
        self._settings = settings
        self._frame_buffer = frame_buffer
        self._state = state
        self._thread = None

    def start(self, daemon=True):
        app = create_app(self._settings, self._frame_buffer, self._state)
        t = threading.Thread(
            target=app.run,
            kwargs={"host": self.host, "port": self.port, "threaded": True, "use_reloader": False},
            daemon=daemon,
        )
        t.start()
        self._thread = t
