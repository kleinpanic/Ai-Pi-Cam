import sys
import numpy as np
import pytest

from src.ai_pi_cam.camera.frame_buffer import LatestFrame
from src.ai_pi_cam.config.settings import Settings
from src.ai_pi_cam.web.state import AppState


def _make_settings():
    return Settings()


def _rgb_frame(h=4, w=4):
    return np.zeros((h, w, 3), dtype=np.uint8)


def _make_frame_buffer(frame):
    fb = LatestFrame()
    fb.put(frame)
    return fb


def test_import_no_cv2(monkeypatch):
    # Remove cv2 from sys.modules if present, block future import
    monkeypatch.setitem(sys.modules, "cv2", None)
    # Re-import must not raise
    if "src.ai_pi_cam.web.server" in sys.modules:
        del sys.modules["src.ai_pi_cam.web.server"]
    import src.ai_pi_cam.web.server  # noqa: F401


def _first_chunk(resp):
    """Read only the first chunk from a streaming MJPEG response."""
    return next(iter(resp.response))


def test_stream_content_type():
    from src.ai_pi_cam.web.server import create_app
    settings = _make_settings()
    fb = _make_frame_buffer(_rgb_frame())
    app = create_app(settings, fb)
    with app.test_client() as client:
        resp = client.get("/stream")
        assert resp.status_code == 200
        assert resp.content_type.startswith("multipart/x-mixed-replace")


def test_stream_contains_jpeg_frame():
    from src.ai_pi_cam.web.server import create_app
    settings = _make_settings()
    fb = _make_frame_buffer(_rgb_frame())
    app = create_app(settings, fb)
    with app.test_client() as client:
        resp = client.get("/stream")
        data = _first_chunk(resp)
        assert b"--frame" in data
        assert b"\xff\xd8" in data


def test_two_concurrent_stream_clients():
    from src.ai_pi_cam.web.server import create_app
    settings = _make_settings()
    fb = _make_frame_buffer(_rgb_frame())
    app = create_app(settings, fb)
    with app.test_client() as client:
        resp1 = client.get("/stream")
        data1 = _first_chunk(resp1)
        assert b"--frame" in data1
        assert b"\xff\xd8" in data1
    with app.test_client() as client:
        resp2 = client.get("/stream")
        data2 = _first_chunk(resp2)
        assert b"--frame" in data2
        assert b"\xff\xd8" in data2


def test_server_bind_settings():
    from src.ai_pi_cam.web.server import create_app, MjpegServer
    settings = _make_settings()
    fb = _make_frame_buffer(_rgb_frame())
    server = MjpegServer(settings, fb)
    assert server.host == settings.web_host
    assert server.port == settings.web_port
    app = create_app(settings, fb)
    with app.test_client() as client:
        r_index = client.get("/")
        r_stream = client.get("/stream")
        assert r_index.status_code == 200
        assert r_stream.status_code == 200


def test_set_preprocess_mode_valid():
    state = AppState(Settings())
    assert state.set_preprocess_mode("gamma_brighten") is True
    assert state.preprocess_mode == "gamma_brighten"


def test_set_preprocess_mode_invalid():
    state = AppState(Settings())
    assert state.set_preprocess_mode("inject") is False
    assert state.preprocess_mode == "auto"


def test_set_preprocess_mode_grayscale_is_valid():
    # grayscale is a display-only B&W mode; it must be an accepted preprocess value.
    # It is a no-op on the inference path (apply_filter ignores it — RGB-trained models),
    # asserted separately by tests/test_preprocess.py::test_passthrough_unknown_filter.
    state = AppState(Settings())
    assert state.set_preprocess_mode("grayscale") is True
    assert state.preprocess_mode == "grayscale"


def test_set_hud_theme_valid():
    state = AppState(Settings())
    assert state.set_hud_theme("amber") is True
    assert state.hud_theme == "amber"


def test_set_hud_theme_invalid():
    state = AppState(Settings())
    assert state.set_hud_theme("red") is False
    assert state.hud_theme == "phosphor"


def test_snapshot_includes_preprocess_and_theme():
    state = AppState(Settings())
    snap = state.snapshot()
    assert "preprocess_mode" in snap
    assert "hud_theme" in snap
    assert snap["preprocess_mode"] == "auto"
    assert snap["hud_theme"] == "phosphor"


def test_api_preprocess_valid():
    from src.ai_pi_cam.web.server import create_app
    state = AppState(Settings())
    fb = _make_frame_buffer(_rgb_frame())
    app = create_app(Settings(), fb, state)
    with app.test_client() as client:
        r = client.post("/api/preprocess", json={"mode": "none"})
        assert r.status_code == 200
        assert r.get_json()["ok"] is True


def test_api_preprocess_invalid():
    from src.ai_pi_cam.web.server import create_app
    state = AppState(Settings())
    fb = _make_frame_buffer(_rgb_frame())
    app = create_app(Settings(), fb, state)
    with app.test_client() as client:
        r = client.post("/api/preprocess", json={"mode": "DROP TABLE"})
        assert r.status_code == 400
        assert r.get_json()["ok"] is False


def test_api_mode_valid_200():
    from src.ai_pi_cam.web.server import create_app
    state = AppState(Settings())
    fb = _make_frame_buffer(_rgb_frame())
    app = create_app(Settings(), fb, state)
    with app.test_client() as client:
        r = client.post("/api/mode", json={"mode": "hand"})
        assert r.status_code == 200
        assert r.get_json()["ok"] is True


def test_api_mode_invalid_400():
    # IN-02: invalid mode must return HTTP 400, not 200{ok:false}.
    from src.ai_pi_cam.web.server import create_app
    state = AppState(Settings())
    fb = _make_frame_buffer(_rgb_frame())
    app = create_app(Settings(), fb, state)
    with app.test_client() as client:
        r = client.post("/api/mode", json={"mode": "rm -rf"})
        assert r.status_code == 400
        assert r.get_json()["ok"] is False


def test_api_threshold_valid_200():
    from src.ai_pi_cam.web.server import create_app
    state = AppState(Settings())
    fb = _make_frame_buffer(_rgb_frame())
    app = create_app(Settings(), fb, state)
    with app.test_client() as client:
        r = client.post("/api/threshold", json={"target": "det", "value": 0.5})
        assert r.status_code == 200
        assert r.get_json()["ok"] is True


def test_api_threshold_invalid_target_400():
    # IN-02: invalid threshold target must return HTTP 400.
    from src.ai_pi_cam.web.server import create_app
    state = AppState(Settings())
    fb = _make_frame_buffer(_rgb_frame())
    app = create_app(Settings(), fb, state)
    with app.test_client() as client:
        r = client.post("/api/threshold", json={"target": "bogus", "value": 0.5})
        assert r.status_code == 400
        assert r.get_json()["ok"] is False


def test_api_threshold_invalid_value_400():
    from src.ai_pi_cam.web.server import create_app
    state = AppState(Settings())
    fb = _make_frame_buffer(_rgb_frame())
    app = create_app(Settings(), fb, state)
    with app.test_client() as client:
        r = client.post("/api/threshold", json={"target": "det", "value": "nan-zzz"})
        assert r.status_code == 400
        assert r.get_json()["ok"] is False


def test_generate_skips_stale_frame_without_busy_encode():
    # BL-01/WR-02: _generate must skip a (None, last_id, ts) timeout return
    # without encoding, so it neither crashes on None nor busy-loops.
    from src.ai_pi_cam.web.server import _generate

    class _FakeBuffer:
        def __init__(self):
            self.calls = 0

        def get(self, last_id=0, timeout=None):
            self.calls += 1
            if self.calls == 1:
                return None, last_id, 0.0          # timeout: stale/None
            return _rgb_frame(), last_id + 1, 0.0   # then a real frame

    fb = _FakeBuffer()
    gen = _generate(fb)
    chunk = next(gen)  # must skip the None return and yield the real frame
    assert b"--frame" in chunk
    assert b"\xff\xd8" in chunk
    assert fb.calls == 2, "generator did not skip the stale/None frame"


def test_generate_passes_timeout_to_get():
    from src.ai_pi_cam.web.server import _generate

    seen = {}

    class _FakeBuffer:
        def get(self, last_id=0, timeout=None):
            seen["timeout"] = timeout
            return _rgb_frame(), last_id + 1, 0.0

    gen = _generate(_FakeBuffer())
    next(gen)
    assert seen["timeout"] is not None and seen["timeout"] > 0


def test_control_panel_has_canonical_preprocess_modes():
    # WR-01: web panel preprocess buttons must mirror the canonical set
    # (none/auto/grayscale/clahe_l/otsu_thresh/canny_edge) — no disjoint
    # gamma_brighten/gamma_darken-only buttons that desync from the HUD.
    import os
    from src.ai_pi_cam.render.hud import GRADIENT_MODES

    panel = os.path.join(
        os.path.dirname(__file__), "..", "src", "ai_pi_cam", "web", "control_panel.html"
    )
    with open(panel, encoding="utf-8") as f:
        html = f.read()
    canonical = {"none", "auto", "grayscale", "clahe_l", "otsu_thresh", "canny_edge"}
    for mode in canonical:
        assert f'data-pp="{mode}"' in html, f"panel missing preprocess button {mode}"
    # canonical set must equal the HUD's source-of-truth GRADIENT_MODES
    assert canonical == set(GRADIENT_MODES)


def test_api_theme_valid():
    from src.ai_pi_cam.web.server import create_app
    state = AppState(Settings())
    fb = _make_frame_buffer(_rgb_frame())
    app = create_app(Settings(), fb, state)
    with app.test_client() as client:
        r = client.post("/api/theme", json={"theme": "amber"})
        assert r.status_code == 200
        assert r.get_json()["ok"] is True


def test_api_theme_invalid():
    from src.ai_pi_cam.web.server import create_app
    state = AppState(Settings())
    fb = _make_frame_buffer(_rgb_frame())
    app = create_app(Settings(), fb, state)
    with app.test_client() as client:
        r = client.post("/api/theme", json={"theme": "rainbow"})
        assert r.status_code == 400
        assert r.get_json()["ok"] is False


def test_publish_model_rgb():
    np = pytest.importorskip("numpy")
    state = AppState(Settings())
    arr = np.zeros((3, 4, 3), dtype="uint8")
    arr[0, 0, 0] = 42
    state.publish([], [], 10.0, model_rgb=arr, mode="coco")
    arr[0, 0, 0] = 99  # mutate original after publish
    assert state.render_inputs()[3][0, 0, 0] == 42, "publish() must copy model_rgb, not store reference"


def test_publish_no_model_rgb():
    state = AppState(Settings())
    state.publish([], [], 10.0, mode="coco")
    assert state.render_inputs()[3] is None


def test_view_mode_toggle():
    state = AppState(Settings())
    assert state.view_mode == "camera"
    state.toggle_view_mode()
    assert state.view_mode == "model"
    assert state.controls()[5] == "model"
    state.toggle_view_mode()
    assert state.view_mode == "camera"
    assert state.controls()[5] == "camera"


def test_api_view_toggle():
    from src.ai_pi_cam.web.server import create_app
    state = AppState(Settings())
    fb = _make_frame_buffer(_rgb_frame())
    app = create_app(Settings(), fb, state)
    with app.test_client() as client:
        r = client.post("/api/view_toggle")
        assert r.status_code == 200
        assert r.get_json()["view_mode"] == "model"
        r2 = client.post("/api/view_toggle")
        assert r2.get_json()["view_mode"] == "camera"


def test_publish_drops_stale_mode_tick():
    # TOCTOU regression: a hand-mode inference tick finishing AFTER the user switched
    # to coco must NOT repopulate the cleared hands (the "LEFT HAND bleeds into OBJECTS" bug).
    state = AppState(Settings())
    state.set_mode("hand")
    state.set_mode("coco")  # switch back; set_mode clears hands
    state.publish(None, ["stale_hand"], 5.0, mode="hand")  # stale tick from prior mode
    _dets, hands, _ms, _mf = state.render_inputs()
    assert hands == [], "stale hand-mode publish must be dropped after switching to coco"


def test_publish_accepts_current_mode_tick():
    state = AppState(Settings())
    state.set_mode("hand")
    state.publish(None, ["live_hand"], 5.0, mode="hand")  # matches current mode
    _dets, hands, _ms, _mf = state.render_inputs()
    assert hands == ["live_hand"]


def test_controls_arity():
    state = AppState(Settings())
    result = state.controls()
    assert len(result) == 6


def test_render_inputs_arity():
    state = AppState(Settings())
    result = state.render_inputs()
    assert len(result) == 4


def test_set_mode_clears_model_frame():
    """WR-05 regression: set_mode must clear _model_frame to avoid stale model overlay."""
    np_mod = pytest.importorskip("numpy")
    state = AppState(Settings())
    state.set_mode("coco")
    frame = np_mod.zeros((4, 4, 3), dtype="uint8")
    state.publish([], [], 5.0, model_rgb=frame, mode="coco")  # already has mode=
    assert state.render_inputs()[3] is not None, "precondition: model_frame set"
    state.set_mode("hand")
    assert state.render_inputs()[3] is None, "model_frame must be cleared on mode switch"


@pytest.mark.parametrize("path", ["/api/mode", "/api/threshold", "/api/preprocess", "/api/theme"])
def test_api_non_object_json_is_400_not_500(path):
    """A JSON body that is not an object (e.g. a list) must be rejected cleanly."""
    from src.ai_pi_cam.web.server import create_app
    state = AppState(Settings())
    fb = _make_frame_buffer(_rgb_frame())
    app = create_app(Settings(), fb, state)
    with app.test_client() as client:
        r = client.post(path, json=["coco"])
        assert r.status_code == 400
        assert r.get_json()["ok"] is False
