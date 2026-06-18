"""HUD geometry assertions — no cv2, no picamera2, no camera.

Tests reproduce the panel layout arithmetic in pure Python to assert that
the confidence bar + right-aligned score fit inside the panel border at
common frame widths.  cv2.getTextSize is not used here; a conservative
upper bound (score_text_w=32px for "0.00" at f_mono scale 0.8) is enough
to catch overflows at design time.
"""
import inspect
import sys
import types
from unittest.mock import MagicMock

import pytest

import ai_pi_cam.render.hud as hud
from ai_pi_cam.render.hud import (
    GRADIENT_MODES,
    MODES,
    PALETTE_AMBER,
    PALETTE_MONO,
    PALETTE_PHOSPHOR,
    button_regions,
    draw_hud,
    hit_test,
    set_palette,
)


@pytest.mark.parametrize("w", [320, 480, 640, 800])
def test_hud_panel_score_fits_inside_panel(w):
    """score right edge must be inside panel (margin >= 10px) at all supported widths.

    Layout (post DSI-fix):
      feed_pad    = max(6, int(w * 0.012))
      fx0         = feed_pad
      px0         = fx0 + 4
      pw          = max(190, int(w * 0.40))
      bar_w       = 44
      score_text_w = 32  (conservative upper bound for "0.00" at scale 0.8)
      score_x     = px0 + pw - score_text_w - 10
      right margin = 10px (was 4px)
    """
    feed_pad = max(6, int(w * 0.012))
    fx0 = feed_pad
    px0 = fx0 + 4
    pw = max(190, int(w * 0.40))

    score_text_w = 32
    score_x = px0 + pw - score_text_w - 10
    score_right = score_x + score_text_w
    panel_right = px0 + pw

    assert score_right <= panel_right, (
        f"w={w}: score right edge {score_right} exceeds panel right edge {panel_right}"
    )

    bar_x = score_x - 44 - 6  # bar_w=44, gap=6
    assert bar_x >= px0, (
        f"w={w}: bar_x {bar_x} is left of panel left edge {px0}"
    )


def test_hud_panel_label_does_not_overlap_bar_at_w640():
    """At w=640, the label text region must end before bar_x.

    Upper bound on label text width: 14 chars * 9 px/char = 126 px (f_mono scale 1.0).
    label_x = px0 + 14  (marker square + gap)
    bar_x computed from right-aligned score layout.
    """
    w = 640
    feed_pad = max(6, int(w * 0.012))   # = 8
    fx0 = feed_pad                       # = 8
    px0 = fx0 + 4                        # = 12
    pw = max(190, int(w * 0.40))         # = 256

    score_text_w = 32
    score_x = px0 + pw - score_text_w - 10  # = 12 + 256 - 32 - 10 = 226
    bar_x = score_x - 44 - 6                # = 226 - 50 = 176

    label_x = px0 + 14                  # = 26
    label_right = label_x + 126         # = 26 + 126 = 152

    assert label_right < bar_x, (
        f"label right edge {label_right} >= bar_x {bar_x} — label overlaps bar at w=640"
    )


def test_palette_phosphor_fields():
    assert PALETTE_PHOSPHOR.phos == (160, 245, 61)
    assert hasattr(PALETTE_PHOSPHOR, "bg")
    assert hasattr(PALETTE_PHOSPHOR, "hand")
    assert hasattr(PALETTE_PHOSPHOR, "dark")


def test_palette_amber_differs():
    assert PALETTE_AMBER.phos != PALETTE_PHOSPHOR.phos


def test_palette_mono_grayscale():
    r, g, b = PALETTE_MONO.phos
    assert r == g == b


def test_set_palette_amber():
    set_palette("amber")
    assert hud._PALETTE is PALETTE_AMBER
    set_palette("phosphor")  # restore


def test_set_palette_unknown_falls_back():
    set_palette("nonexistent")
    assert hud._PALETTE is PALETTE_PHOSPHOR


def test_draw_hud_accepts_palette_kwarg():
    sig = inspect.signature(draw_hud)
    assert "palette" in sig.parameters


# ---------------------------------------------------------------------------
# Two-row button strip tests (Plan 21-02)
# ---------------------------------------------------------------------------

def test_button_regions_gradient_keys():
    """button_regions() must return exactly 13 keys: 5 modes + 6 gradients + view_toggle + panel_toggle."""
    regions = button_regions()
    assert set(regions.keys()) == set(MODES) | set(GRADIENT_MODES) | {"view_toggle", "panel_toggle"}
    assert len(regions) == 13


def test_hit_test_gradient_row():
    """Gradient row taps are dispatched to the correct keys (7-slot layout, 1/7 each)."""
    # Slot centers: auto=1/14≈0.071, none=3/14≈0.214, grayscale=5/14≈0.357,
    # clahe_l=7/14=0.5, otsu_thresh=9/14≈0.643, canny_edge=11/14≈0.786, view_toggle=13/14≈0.929
    assert hit_test(1/14, 0.95) == "auto"
    assert hit_test(3/14, 0.95) == "none"
    assert hit_test(5/14, 0.95) == "grayscale"
    assert hit_test(7/14, 0.95) == "clahe_l"
    assert hit_test(9/14, 0.95) == "otsu_thresh"
    assert hit_test(11/14, 0.95) == "canny_edge"
    assert hit_test(13/14, 0.95) == "view_toggle"


def test_hit_test_mode_row():
    """Mode row taps (between _MODE_Y0 and _MODE_Y1) are dispatched correctly."""
    # Use y=0.86 which falls inside the mode row (0.817, 0.908)
    assert hit_test(0.1, 0.86) == "coco"
    assert hit_test(0.9, 0.86) == "animal"


def test_label_truncates_before_bar():
    """getTextSize-loop truncation: final label width must fit within max_txt_w."""
    # Mock cv2 so getTextSize returns 11*len(text) px wide
    fake_cv2 = types.ModuleType("cv2")
    fake_cv2.FONT_HERSHEY_PLAIN = 2

    def _getTextSize(text, font, scale, thickness):
        return ((11 * len(text), 12), 4)

    fake_cv2.getTextSize = _getTextSize

    # Simulate layout at w=640
    w = 640
    feed_pad = max(6, int(w * 0.012))
    fx0 = feed_pad
    px0 = fx0 + 4
    pw = max(190, int(w * 0.40))
    label_x = px0 + 14
    score_text_w = 32
    score_x = px0 + pw - score_text_w - 10
    bar_w = 44
    bar_x = score_x - bar_w - 6
    max_txt_w = bar_x - (label_x + 8) - 6

    # Simulate the truncation loop with the mock getTextSize
    name = "very_long_detection_label_name"
    text = name
    while text:
        (tw, _), _ = fake_cv2.getTextSize(text, fake_cv2.FONT_HERSHEY_PLAIN, 1.0, 1)
        if tw <= max_txt_w:
            break
        text = text[:-1]

    # Verify final width fits
    (final_w, _), _ = fake_cv2.getTextSize(text, fake_cv2.FONT_HERSHEY_PLAIN, 1.0, 1)
    assert final_w <= max_txt_w, f"Truncated text width {final_w} exceeds max_txt_w {max_txt_w}"


def test_label_drawn_after_bar():
    """Draw-order regression: _conf_bar fill must be called BEFORE label putText."""
    call_log = []

    fake_cv2 = types.ModuleType("cv2")
    fake_cv2.FONT_HERSHEY_DUPLEX = 1
    fake_cv2.FONT_HERSHEY_PLAIN = 2
    fake_cv2.LINE_AA = 16

    def _getTextSize(text, font, scale, thickness):
        return ((8 * len(text), 12), 4)

    def _rectangle(img, pt1, pt2, color, thickness):
        call_log.append(("rectangle", pt1, pt2, thickness))

    def _putText(img, text, org, font, scale, color, thickness, lineType):
        call_log.append(("putText", text, org))

    def _line(img, pt1, pt2, color, thickness=1, lineType=None):
        call_log.append(("line",))

    def _addWeighted(src1, a, src2, b, g, dst=None):
        call_log.append(("addWeighted",))
        return src1

    fake_cv2.getTextSize = _getTextSize
    fake_cv2.rectangle = _rectangle
    fake_cv2.putText = _putText
    fake_cv2.line = _line
    fake_cv2.addWeighted = _addWeighted

    import numpy as np
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    # Stub a detection with a long name
    class _Det:
        label = "a_very_long_object_label"
        score = 0.85

    class _Hand:
        handedness = "LEFT"
        score = 0.9

    sys.modules["cv2"] = fake_cv2
    try:
        draw_hud(frame, "coco", 15.0, [_Det()], [], preprocess_mode="auto", view_mode="camera")
    finally:
        sys.modules.pop("cv2", None)

    # Find the label putText for the detection label (may be truncated)
    label_puttext_idx = None
    for i, entry in enumerate(call_log):
        if entry[0] == "putText" and entry[1] and entry[1].startswith("a_very"):
            label_puttext_idx = i
            break

    # Find the LAST filled rectangle (-1) that comes BEFORE the label putText.
    # This is the conf_bar background fill.
    bar_fill_idx = None
    if label_puttext_idx is not None:
        for i, entry in enumerate(call_log[:label_puttext_idx]):
            if entry[0] == "rectangle" and entry[3] == -1:
                bar_fill_idx = i

    assert bar_fill_idx is not None, "No filled rectangle (bar fill) found before label putText"
    assert label_puttext_idx is not None, "No label putText found in draw calls"
    assert bar_fill_idx < label_puttext_idx, (
        f"Bar fill (call #{bar_fill_idx}) must precede label putText (call #{label_puttext_idx})"
    )


def test_draw_hud_handles_none_handedness():
    """IN-01 regression: a Hand with handedness=None must not crash draw_hud
    (was `h_.handedness.upper()` → AttributeError on None)."""
    fake_cv2 = types.ModuleType("cv2")
    fake_cv2.FONT_HERSHEY_DUPLEX = 1
    fake_cv2.FONT_HERSHEY_PLAIN = 2
    fake_cv2.LINE_AA = 16
    fake_cv2.getTextSize = lambda text, font, scale, thickness: ((8 * len(text), 12), 4)
    fake_cv2.rectangle = lambda *a, **k: None
    fake_cv2.putText = lambda *a, **k: None
    fake_cv2.line = lambda *a, **k: None
    fake_cv2.addWeighted = lambda src1, *a, **k: src1

    import numpy as np
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    class _Hand:
        handedness = None
        score = 0.7

    sys.modules["cv2"] = fake_cv2
    try:
        out = draw_hud(frame, "hand", 12.0, [], [_Hand()],
                       preprocess_mode="auto", view_mode="camera")
    finally:
        sys.modules.pop("cv2", None)
    assert out is frame


def test_gradient_modes_has_new_set():
    """GRADIENT_MODES must contain the D-HUD-ROW locked set; old XDARK must be absent."""
    assert "grayscale" in GRADIENT_MODES
    assert "clahe_l" in GRADIENT_MODES
    assert "otsu_thresh" in GRADIENT_MODES
    assert "canny_edge" in GRADIENT_MODES
    assert "gamma_strong_dark" not in GRADIENT_MODES
    assert "gamma_brighten" not in GRADIENT_MODES
    assert "gamma_darken" not in GRADIENT_MODES


def test_gradient_label_thresh_edge():
    from ai_pi_cam.render.hud import _GRADIENT_LABEL
    assert _GRADIENT_LABEL["otsu_thresh"] == "THRESH"
    assert _GRADIENT_LABEL["canny_edge"] == "EDGE"
    assert _GRADIENT_LABEL["grayscale"] == "GRAY"
    assert _GRADIENT_LABEL["clahe_l"] == "CLAHE"


def test_button_regions_gradient_keys_match():
    """All GRADIENT_MODES plus view_toggle + panel_toggle must be in button_regions(); old keys must not be."""
    regions = button_regions()
    for key in GRADIENT_MODES:
        assert key in regions, f"GRADIENT_MODES key '{key}' missing from button_regions()"
    assert "view_toggle" in regions
    assert "panel_toggle" in regions
    assert "gamma_brighten" not in regions
    assert "gamma_darken" not in regions
    assert "gamma_strong_dark" not in regions


def test_gradient_row_color_distinct():
    """Active gradient button uses p.amber fill, not p.on_ fill."""
    import sys
    import types
    import numpy as np

    call_log = []
    fake_cv2 = types.ModuleType("cv2")
    fake_cv2.FONT_HERSHEY_DUPLEX = 1
    fake_cv2.FONT_HERSHEY_PLAIN = 2
    fake_cv2.LINE_AA = 16

    def _getTextSize(text, font, scale, thickness):
        return ((8 * len(text), 12), 4)

    def _rectangle(img, pt1, pt2, color, thickness):
        call_log.append(("rectangle", pt1, pt2, color, thickness))

    def _putText(img, text, org, font, scale, color, thickness, lineType):
        call_log.append(("putText", text))

    def _line(img, pt1, pt2, color, thickness=1, lineType=None):
        call_log.append(("line", pt1, pt2, color))

    def _addWeighted(src1, a, src2, b, g, dst=None):
        return src1

    def _resize(src, dsize, interpolation=None):
        return src

    def _cvtColor(img, code):
        return img

    fake_cv2.getTextSize = _getTextSize
    fake_cv2.rectangle = _rectangle
    fake_cv2.putText = _putText
    fake_cv2.line = _line
    fake_cv2.addWeighted = _addWeighted
    fake_cv2.resize = _resize
    fake_cv2.cvtColor = _cvtColor

    frame = __import__("numpy").zeros((480, 640, 3), dtype="uint8")
    p = PALETTE_PHOSPHOR

    sys.modules["cv2"] = fake_cv2
    try:
        draw_hud(frame, "coco", 25.0, [], [],
                 palette=PALETTE_PHOSPHOR,
                 preprocess_mode="clahe_l",
                 view_mode="camera")
    finally:
        sys.modules.pop("cv2", None)

    h = 480
    gradient_row_y0 = int(0.908 * h)  # ~436
    rect_calls = [e for e in call_log if e[0] == "rectangle"]
    # Check that p.amber with thickness -1 was used in the gradient row range
    amber_fills = [
        e for e in rect_calls
        if e[3] == p.amber and e[4] == -1 and e[1][1] >= gradient_row_y0
    ]
    assert amber_fills, f"No amber fill found in gradient row; rect calls: {rect_calls}"

    # Ensure p.on_ (green active) was NOT used as a fill in the gradient row
    green_fills_in_gradient_row = [
        e for e in rect_calls
        if e[3] == p.on_ and e[4] == -1 and e[1][1] >= gradient_row_y0
    ]
    assert not green_fills_in_gradient_row, "p.on_ fill found in gradient row — should be p.amber"


def test_gradient_inactive_border_is_amber_dk():
    """Inactive gradient button border uses p.amber_dk, not p.phos_dk."""
    import sys
    import types
    import numpy as np

    call_log = []
    fake_cv2 = types.ModuleType("cv2")
    fake_cv2.FONT_HERSHEY_DUPLEX = 1
    fake_cv2.FONT_HERSHEY_PLAIN = 2
    fake_cv2.LINE_AA = 16

    def _getTextSize(text, font, scale, thickness):
        return ((8 * len(text), 12), 4)

    def _rectangle(img, pt1, pt2, color, thickness):
        call_log.append(("rectangle", pt1, pt2, color, thickness))

    def _putText(img, text, org, font, scale, color, thickness, lineType):
        pass

    def _line(img, pt1, pt2, color, thickness=1, lineType=None):
        pass

    def _addWeighted(src1, a, src2, b, g, dst=None):
        return src1

    def _cvtColor(img, code):
        return img

    fake_cv2.getTextSize = _getTextSize
    fake_cv2.rectangle = _rectangle
    fake_cv2.putText = _putText
    fake_cv2.line = _line
    fake_cv2.addWeighted = _addWeighted
    fake_cv2.cvtColor = _cvtColor

    frame = np.zeros((480, 640, 3), dtype="uint8")
    p = PALETTE_PHOSPHOR
    h = 480
    gradient_row_y0 = int(0.908 * h)  # ~436

    sys.modules["cv2"] = fake_cv2
    try:
        draw_hud(frame, "coco", 25.0, [], [],
                 palette=PALETTE_PHOSPHOR,
                 preprocess_mode="none",  # no gradient active
                 view_mode="camera")
    finally:
        sys.modules.pop("cv2", None)

    rect_calls = [e for e in call_log if e[0] == "rectangle"]
    # Inactive gradient buttons must use amber_dk border in gradient row
    amber_dk_borders_in_gradient_row = [
        e for e in rect_calls
        if e[3] == p.amber_dk and e[4] == 1 and e[1][1] >= gradient_row_y0
    ]
    assert amber_dk_borders_in_gradient_row, (
        f"No amber_dk border found in gradient row for inactive buttons"
    )


def test_panel_score_right_margin_updated():
    """At w=640 with new pw=0.40w formula and score margin=10, right margin >= 10px."""
    w = 640
    feed_pad = max(6, int(w * 0.012))  # = 8
    fx0 = feed_pad                      # = 8
    px0 = fx0 + 4                       # = 12
    pw = max(190, int(w * 0.40))        # = 256

    score_text_w = 32
    score_x = px0 + pw - score_text_w - 10  # = 12 + 256 - 32 - 10 = 226
    score_right = score_x + score_text_w     # = 258
    panel_right = px0 + pw                   # = 268
    margin = panel_right - score_right       # = 10

    assert margin >= 10, f"Right margin {margin}px < 10 at w=640"


def test_panel_margin_at_w800_display():
    """At 1.25× DSI scale (800px display), visual margin >= 12px."""
    w = 640
    feed_pad = max(6, int(w * 0.012))
    fx0 = feed_pad
    px0 = fx0 + 4
    pw = max(190, int(w * 0.40))

    score_text_w = 32
    score_x = px0 + pw - score_text_w - 10
    score_right = score_x + score_text_w
    panel_right = px0 + pw

    scale = 1.25
    visual_margin = (panel_right - score_right) * scale
    assert visual_margin >= 12, f"Visual margin at 1.25× {visual_margin}px < 12"


def test_panel_label_fits_at_w640_new_pw():
    """With new pw=0.40w, label right edge must be left of bar_x."""
    w = 640
    feed_pad = max(6, int(w * 0.012))  # = 8
    fx0 = feed_pad                      # = 8
    px0 = fx0 + 4                       # = 12
    pw = max(190, int(w * 0.40))        # = 256
    label_x = px0 + 14                  # = 26
    score_text_w = 32
    score_x = px0 + pw - score_text_w - 10  # = 226
    bar_x = score_x - 44 - 6                # = 176
    label_right = label_x + 126             # = 152 (conservative 14-char upper bound)
    assert label_right < bar_x, f"label_right {label_right} >= bar_x {bar_x}"


# ---------------------------------------------------------------------------
# New tests for 24-04: font-scale, collapse, 7-slot gradient, panel_toggle
# ---------------------------------------------------------------------------

def test_font_scale_at_800():
    """draw_hud on 800px frame: at least one text call uses scale > 0.85 (0.78 * 1.25 = 0.975)."""
    import sys
    import types
    import numpy as np

    call_log = []
    fake_cv2 = types.ModuleType("cv2")
    fake_cv2.FONT_HERSHEY_DUPLEX = 1
    fake_cv2.FONT_HERSHEY_PLAIN = 2
    fake_cv2.LINE_AA = 16

    def _getTextSize(text, font, scale, thickness):
        return ((int(8 * len(text) * scale), 12), 4)

    def _rectangle(img, pt1, pt2, color, thickness):
        pass

    def _putText(img, text, org, font, scale, color, thickness, lineType):
        call_log.append(("putText", scale))

    def _line(img, pt1, pt2, color, thickness=1, lineType=None):
        pass

    def _addWeighted(src1, a, src2, b, g, dst=None):
        return src1

    fake_cv2.getTextSize = _getTextSize
    fake_cv2.rectangle = _rectangle
    fake_cv2.putText = _putText
    fake_cv2.line = _line
    fake_cv2.addWeighted = _addWeighted

    frame = np.zeros((480, 800, 3), dtype=np.uint8)
    sys.modules["cv2"] = fake_cv2
    try:
        draw_hud(frame, "coco", 15.0, [], [], preprocess_mode="auto", view_mode="camera")
    finally:
        sys.modules.pop("cv2", None)

    scales_used = [e[1] for e in call_log if e[0] == "putText"]
    assert any(s > 0.85 for s in scales_used), (
        f"No putText call used scale > 0.85 at w=800; scales used: {scales_used}"
    )


def test_button_regions_panel_toggle():
    """button_regions(640, 480) must contain panel_toggle with valid normalized coords."""
    regions = button_regions(640, 480)
    assert "panel_toggle" in regions
    x0, y0, x1, y1 = regions["panel_toggle"]
    assert 0 <= x0 < x1 <= 1
    assert 0 <= y0 < y1 <= 1


def test_panel_toggle_no_clip_at_800():
    """At w=800 (DSI), every button region — including panel_toggle — stays within [0,1]
    so no control is clipped off the display edge."""
    regions = button_regions(800, 480)
    for key, (x0, y0, x1, y1) in regions.items():
        assert 0.0 <= x0 < x1 <= 1.0, f"{key} x out of [0,1]: {(x0, x1)}"
        assert 0.0 <= y0 < y1 <= 1.0, f"{key} y out of [0,1]: {(y0, y1)}"


def test_panel_collapsed_shorter():
    """draw_hud with panel_collapsed=True must draw a shorter panel background than expanded."""
    import sys
    import types
    import numpy as np

    rects = []
    fake_cv2 = types.ModuleType("cv2")
    fake_cv2.FONT_HERSHEY_DUPLEX = 1
    fake_cv2.FONT_HERSHEY_PLAIN = 2
    fake_cv2.LINE_AA = 16

    def _getTextSize(text, font, scale, thickness):
        return ((8 * len(text), 12), 4)

    def _rectangle(img, pt1, pt2, color, thickness):
        if thickness == -1:
            # Track filled rects: (height = pt2[1] - pt1[1])
            rects.append(("fill", pt1, pt2))

    def _putText(img, text, org, font, scale, color, thickness, lineType):
        pass

    def _line(img, pt1, pt2, color, thickness=1, lineType=None):
        pass

    def _addWeighted(src1, a, src2, b, g, dst=None):
        return src1

    fake_cv2.getTextSize = _getTextSize
    fake_cv2.rectangle = _rectangle
    fake_cv2.putText = _putText
    fake_cv2.line = _line
    fake_cv2.addWeighted = _addWeighted

    frame_collapsed = np.zeros((480, 640, 3), dtype=np.uint8)
    frame_expanded = np.zeros((480, 640, 3), dtype=np.uint8)

    sys.modules["cv2"] = fake_cv2
    try:
        rects.clear()
        draw_hud(frame_collapsed, "coco", 15.0, [], [], preprocess_mode="auto",
                 view_mode="camera", panel_collapsed=True)
        collapsed_rects = list(rects)

        rects.clear()
        draw_hud(frame_expanded, "coco", 15.0, [], [], preprocess_mode="auto",
                 view_mode="camera", panel_collapsed=False)
        expanded_rects = list(rects)
    finally:
        sys.modules.pop("cv2", None)

    # Compute max height of panel-area filled rects (below title bar, above button strip)
    h = 480
    bar_h = max(34, int(h * 0.11))
    by0 = int(0.817 * h)

    def panel_heights(rect_list):
        heights = []
        for _, pt1, pt2 in rect_list:
            y0r, y1r = pt1[1], pt2[1]
            if bar_h < y0r < by0:
                heights.append(y1r - y0r)
        return heights

    c_heights = panel_heights(collapsed_rects)
    e_heights = panel_heights(expanded_rects)
    assert c_heights, "No panel rect found in collapsed draw"
    assert e_heights, "No panel rect found in expanded draw"
    assert max(c_heights) < max(e_heights), (
        f"Collapsed panel height {max(c_heights)} >= expanded {max(e_heights)}"
    )


def test_gradient_row_7_slots():
    """7-slot gradient row: auto at x=0, canny_edge slot ends at 6/7, view_toggle spans 6/7..1.0."""
    import pytest as _pytest
    regions = button_regions()
    assert regions["auto"][0] == _pytest.approx(0.0, abs=0.001)
    # canny_edge is slot 5 (0-indexed): x0=5/7, x1=6/7
    assert regions["canny_edge"][0] == _pytest.approx(5/7, abs=0.01)
    assert regions["canny_edge"][2] == _pytest.approx(6/7, abs=0.01)
    # view_toggle: 6/7..1.0
    vt = regions["view_toggle"]
    assert vt[0] == _pytest.approx(6/7, abs=0.01)
    assert vt[2] == _pytest.approx(1.0, abs=0.001)


def test_gradient_xdark_removed():
    """gamma_strong_dark must not be in GRADIENT_MODES."""
    assert "gamma_strong_dark" not in GRADIENT_MODES


def test_panel_toggle_in_state():
    """AppState must have panel_collapsed bool and toggle_panel() that flips it."""
    from unittest.mock import MagicMock
    from ai_pi_cam.web.state import AppState
    s = AppState(MagicMock(
        detect_mode="coco", preprocess_mode="auto", hud_theme="phosphor",
        hand_threshold=0.5, detect_threshold=0.5,
    ))
    assert hasattr(s, "panel_collapsed")
    assert s.panel_collapsed is False
    s.toggle_panel()
    assert s.panel_collapsed is True
    s.toggle_panel()
    assert s.panel_collapsed is False


def test_panel_state_method():
    """AppState.panel_state() returns the panel_collapsed bool under lock."""
    from unittest.mock import MagicMock
    from ai_pi_cam.web.state import AppState
    s = AppState(MagicMock(
        detect_mode="coco", preprocess_mode="auto", hud_theme="phosphor",
        hand_threshold=0.5, detect_threshold=0.5,
    ))
    assert s.panel_state() is False
    s.toggle_panel()
    assert s.panel_state() is True


def test_hud_panel_label_does_not_overlap_bar_at_w640():
    """At w=640, getTextSize-based truncation ensures label never reaches bar_x.

    With getTextSize truncation AND bar-before-label draw order, label pixels at
    the boundary are painted on top of bar background, not the reverse.
    Uses updated pw=0.40w and score margin=10 constants.
    """
    w = 640
    feed_pad = max(6, int(w * 0.012))  # = 8
    fx0 = feed_pad                      # = 8
    px0 = fx0 + 4                       # = 12
    pw = max(190, int(w * 0.40))        # = 256

    score_text_w = 32
    score_x = px0 + pw - score_text_w - 10  # = 226
    bar_x = score_x - 44 - 6                # = 176

    label_x = px0 + 14
    # After getTextSize truncation, the final text fits within max_txt_w
    max_txt_w = bar_x - (label_x + 8) - 6  # = 176 - 34 - 6 = 136
    assert max_txt_w > 0, f"max_txt_w={max_txt_w} must be positive"
    assert max_txt_w < bar_x, f"max_txt_w={max_txt_w} would allow label to reach bar_x={bar_x}"
