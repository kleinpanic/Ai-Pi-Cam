"""On-screen HUD overlay for the native preview window: a designed
optical-instrument / vision-module skin drawn directly onto the BGR frame.

It renders a title bar, corner brackets framing the live feed, a detection
panel with per-target confidence bars, an FPS gauge, and a bottom strip of
tappable mode buttons.

Button hit-regions are returned in NORMALIZED [0,1] coords so the touch handler
can map a tap (normalized by the displayed window size) back to a button
regardless of the frame's pixel size or fullscreen scaling.

cv2 is imported inside functions so this module stays importable on hosts
without cv2.
"""

from dataclasses import dataclass

from .. import __version__ as _VERSION


@dataclass
class HudPalette:
    bg: tuple
    bg2: tuple
    phos: tuple
    phos_dk: tuple
    amber: tuple
    amber_dk: tuple
    ink: tuple
    dim: tuple
    on_: tuple
    on_dk: tuple
    hand: tuple
    dark: tuple


PALETTE_PHOSPHOR = HudPalette(
    bg=(14, 18, 12),
    bg2=(22, 28, 20),
    phos=(160, 245, 61),
    phos_dk=(70, 120, 30),
    amber=(0, 176, 255),
    amber_dk=(0, 96, 140),
    ink=(223, 233, 207),
    dim=(114, 122, 95),
    on_=(61, 245, 160),
    on_dk=(30, 130, 84),
    hand=(255, 196, 64),
    dark=(4, 17, 11),
)

PALETTE_AMBER = HudPalette(
    bg=(12, 14, 18),
    bg2=(18, 20, 26),
    phos=(0, 176, 255),
    phos_dk=(0, 96, 140),
    amber=(160, 245, 61),
    amber_dk=(70, 120, 30),
    ink=(207, 223, 233),
    dim=(95, 114, 122),
    on_=(64, 196, 255),
    on_dk=(30, 96, 140),
    hand=(61, 245, 160),
    dark=(4, 10, 17),
)

PALETTE_MONO = HudPalette(
    bg=(10, 10, 10),
    bg2=(20, 20, 20),
    phos=(200, 200, 200),
    phos_dk=(100, 100, 100),
    amber=(220, 220, 220),
    amber_dk=(130, 130, 130),
    ink=(230, 230, 230),
    dim=(120, 120, 120),
    on_=(210, 210, 210),
    on_dk=(120, 120, 120),
    hand=(255, 255, 255),
    dark=(5, 5, 5),
)

_PALETTE: HudPalette = PALETTE_PHOSPHOR


def set_palette(name):
    global _PALETTE
    _MAP = {"phosphor": PALETTE_PHOSPHOR, "amber": PALETTE_AMBER, "mono": PALETTE_MONO}
    _PALETTE = _MAP.get(name, PALETTE_PHOSPHOR)

MODES = ("coco", "hand", "people", "face", "animal")
_MODE_LABEL = {"coco": "OBJECTS", "hand": "HANDS", "people": "PEOPLE", "face": "FACE", "animal": "ANIMALS"}

GRADIENT_MODES = ("auto", "none", "grayscale", "clahe_l", "otsu_thresh", "canny_edge")
_GRADIENT_LABEL = {
    "auto":        "AUTO",
    "none":        "NONE",
    "grayscale":   "GRAY",
    "clahe_l":     "CLAHE",
    "otsu_thresh": "THRESH",
    "canny_edge":  "EDGE",
}

_MODE_Y0, _MODE_Y1 = 0.817, 0.908
_CTRL_Y0, _CTRL_Y1 = 0.908, 1.000

_N_SLOTS = 7  # 6 gradient entries + 1 view_toggle


def button_regions(w=640, h=480):
    """Return {key: (x0,y0,x1,y1)} normalized button rects (two-row bottom strip).

    Row 1 (mode): y=(0.817, 0.908) — 5 mode buttons, equal width
    Row 2 (gradient + view toggle): y=(0.908, 1.000) — 6 gradient + view_toggle = 7 slots
    Also includes panel_toggle: normalized coords derived from panel geometry at (w, h).
    """
    regions = {
        # mode row
        "coco":    (0.00, _MODE_Y0, 0.20, _MODE_Y1),
        "hand":    (0.20, _MODE_Y0, 0.40, _MODE_Y1),
        "people":  (0.40, _MODE_Y0, 0.60, _MODE_Y1),
        "face":    (0.60, _MODE_Y0, 0.80, _MODE_Y1),
        "animal":  (0.80, _MODE_Y0, 1.00, _MODE_Y1),
    }
    # 7-slot gradient + view_toggle row (1/7 per slot)
    for i, key in enumerate(GRADIENT_MODES):
        regions[key] = (i / _N_SLOTS, _CTRL_Y0, (i + 1) / _N_SLOTS, _CTRL_Y1)
    regions["view_toggle"] = (6 / _N_SLOTS, _CTRL_Y0, 1.0, _CTRL_Y1)

    # panel_toggle: computed from actual panel geometry so tap area follows the panel
    feed_pad = max(6, int(w * 0.012))
    px0_p = feed_pad + 4
    pw_p = max(190, int(w * 0.40))
    bar_h_p = max(34, int(h * 0.11))
    py0_p = bar_h_p + feed_pad + 6
    btn = 22
    regions["panel_toggle"] = (
        (px0_p + pw_p - btn) / w,
        py0_p / h,
        (px0_p + pw_p) / w,
        (py0_p + btn) / h,
    )
    return regions


def hit_test(nx, ny, w=640, h=480):
    """Map a normalized tap (nx,ny) to a button key, or None."""
    for key, (x0, y0, x1, y1) in button_regions(w, h).items():
        if x0 <= nx <= x1 and y0 <= ny <= y1:
            return key
    return None


def _panel(frame, x0, y0, x1, y1, color, alpha):
    """Alpha-blend a filled rect onto `frame` in place."""
    import cv2  # noqa: PLC0415

    x0, x1 = max(0, x0), max(0, x1)
    y0, y1 = max(0, y0), max(0, y1)
    if x1 <= x0 or y1 <= y0:
        return
    overlay = frame.copy()
    cv2.rectangle(overlay, (x0, y0), (x1, y1), color, -1)
    cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0, frame)


def _bracket(frame, x0, y0, x1, y1, arm, color, thick):
    """Draw four L-shaped corner brackets (viewfinder framing)."""
    import cv2  # noqa: PLC0415

    aa = cv2.LINE_AA
    # top-left
    cv2.line(frame, (x0, y0), (x0 + arm, y0), color, thick, aa)
    cv2.line(frame, (x0, y0), (x0, y0 + arm), color, thick, aa)
    # top-right
    cv2.line(frame, (x1, y0), (x1 - arm, y0), color, thick, aa)
    cv2.line(frame, (x1, y0), (x1, y0 + arm), color, thick, aa)
    # bottom-left
    cv2.line(frame, (x0, y1), (x0 + arm, y1), color, thick, aa)
    cv2.line(frame, (x0, y1), (x0, y1 - arm), color, thick, aa)
    # bottom-right
    cv2.line(frame, (x1, y1), (x1 - arm, y1), color, thick, aa)
    cv2.line(frame, (x1, y1), (x1, y1 - arm), color, thick, aa)


def _conf_bar(frame, x, y, w, h, score, color, track, palette):
    """Draw a confidence bar: dim track + filled portion scaled by score."""
    import cv2  # noqa: PLC0415

    score = 0.0 if score < 0 else (1.0 if score > 1 else score)
    cv2.rectangle(frame, (x, y), (x + w, y + h), track, -1)
    fill = int(w * score)
    if fill > 0:
        cv2.rectangle(frame, (x, y), (x + fill, y + h), color, -1)
    cv2.rectangle(frame, (x, y), (x + w, y + h), palette.phos_dk, 1)


def draw_hud(frame, mode, fps, detections, hands, palette=None, preprocess_mode="auto",
             view_mode="camera", model_loading=False, panel_collapsed=False):
    """Draw the HUD overlay onto `frame` (BGR, modified in place). Returns frame."""
    import cv2  # noqa: PLC0415

    p = palette if palette is not None else _PALETTE
    h, w = frame.shape[:2]
    fs = max(1.0, w / 640.0)  # font scale factor: 1.0 at design width, 1.25 at 800px
    row_h = max(22, int(18 * fs))
    aa = cv2.LINE_AA
    f_title = cv2.FONT_HERSHEY_DUPLEX
    f_mono = cv2.FONT_HERSHEY_PLAIN

    # geometry --------------------------------------------------------------
    bar_h = max(34, int(h * 0.11))
    by0 = int(_MODE_Y0 * h)             # top of mode button row
    ctrl_y0 = int(_CTRL_Y0 * h)         # top of gradient/toggle row
    feed_pad = max(6, int(w * 0.012))   # bracket inset from edges

    # === top title bar =====================================================
    _panel(frame, 0, 0, w, bar_h, p.bg, 0.82)
    cv2.line(frame, (0, bar_h), (w, bar_h), p.phos, 1, aa)
    cv2.line(frame, (0, bar_h + 2), (w, bar_h + 2), p.phos_dk, 1, aa)

    # left: brand + status marker (live indicator)
    dot_cx, dot_cy = 16, int(bar_h * 0.5)
    cv2.rectangle(frame, (dot_cx - 4, dot_cy - 4), (dot_cx + 4, dot_cy + 4),
                  p.phos, -1)
    cv2.rectangle(frame, (dot_cx - 7, dot_cy - 7), (dot_cx + 7, dot_cy + 7),
                  p.phos_dk, 1)
    cv2.putText(frame, "AI-PI-CAM", (32, int(bar_h * 0.46)),
                f_title, 0.78 * fs, p.phos, 1, aa)
    (title_w, _), _ = cv2.getTextSize("AI-PI-CAM", f_title, 0.78 * fs, 1)
    cv2.putText(frame, "v" + _VERSION, (32 + title_w + 8, int(bar_h * 0.46)),
                f_mono, 0.95 * fs, p.amber, 1, aa)
    cv2.putText(frame, "VISION  MODULE", (33, int(bar_h * 0.84)),
                f_mono, 0.95 * fs, p.dim, 1, aa)

    # center: mode readout
    mode_lbl = ("LOADING " + mode.upper()) if model_loading else _MODE_LABEL.get(mode, mode.upper())
    cv2.putText(frame, "MODE", (int(w * 0.40), int(bar_h * 0.42)),
                f_mono, 0.9 * fs, p.dim, 1, aa)
    cv2.putText(frame, mode_lbl, (int(w * 0.40), int(bar_h * 0.86)),
                f_title, 0.62 * fs, p.amber, 1, aa)

    # right: FPS value + gauge
    fps_txt = f"{fps:4.1f}"
    (ftw, _), _ = cv2.getTextSize(fps_txt, f_title, 0.7 * fs, 1)
    gauge_w = max(46, int(w * 0.10))
    gx1 = w - 12
    gx0 = gx1 - gauge_w
    fps_x = gx0 - ftw - 8
    cv2.putText(frame, "FPS", (fps_x - 34, int(bar_h * 0.6)),
                f_mono, 0.9 * fs, p.dim, 1, aa)
    cv2.putText(frame, fps_txt, (fps_x, int(bar_h * 0.66)),
                f_title, 0.7 * fs, p.amber, 1, aa)
    # gauge: segmented bar, ~30 fps full scale
    gy0 = int(bar_h * 0.36)
    gy1 = int(bar_h * 0.70)
    cv2.rectangle(frame, (gx0, gy0), (gx1, gy1), p.bg2, -1)
    frac = fps / 30.0
    frac = 0.0 if frac < 0 else (1.0 if frac > 1 else frac)
    segs = 10
    lit = int(round(frac * segs))
    sw = gauge_w / segs
    for i in range(segs):
        sx0 = gx0 + int(i * sw) + 1
        sx1 = gx0 + int((i + 1) * sw) - 1
        if i < lit:
            col = p.phos if frac >= 0.5 else p.amber
            cv2.rectangle(frame, (sx0, gy0 + 1), (sx1, gy1 - 1), col, -1)
        else:
            cv2.rectangle(frame, (sx0, gy0 + 1), (sx1, gy1 - 1), p.amber_dk, 1)
    cv2.rectangle(frame, (gx0, gy0), (gx1, gy1), p.phos_dk, 1)

    # === live-feed viewfinder brackets =====================================
    fx0, fy0 = feed_pad, bar_h + feed_pad
    fx1, fy1 = w - feed_pad, by0 - feed_pad
    arm = max(14, int(w * 0.035))
    _bracket(frame, fx0, fy0, fx1, fy1, arm, p.phos, 2)
    # faint center reticle
    ccx, ccy = w // 2, (fy0 + fy1) // 2
    cv2.line(frame, (ccx - 9, ccy), (ccx - 3, ccy), p.phos_dk, 1, aa)
    cv2.line(frame, (ccx + 3, ccy), (ccx + 9, ccy), p.phos_dk, 1, aa)
    cv2.line(frame, (ccx, ccy - 9), (ccx, ccy - 3), p.phos_dk, 1, aa)
    cv2.line(frame, (ccx, ccy + 3), (ccx, ccy + 9), p.phos_dk, 1, aa)

    # MODEL VIEW badge (top-right of feed area, below title bar)
    if view_mode == "model":
        badge = "MODEL VIEW"
        (btw, bth), _ = cv2.getTextSize(badge, f_mono, 0.8 * fs, 1)
        bx = w - btw - feed_pad - 4
        by_badge = bar_h + feed_pad + bth + 4
        cv2.putText(frame, badge, (bx, by_badge), f_mono, 0.8 * fs, p.amber, 1, aa)

    # === detection panel (top-left, under bar) =============================
    det_items = [("obj", d.label, float(d.score)) for d in detections][:5]
    hand_items = [("hand", f"{(h_.handedness or '').upper()} HAND".strip(), float(h_.score)) for h_ in hands][:3]
    items = det_items + hand_items

    px0 = fx0 + 4
    py0 = fy0 + 6
    pw = max(190, int(w * 0.40))

    # panel_toggle glyph coordinates (top-right corner of the panel header)
    btn_size = 22
    toggle_x = px0 + pw - btn_size - 4
    toggle_y = py0 + 4
    toggle_glyph = "[+]" if panel_collapsed else "[-]"

    if panel_collapsed:
        ph = 30
        _panel(frame, px0, py0, px0 + pw, py0 + ph, p.bg, 0.62)
        cv2.rectangle(frame, (px0, py0), (px0 + pw, py0 + ph), p.phos_dk, 1)
        cv2.rectangle(frame, (px0, py0), (px0 + 3, py0 + ph), p.phos, -1)
        hdr = f"TARGETS  {len(items):02d}"
        cv2.putText(frame, hdr, (px0 + 12, py0 + 16), f_mono, 1.0 * fs, p.phos, 1, aa)
        cv2.putText(frame, toggle_glyph, (toggle_x, py0 + 16),
                    f_mono, 0.72 * fs, p.phos_dk, 1, aa)
        # collapsed — skip separator, items, scanning placeholder
    else:
        n_rows = max(1, len(items))
        ph = 24 + n_rows * row_h + 8
        _panel(frame, px0, py0, px0 + pw, py0 + ph, p.bg, 0.62)
        cv2.rectangle(frame, (px0, py0), (px0 + pw, py0 + ph), p.phos_dk, 1)
        cv2.rectangle(frame, (px0, py0), (px0 + 3, py0 + ph), p.phos, -1)

        hdr = f"TARGETS  {len(items):02d}"
        cv2.putText(frame, hdr, (px0 + 12, py0 + 16), f_mono, 1.0 * fs, p.phos, 1, aa)
        cv2.putText(frame, toggle_glyph, (toggle_x, py0 + 16),
                    f_mono, 0.72 * fs, p.phos_dk, 1, aa)
        cv2.line(frame, (px0 + 10, py0 + 22), (px0 + pw - 8, py0 + 22),
                 p.phos_dk, 1, aa)

        ry = py0 + 24 + 14
        label_x = px0 + 14
        bar_w = 44
        if not items:
            placeholder = "- scanning -"
            max_ph_w = pw - 28
            while placeholder:
                (phw, _), _ = cv2.getTextSize(placeholder, f_mono, 1.0 * fs, 1)
                if phw <= max_ph_w:
                    break
                placeholder = placeholder[:-1]
            cv2.putText(frame, placeholder, (px0 + 14, ry),
                        f_mono, 1.0 * fs, p.dim, 1, aa)
        for kind, name, score in items:
            accent = p.hand if kind == "hand" else p.phos
            # 1. marker square
            cv2.rectangle(frame, (label_x - 4, ry - 9), (label_x + 2, ry - 3),
                          accent, -1)
            # 2. compute bar/score geometry
            score_str = f"{score:.2f}"
            (score_tw, _), _ = cv2.getTextSize(score_str, f_mono, 0.8 * fs, 1)
            score_x = px0 + pw - score_tw - 10
            bar_x = score_x - bar_w - 6
            # 3. confidence bar (drawn BEFORE label so bar background never overwrites label)
            _conf_bar(frame, bar_x, ry - 9, bar_w, 8, score, accent, p.bg2, p)
            # 4. score text
            cv2.putText(frame, score_str, (score_x, ry - 1), f_mono, 0.8 * fs, p.dim, 1, aa)
            # 5. truncate label using getTextSize so it never reaches bar_x
            max_txt_w = bar_x - (label_x + 8) - 6
            text = name
            while text:
                (tw, _), _ = cv2.getTextSize(text, f_mono, 1.0 * fs, 1)
                if tw <= max_txt_w:
                    break
                text = text[:-1]
            # 6. label drawn LAST — paints on top of bar background at boundary
            cv2.putText(frame, text, (label_x + 8, ry),
                        f_mono, 1.0 * fs, p.ink, 1, aa)
            ry += row_h

    # === bottom two-row strip ===============================================
    regions = button_regions(w, h)
    # Full background for both rows
    _panel(frame, 0, by0, w, h, p.bg, 0.88)
    # Top separator (above mode row)
    cv2.line(frame, (0, by0), (w, by0), p.phos, 1, aa)
    cv2.line(frame, (0, by0 + 2), (w, by0 + 2), p.phos_dk, 1, aa)
    # Mid-row separator (between mode row and gradient row) — double amber line signals different zone
    cv2.line(frame, (0, ctrl_y0), (w, ctrl_y0), p.amber_dk, 1, aa)
    cv2.line(frame, (0, ctrl_y0 + 2), (w, ctrl_y0 + 2), p.amber, 1, aa)

    for key, (x0, y0, x1, y1) in regions.items():
        if key == "panel_toggle":
            continue  # not a rendered button — hit region only
        px0b, py0b = int(x0 * w), int(y0 * h)
        px1b, py1b = int(x1 * w), int(y1 * h)

        if key in MODES:
            active = (key == mode)
            label = _MODE_LABEL[key]
            active_fill = p.on_
            active_glow = p.on_dk
        elif key in GRADIENT_MODES:
            active = (key == preprocess_mode)
            label = _GRADIENT_LABEL[key]
            active_fill = p.amber
            active_glow = p.amber_dk
        else:  # view_toggle
            active = (view_mode == "model")
            label = "MDL" if active else "CAM"
            active_fill = p.amber
            active_glow = p.amber_dk

        ix0, iy0 = px0b + 5, py0b + 5
        ix1, iy1 = px1b - 5, py1b - 5

        if active:
            _panel(frame, ix0 - 2, iy0 - 2, ix1 + 2, iy1 + 2, active_glow, 0.55)
            cv2.rectangle(frame, (ix0, iy0), (ix1, iy1), active_fill, -1)
            cv2.rectangle(frame, (ix0, iy0), (ix1, iy1), p.ink, 1)
            tick = 8
            cv2.line(frame, (ix0, iy0), (ix0 + tick, iy0), p.dark, 2, aa)
            cv2.line(frame, (ix1, iy1), (ix1 - tick, iy1), p.dark, 2, aa)
            txt_col = p.dark
        else:
            _panel(frame, ix0, iy0, ix1, iy1, p.bg2, 0.5)
            border_col = p.amber_dk if key in GRADIENT_MODES else p.phos_dk
            cv2.rectangle(frame, (ix0, iy0), (ix1, iy1), border_col, 1)
            txt_col = p.ink

        (tw, th), _ = cv2.getTextSize(label, f_title, 0.72 * fs, 2)
        tx = px0b + (px1b - px0b - tw) // 2
        ty = py0b + (py1b - py0b + th) // 2
        cv2.putText(frame, label, (tx, ty), f_title, 0.72 * fs, txt_col, 2, aa)
        if not active:
            line_col = p.amber_dk if key in GRADIENT_MODES else p.phos_dk
            cv2.line(frame, (tx, ty + 6), (tx + tw, ty + 6), line_col, 1, aa)

    return frame
