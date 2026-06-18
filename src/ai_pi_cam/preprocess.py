"""Inference preprocessing pipeline: gamma LUT, adaptive luma selection, CLAHE."""

import numpy as np

CANNY_LOW = 50
CANNY_HIGH = 150


def compute_luma_stat(rgb_frame):
    """Return (mean_g, std_g) from the green channel of an RGB frame."""
    green = rgb_frame[:, :, 1]
    mean_g = float(green.mean())
    std_g = float(green.std())
    return int(mean_g), std_g


def select_filter(mean_g, mode, low_thresh=60, high_thresh=195):
    """Return the filter name to apply given luma stat and configured mode.

    Non-auto mode passes through unchanged (user-selected fixed filter).
    Auto mode selects based on green-channel mean.
    """
    if mode != "auto":
        return mode
    if mean_g < low_thresh:
        return "gamma_brighten"
    if mean_g > high_thresh:
        return "gamma_darken"
    return "none"


def build_gamma_lut(gamma):
    """Build a 256-entry uint8 LUT for the given gamma value.

    gamma > 1.0 → brightens midtones (lut[128] > 128).
    gamma < 1.0 → darkens midtones (lut[128] < 128).
    gamma = 1.0 → identity.
    """
    indices = np.arange(256, dtype=np.float32)
    lut = np.clip(np.round((indices / 255.0) ** (1.0 / gamma) * 255), 0, 255)
    return lut.astype(np.uint8)


def apply_filter(rgb_frame, filter_name, luts, clahe_obj):
    """Apply a named preprocessing filter to an RGB frame.

    Returns the input frame unchanged for 'none' or any unknown filter_name.
    'grayscale' is a real 3-channel inference transform: RGB→gray→3ch RGB.
    """
    if filter_name == "none":
        return rgb_frame

    if filter_name == "gamma_brighten":
        import cv2  # noqa: PLC0415
        return cv2.LUT(rgb_frame, luts["brighten"])

    if filter_name == "gamma_darken":
        import cv2  # noqa: PLC0415
        return cv2.LUT(rgb_frame, luts["darken"])

    if filter_name == "clahe_l":
        import cv2  # noqa: PLC0415
        lab = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        l_ch = clahe_obj.apply(l_ch)
        lab = cv2.merge([l_ch, a_ch, b_ch])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)

    if filter_name == "gamma_strong_bright":
        import cv2  # noqa: PLC0415
        return cv2.LUT(rgb_frame, luts["strong_bright"])

    if filter_name == "gamma_strong_dark":
        import cv2  # noqa: PLC0415
        return cv2.LUT(rgb_frame, luts["strong_dark"])

    if filter_name == "grayscale":
        import cv2  # noqa: PLC0415
        gray = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2GRAY)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)

    if filter_name == "sat_boost":
        import cv2  # noqa: PLC0415
        import numpy as np  # noqa: PLC0415
        hsv = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * 1.5, 0, 255)
        return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)

    if filter_name == "hist_eq":
        import cv2  # noqa: PLC0415
        bgr = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR)
        b, g, r = cv2.split(bgr)
        bgr_eq = cv2.merge([cv2.equalizeHist(b), cv2.equalizeHist(g), cv2.equalizeHist(r)])
        return cv2.cvtColor(bgr_eq, cv2.COLOR_BGR2RGB)

    if filter_name == "otsu_thresh":
        import cv2  # noqa: PLC0415
        gray = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2GRAY)
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        return cv2.cvtColor(binary, cv2.COLOR_GRAY2RGB)

    if filter_name == "canny_edge":
        import cv2  # noqa: PLC0415
        gray = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(gray, CANNY_LOW, CANNY_HIGH)
        return cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB)

    return rgb_frame
