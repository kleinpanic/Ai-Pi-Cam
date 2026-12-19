import numpy as np
import pytest

from ai_pi_cam.preprocess import compute_luma_stat, select_filter, build_gamma_lut, apply_filter

try:
    import cv2 as _cv2  # noqa: F401  (availability probe)
    _HAS_CV2 = True
except ImportError:
    _HAS_CV2 = False


def test_compute_luma_stat_dark():
    frame = np.full((4, 4, 3), [10, 20, 10], dtype=np.uint8)
    mean_g, std_g = compute_luma_stat(frame)
    assert mean_g == 20
    assert std_g == 0.0


def test_compute_luma_stat_bright():
    frame = np.full((4, 4, 3), [200, 210, 200], dtype=np.uint8)
    mean_g, _ = compute_luma_stat(frame)
    assert mean_g == 210


def test_select_filter_auto_dark():
    assert select_filter(50, "auto") == "gamma_brighten"


def test_select_filter_auto_bright():
    assert select_filter(200, "auto") == "gamma_darken"


def test_select_filter_auto_normal():
    assert select_filter(128, "auto") == "none"


def test_select_filter_fixed_passthrough():
    assert select_filter(50, "gamma_darken") == "gamma_darken"
    assert select_filter(200, "none") == "none"


def test_gamma_lut_brighten_raises_midtone():
    lut = build_gamma_lut(1.5)
    assert lut.dtype == np.uint8
    assert len(lut) == 256
    assert int(lut[128]) > 128


def test_gamma_lut_darken_lowers_midtone():
    lut = build_gamma_lut(0.65)
    assert int(lut[128]) < 128


def test_gamma_lut_identity():
    lut = build_gamma_lut(1.0)
    assert int(lut[128]) == 128
    assert int(lut[0]) == 0
    assert int(lut[255]) == 255


def test_passthrough_returns_same_object():
    frame = np.full((4, 4, 3), 50, dtype=np.uint8)
    luts = {}
    result = apply_filter(frame, "none", luts, None)
    assert result is frame


def test_passthrough_unknown_filter():
    frame = np.full((4, 4, 3), 50, dtype=np.uint8)
    result = apply_filter(frame, "unknown_filter_xyz", {}, None)
    assert result is frame


@pytest.mark.skipif(not _HAS_CV2, reason="cv2 not available on host")
def test_gamma_brighten_increases_mean():
    dark_frame = np.full((4, 4, 3), 30, dtype=np.uint8)
    lut_b = build_gamma_lut(1.5)
    luts = {"brighten": lut_b, "darken": build_gamma_lut(0.65)}
    result = apply_filter(dark_frame, "gamma_brighten", luts, None)
    assert result.mean() > dark_frame.mean()


# PRE-01: gamma_strong_bright raises mean by >= 60 DN at 128 baseline
@pytest.mark.skipif(not _HAS_CV2, reason="cv2 not available on host")
def test_gamma_strong_bright():
    frame = np.full((8, 8, 3), 128, dtype=np.uint8)
    luts = {"strong_bright": build_gamma_lut(2.5), "strong_dark": build_gamma_lut(0.35)}
    result = apply_filter(frame, "gamma_strong_bright", luts, None)
    assert result.mean() > 128 + 60


# PRE-02: gamma_strong_dark lowers mean by >= 60 DN at 128 baseline
@pytest.mark.skipif(not _HAS_CV2, reason="cv2 not available on host")
def test_gamma_strong_dark():
    frame = np.full((8, 8, 3), 128, dtype=np.uint8)
    luts = {"strong_bright": build_gamma_lut(2.5), "strong_dark": build_gamma_lut(0.35)}
    result = apply_filter(frame, "gamma_strong_dark", luts, None)
    assert result.mean() < 128 - 60


# PRE-03: grayscale returns 3-channel uint8 with all channels equal
@pytest.mark.skipif(not _HAS_CV2, reason="cv2 not available on host")
def test_grayscale_three_channel():
    frame = np.full((8, 8, 3), [100, 150, 80], dtype=np.uint8)
    result = apply_filter(frame, "grayscale", {}, None)
    assert result.shape == (8, 8, 3)
    assert result.dtype == np.uint8
    # All three channels must be identical (gray converted back to 3-ch)
    assert np.array_equal(result[:, :, 0], result[:, :, 1])
    assert np.array_equal(result[:, :, 1], result[:, :, 2])


# PRE-04: sat_boost returns same shape/dtype; S-channel mean not less than original
@pytest.mark.skipif(not _HAS_CV2, reason="cv2 not available on host")
def test_sat_boost_increases_saturation():
    import cv2
    # A mid-saturation red frame: RGB [200, 50, 50]
    frame = np.full((8, 8, 3), [200, 50, 50], dtype=np.uint8)
    result = apply_filter(frame, "sat_boost", {}, None)
    assert result.shape == (8, 8, 3)
    assert result.dtype == np.uint8
    # S-channel in HSV: original vs boosted
    orig_hsv = cv2.cvtColor(frame, cv2.COLOR_RGB2HSV)
    res_hsv = cv2.cvtColor(result, cv2.COLOR_RGB2HSV)
    assert float(res_hsv[:, :, 1].mean()) >= float(orig_hsv[:, :, 1].mean())


# PRE-05: hist_eq returns 3-channel uint8
@pytest.mark.skipif(not _HAS_CV2, reason="cv2 not available on host")
def test_hist_eq_three_channel():
    frame = np.random.randint(0, 256, (8, 8, 3), dtype=np.uint8)
    result = apply_filter(frame, "hist_eq", {}, None)
    assert result.shape == (8, 8, 3)
    assert result.dtype == np.uint8


# Non-cv2 test: VALID_PREPROCESS_MODES covers all new keys
def test_valid_preprocess_modes_extended():
    from ai_pi_cam.web.state import AppState
    for key in ("gamma_strong_bright", "gamma_strong_dark", "grayscale", "sat_boost", "hist_eq"):
        assert key in AppState.VALID_PREPROCESS_MODES, f"Missing from VALID_PREPROCESS_MODES: {key}"


# LUT comparison test: strong variants are stronger than gentle variants
def test_luts_dict_has_strong_keys():
    lut_strong_bright = build_gamma_lut(2.5)
    lut_gentle_bright = build_gamma_lut(1.5)
    lut_strong_dark = build_gamma_lut(0.35)
    lut_gentle_dark = build_gamma_lut(0.65)
    # strong brightening raises midtone more than gentle
    assert int(lut_strong_bright[128]) > int(lut_gentle_bright[128])
    # strong darkening lowers midtone more than gentle
    assert int(lut_strong_dark[128]) < int(lut_gentle_dark[128])


# PRE-06: otsu_thresh produces near-binary output with two distinct values on mixed frame
@pytest.mark.skipif(not _HAS_CV2, reason="cv2 not available on host")
def test_otsu_thresh_binary():
    frame = np.zeros((8, 8, 3), dtype=np.uint8)
    frame[:, :4] = 30
    frame[:, 4:] = 220
    result = apply_filter(frame, "otsu_thresh", {}, None)
    vals = set(result.flatten().tolist())
    assert vals <= {0, 255}, f"Expected only {{0, 255}}, got {vals}"
    assert 0 in vals and 255 in vals, "Expected both 0 and 255 in otsu output on mixed frame"


@pytest.mark.skipif(not _HAS_CV2, reason="cv2 not available on host")
def test_otsu_thresh_shape_dtype():
    frame = np.random.randint(0, 256, (8, 8, 3), dtype=np.uint8)
    result = apply_filter(frame, "otsu_thresh", {}, None)
    assert result.shape == frame.shape
    assert result.dtype == np.uint8


# PRE-07: canny_edge returns all-zero on a uniform frame (no edges)
@pytest.mark.skipif(not _HAS_CV2, reason="cv2 not available on host")
def test_canny_edge_uniform_is_zero():
    frame = np.full((8, 8, 3), 128, dtype=np.uint8)
    result = apply_filter(frame, "canny_edge", {}, None)
    assert result.max() == 0, "Uniform frame should produce no edges"


@pytest.mark.skipif(not _HAS_CV2, reason="cv2 not available on host")
def test_canny_edge_step_has_edges():
    frame = np.zeros((8, 16, 3), dtype=np.uint8)
    frame[:, 8:] = 255
    result = apply_filter(frame, "canny_edge", {}, None)
    assert result.max() > 0, "Step edge frame should produce non-zero Canny output"


@pytest.mark.skipif(not _HAS_CV2, reason="cv2 not available on host")
def test_canny_edge_shape_dtype():
    frame = np.random.randint(0, 256, (8, 8, 3), dtype=np.uint8)
    result = apply_filter(frame, "canny_edge", {}, None)
    assert result.shape == frame.shape
    assert result.dtype == np.uint8


# Non-cv2: new keys present in VALID_PREPROCESS_MODES
def test_valid_preprocess_modes_has_new_keys():
    from ai_pi_cam.web.state import AppState
    assert "otsu_thresh" in AppState.VALID_PREPROCESS_MODES
    assert "canny_edge" in AppState.VALID_PREPROCESS_MODES


# Non-cv2 test: set_preprocess_mode accepts new keys, rejects unknown
def test_set_preprocess_mode_new_keys():
    from unittest.mock import MagicMock
    from ai_pi_cam.web.state import AppState
    mock_settings = MagicMock()
    mock_settings.detect_mode = "coco"
    mock_settings.preprocess_mode = "auto"
    mock_settings.hud_theme = "phosphor"
    mock_settings.hand_threshold = 0.4
    mock_settings.detect_threshold = 0.5
    state = AppState(mock_settings)
    assert state.set_preprocess_mode("gamma_strong_bright") is True
    assert state.set_preprocess_mode("invalid_key") is False
