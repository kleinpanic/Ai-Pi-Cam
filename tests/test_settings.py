import dataclasses
from pathlib import Path

import pytest

from ai_pi_cam.config.settings import Settings

EXAMPLE_YAML = Path(__file__).parent.parent / "config" / "examples" / "config.example.yaml"


def test_from_yaml_returns_settings_instance():
    s = Settings.from_yaml(EXAMPLE_YAML)
    assert isinstance(s, Settings)


def test_from_yaml_detect_threshold():
    s = Settings.from_yaml(EXAMPLE_YAML)
    assert s.detect_threshold == 0.5


def test_from_yaml_feature_flags_default_false():
    s = Settings.from_yaml(EXAMPLE_YAML)
    assert s.features_notifications_enabled is False
    assert s.features_cloud_enabled is False
    assert s.features_gpio_enabled is False


def test_frozen_raises_on_mutation():
    s = Settings.from_yaml(EXAMPLE_YAML)
    with pytest.raises((dataclasses.FrozenInstanceError, AttributeError)):
        s.detect_threshold = 0.99


def test_from_yaml_missing_optional_uses_default(tmp_path):
    minimal = tmp_path / "minimal.yaml"
    minimal.write_text("model:\n  path: a.tflite\n  labels_path: a.txt\n")
    s = Settings.from_yaml(minimal)
    assert s.detect_threshold == 0.5


def test_settings_no_picamera2_import():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "settings_mod",
        Path(__file__).parent.parent / "src" / "ai_pi_cam" / "config" / "settings.py",
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert hasattr(mod, "Settings")


def test_detect_classes_is_tuple_when_empty():
    s = Settings.from_yaml(EXAMPLE_YAML)
    assert isinstance(s.detect_classes, tuple)
    assert len(s.detect_classes) == 0


def test_settings_detect_every_n_default():
    assert Settings().detect_every_n == 3


def test_settings_detect_every_n_from_yaml(tmp_path):
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text("detect:\n  every_n: 5\n")
    s = Settings.from_yaml(cfg)
    assert s.detect_every_n == 5


def test_settings_detect_every_n_is_int():
    assert type(Settings().detect_every_n) is int


def test_face_tracker_settings_defaults():
    s = Settings()
    assert s.face_id_ttl_seconds == 30.0
    assert s.face_id_cap == 8


def test_preprocess_defaults():
    s = Settings()
    assert s.preprocess_mode == "auto"
    assert s.preprocess_auto_low == 60
    assert s.preprocess_auto_high == 195
    assert s.preprocess_gamma_brighten == 1.5
    assert s.preprocess_gamma_darken == 0.65
    assert s.preprocess_display_filter is False
    assert s.preprocess_clahe_clip == 2.0
    assert s.preprocess_clahe_tile == 8


def test_hud_theme_default():
    assert Settings().hud_theme == "phosphor"


def test_preprocess_from_yaml(tmp_path):
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text("preprocess:\n  mode: gamma_brighten\n")
    s = Settings.from_yaml(cfg)
    assert s.preprocess_mode == "gamma_brighten"


def test_hud_theme_from_yaml(tmp_path):
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text("hud_theme: amber\n")
    s = Settings.from_yaml(cfg)
    assert s.hud_theme == "amber"


def test_inference_threads_default_is_2():
    assert Settings().inference_threads == 2


def test_inference_threads_from_yaml(tmp_path):
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text("runtime:\n  inference_threads: 3\n")
    s = Settings.from_yaml(cfg)
    assert s.inference_threads == 3


def test_default_model_path_matches_example_yaml():
    """WR-02: the dataclass default model_path must point at the model the
    fetch script actually produces and that config.example.yaml references —
    the SSD-MobileNet v2 file, NOT the stale efficientdet_lite0.tflite name."""
    import yaml
    with open(EXAMPLE_YAML) as f:
        example = yaml.safe_load(f)
    example_model = example["model"]["path"]
    assert Settings().model_path == example_model, (
        f"Settings() default {Settings().model_path!r} != example yaml {example_model!r}"
    )
    assert Settings().model_path == "models/ssd_mobilenet_v2_coco_quant_postprocess.tflite"
