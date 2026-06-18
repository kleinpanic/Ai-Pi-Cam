import dataclasses
import os
from pathlib import Path

import yaml

try:
    from dotenv import load_dotenv as _load_dotenv
except ImportError:
    def _load_dotenv(**_kw):
        pass


@dataclasses.dataclass(frozen=True)
class Settings:
    model_path: str = "models/ssd_mobilenet_v2_coco_quant_postprocess.tflite"
    labels_path: str = "models/coco_labels.txt"
    resolution_main: tuple = (640, 480)
    resolution_lores: tuple = (320, 240)
    detect_threshold: float = 0.5
    detect_classes: tuple = ()
    detect_every_n: int = 3
    detect_mode: str = "coco"  # coco | hand | people | face | animal
    hand_model_path: str = "models/palm_detection_lite.tflite"
    hand_landmark_path: str = "models/hand_landmark_lite.tflite"
    hand_threshold: float = 0.40
    hand_presence_threshold: float = 0.55
    hand_sweep_interval_s: float = 1.0
    hand_palm_confirm: float = 0.70
    face_model_path: str = "models/blaze_face_short_range.tflite"
    face_threshold: float = 0.5
    face_id_ttl_seconds: float = 30.0
    face_id_cap: int = 8
    face_id_long_ttl_seconds: float = 600.0
    person_id_ttl_seconds: float = 30.0
    person_id_long_ttl_seconds: float = 600.0
    person_id_cap: int = 8
    output_dir: str = "output/"
    headless: bool = False
    preview_fps: int = 30
    inference_threads: int = 2
    exposure_ev: float = 0.7  # +EV nudge so backlit subjects aren't crushed to silhouette
    web_host: str = "0.0.0.0"
    web_port: int = 8080
    event_cooldown_seconds: float = 30.0
    event_tail_seconds: float = 5.0
    event_min_frames: int = 3
    features_notifications_enabled: bool = False
    features_cloud_enabled: bool = False
    features_gpio_enabled: bool = False
    preprocess_mode: str = "auto"
    preprocess_auto_low: int = 60
    preprocess_auto_high: int = 195
    preprocess_gamma_brighten: float = 1.5
    preprocess_gamma_darken: float = 0.65
    preprocess_display_filter: bool = False
    preprocess_clahe_clip: float = 2.0
    preprocess_clahe_tile: int = 8
    hud_theme: str = "phosphor"

    @classmethod
    def from_yaml(cls, path):
        _load_dotenv()
        with open(path) as f:
            d = yaml.safe_load(f) or {}

        m = d.get("model", {})
        cam = d.get("camera", {})
        det = d.get("detect", {})
        out = d.get("output", {})
        rt = d.get("runtime", {})
        prep = d.get("preprocess", {})
        web = d.get("web", {})
        ev = d.get("events", {})
        feat = d.get("features", {})

        raw_main = cam.get("resolution_main", [640, 480])
        raw_lores = cam.get("resolution_lores", [320, 240])
        raw_classes = det.get("classes", [])

        web_port = int(os.environ.get("WEB_PORT") or web.get("port", 8080))

        return cls(
            model_path=os.environ.get("MODEL_PATH") or m.get("path", "models/ssd_mobilenet_v2_coco_quant_postprocess.tflite"),
            labels_path=os.environ.get("LABELS_PATH") or m.get("labels_path", "models/coco_labels.txt"),
            resolution_main=tuple(raw_main),
            resolution_lores=tuple(raw_lores),
            detect_threshold=float(det.get("threshold", 0.5)),
            detect_classes=tuple(raw_classes) if raw_classes else (),
            detect_every_n=int(det.get("every_n", 3)),
            detect_mode=str(det.get("mode", "coco")),
            hand_model_path=m.get("hand_path", "models/palm_detection_lite.tflite"),
            hand_landmark_path=m.get("hand_landmark_path", "models/hand_landmark_lite.tflite"),
            hand_threshold=float(det.get("hand_threshold", 0.40)),
            hand_presence_threshold=float(det.get("hand_presence_threshold", 0.55)),
            hand_sweep_interval_s=float(det.get("hand_sweep_interval_s", 1.0)),
            hand_palm_confirm=float(det.get("hand_palm_confirm", 0.70)),
            face_model_path=m.get("face_path", "models/blaze_face_short_range.tflite"),
            face_threshold=float(det.get("face_threshold", 0.5)),
            face_id_ttl_seconds=float(det.get("face_id_ttl_seconds", 30.0)),
            face_id_cap=int(det.get("face_id_cap", 8)),
            face_id_long_ttl_seconds=float(det.get("face_id_long_ttl_seconds", 600.0)),
            person_id_ttl_seconds=float(det.get("person_id_ttl_seconds", 30.0)),
            person_id_long_ttl_seconds=float(det.get("person_id_long_ttl_seconds", 600.0)),
            person_id_cap=int(det.get("person_id_cap", 8)),
            output_dir=os.environ.get("OUTPUT_DIR") or out.get("dir", "output/"),
            headless=bool(rt.get("headless", False)),
            preview_fps=int(rt.get("preview_fps", 30)),
            inference_threads=max(1, min(8, int(rt.get("inference_threads", 2)))),
            web_host=os.environ.get("WEB_HOST") or web.get("host", "0.0.0.0"),
            web_port=web_port,
            event_cooldown_seconds=float(ev.get("cooldown_seconds", 30.0)),
            event_tail_seconds=float(ev.get("tail_seconds", 5.0)),
            event_min_frames=int(ev.get("min_frames", 3)),
            features_notifications_enabled=bool(feat.get("notifications_enabled", False)),
            features_cloud_enabled=bool(feat.get("cloud_enabled", False)),
            features_gpio_enabled=bool(feat.get("gpio_enabled", False)),
            preprocess_mode=str(prep.get("mode", "auto")),
            preprocess_auto_low=int(prep.get("auto_low_thresh", 60)),
            preprocess_auto_high=int(prep.get("auto_high_thresh", 195)),
            preprocess_gamma_brighten=float(prep.get("gamma_brighten", 1.5)),
            preprocess_gamma_darken=float(prep.get("gamma_darken", 0.65)),
            preprocess_display_filter=bool(prep.get("display_filter", False)),
            preprocess_clahe_clip=max(1.0, min(40.0, float(prep.get("clahe_clip", 2.0)))),
            preprocess_clahe_tile=max(1, int(prep.get("clahe_tile", 8))),
            hud_theme=str(d.get("hud_theme", "phosphor")),
        )
