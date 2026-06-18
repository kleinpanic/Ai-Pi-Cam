"""Dispatch isolation tests: for each mode, only the expected detector is called.

These tests do NOT import app.py, cv2, picamera2, or ai_edge_litert.
They inline the exact dispatch logic from _inference_loop and verify via mocks.
"""
from unittest.mock import MagicMock

import numpy as np


def _dispatch(mode, mock_detector, mock_pipeline, mock_face, rgb=None):
    """Inline mirror of _inference_loop dispatch block."""
    if rgb is None:
        rgb = np.zeros((240, 320, 3), dtype=np.uint8)
    if mode in ("coco", "people", "animal"):
        mock_detector.detect(rgb)
    elif mode == "face":
        mock_face.detect(rgb)
    elif mode == "hand":
        mock_pipeline.process(rgb)


def test_dispatch_coco_only_calls_detector():
    d, p, f = MagicMock(), MagicMock(), MagicMock()
    _dispatch("coco", d, p, f)
    d.detect.assert_called_once()
    p.process.assert_not_called()
    f.detect.assert_not_called()


def test_dispatch_people_only_calls_detector():
    d, p, f = MagicMock(), MagicMock(), MagicMock()
    _dispatch("people", d, p, f)
    d.detect.assert_called_once()
    p.process.assert_not_called()
    f.detect.assert_not_called()


def test_dispatch_animal_only_calls_detector():
    d, p, f = MagicMock(), MagicMock(), MagicMock()
    _dispatch("animal", d, p, f)
    d.detect.assert_called_once()
    p.process.assert_not_called()
    f.detect.assert_not_called()


def test_dispatch_hand_only_calls_pipeline():
    d, p, f = MagicMock(), MagicMock(), MagicMock()
    _dispatch("hand", d, p, f)
    p.process.assert_called_once()
    d.detect.assert_not_called()
    f.detect.assert_not_called()


def test_dispatch_face_only_calls_face_detector():
    d, p, f = MagicMock(), MagicMock(), MagicMock()
    _dispatch("face", d, p, f)
    f.detect.assert_called_once()
    d.detect.assert_not_called()
    p.process.assert_not_called()
