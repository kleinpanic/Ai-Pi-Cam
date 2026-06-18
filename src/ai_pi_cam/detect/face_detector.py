import numpy as np
from PIL import Image

from ai_edge_litert.interpreter import Interpreter

from .labels import Detection

# BlazeFace short-range canonical anchor config.
# Input is 128x128 (confirmed by dumping get_input_details on-device 2026-06-17 —
# the research note's 192 was MEDIUM-confidence and wrong for the short-range model).
# This config produces exactly 896 anchors, matching the model's [1,896,*] outputs.
_FACE_ANCHOR_CFG = dict(
    input_size=128,
    num_layers=4,
    min_scale=0.1484375,
    max_scale=0.75,
    anchor_offset_x=0.5,
    anchor_offset_y=0.5,
    strides=[8, 16, 16, 16],
    aspect_ratios=[1.0],
    fixed_anchor_size=True,
    interpolated_scale_aspect_ratio=1.0,
)


def _calculate_scale(min_scale, max_scale, stride_index, num_strides):
    if num_strides == 1:
        return (min_scale + max_scale) * 0.5
    return min_scale + (max_scale - min_scale) * stride_index / (num_strides - 1)


def _generate_anchors(cfg):
    """
    MediaPipe SsdAnchorsCalculator algorithm.
    Returns float32 array [N, 4] = (cx, cy, w, h) in normalized [0,1] coords.
    With fixed_anchor_size=True every anchor has w=h=1.0.
    """
    input_size = cfg["input_size"]
    strides = cfg["strides"]
    num_layers = cfg["num_layers"]
    aspect_ratios = cfg["aspect_ratios"]
    interpolated_scale_aspect_ratio = cfg["interpolated_scale_aspect_ratio"]
    anchor_offset_x = cfg["anchor_offset_x"]
    anchor_offset_y = cfg["anchor_offset_y"]
    fixed_anchor_size = cfg["fixed_anchor_size"]

    anchors = []
    layer_id = 0
    while layer_id < num_layers:
        last_same_stride_layer = layer_id
        while (
            last_same_stride_layer < num_layers
            and strides[last_same_stride_layer] == strides[layer_id]
        ):
            last_same_stride_layer += 1

        # Number of feature map cells along one side at this stride
        stride = strides[layer_id]
        feature_map_size = int(input_size / stride)

        # Scales for this group of layers
        scales = []
        for i in range(layer_id, last_same_stride_layer):
            scale = _calculate_scale(
                cfg["min_scale"], cfg["max_scale"], i, num_layers
            )
            scales.append(scale)
        if last_same_stride_layer < num_layers:
            scale_next = _calculate_scale(
                cfg["min_scale"], cfg["max_scale"], last_same_stride_layer, num_layers
            )
        else:
            scale_next = 1.0

        # Build (scale, aspect_ratio) pairs, one anchor per pair per cell
        aspect_scale_pairs = []
        for s in scales:
            for ar in aspect_ratios:
                aspect_scale_pairs.append((s, ar))
            # interpolated scale anchor (aspect_ratio = interpolated_scale_aspect_ratio)
            if interpolated_scale_aspect_ratio > 0.0:
                scale_interp = (s * scale_next) ** 0.5
                aspect_scale_pairs.append((scale_interp, interpolated_scale_aspect_ratio))

        for y in range(feature_map_size):
            for x in range(feature_map_size):
                cx = (x + anchor_offset_x) / feature_map_size
                cy = (y + anchor_offset_y) / feature_map_size
                for s, ar in aspect_scale_pairs:
                    if fixed_anchor_size:
                        w = 1.0
                        h = 1.0
                    else:
                        w = s * (ar ** 0.5)
                        h = s / (ar ** 0.5)
                    anchors.append((cx, cy, w, h))

        layer_id = last_same_stride_layer

    return np.array(anchors, dtype=np.float32)


def _sigmoid(x):
    # Clip to avoid exp() overflow warnings on the ~896 raw anchor logits each frame.
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _decode_boxes(regressors, anchors, input_size):
    """
    Decode raw regressor outputs into normalized boxes.
    regressors: [N, 16] — first 4 values are box deltas (cx, cy, w, h);
                the trailing 12 are 6 keypoint (x,y) pairs, ignored for box-only detection.
    anchors:    [N, 4]  — (cx, cy, w, h) normalized
    Returns [N, 4] normalized (xmin, ymin, xmax, ymax).
    """
    scale = float(input_size)
    acx = anchors[:, 0]
    acy = anchors[:, 1]
    aw = anchors[:, 2]
    ah = anchors[:, 3]

    cx = regressors[:, 0] / scale * aw + acx
    cy = regressors[:, 1] / scale * ah + acy
    w  = regressors[:, 2] / scale * aw
    h  = regressors[:, 3] / scale * ah

    xmin = cx - w / 2.0
    ymin = cy - h / 2.0
    xmax = cx + w / 2.0
    ymax = cy + h / 2.0

    return np.stack([xmin, ymin, xmax, ymax], axis=1)


class FaceDetector:
    def __init__(self, model_path, threshold=0.5, num_threads=4):
        self._interp = Interpreter(model_path=model_path, num_threads=num_threads)
        self._interp.allocate_tensors()
        self._inp = self._interp.get_input_details()[0]
        self._out = self._interp.get_output_details()
        self._threshold = threshold
        # Input side length from the live model (128 for short-range).
        self._input_size = int(self._inp["shape"][1])
        # Generate and cache anchors once at init.
        self._anchors = _generate_anchors(_FACE_ANCHOR_CFG)
        # The generated anchor count MUST equal the model's per-anchor output dim
        # (regressors/scores are [1, N_anchors, *]) — derived + asserted, never a
        # hardcoded prose number. Research tagged the 896/192 figures MEDIUM.
        model_anchors = int(self._out[0]["shape"][1])
        assert len(self._anchors) == model_anchors, (
            f"Anchor count {len(self._anchors)} != model output dim {model_anchors}"
        )
        # Select outputs by trailing-dim shape, not positional order: the [.,.,16]
        # tensor is the box/keypoint regressors, the [.,.,1] tensor is the per-anchor
        # scores. Robust to a transposed output order in a re-exported model.
        self._reg_out, self._score_out = self._select_output_indices()

    def _select_output_indices(self):
        reg_idx = score_idx = None
        for o in self._out:
            last = int(o["shape"][-1])
            if last == 16:
                reg_idx = o["index"]
            elif last == 1:
                score_idx = o["index"]
        if reg_idx is None or score_idx is None:
            # Unexpected model — fall back to positional order (regressors, scores).
            reg_idx = self._out[0]["index"]
            score_idx = self._out[1]["index"]
        return reg_idx, score_idx

    def detect(self, rgb_frame):
        """
        Accept an (H, W, 3) uint8 RGB numpy array.
        Returns list[Detection] with box=(x1,y1,x2,y2) NORMALIZED to [0,1], label="face".
        """
        s = self._input_size
        img = np.array(Image.fromarray(rgb_frame).resize((s, s)), dtype=np.float32)
        inp = np.expand_dims(img / 255.0, axis=0)  # [1,s,s,3] float32

        self._interp.set_tensor(self._inp["index"], inp)
        self._interp.invoke()

        # regressors [1,896,16]; classificators (per-anchor score) [1,896,1].
        # Output tensors selected by shape at init (self._reg_out / self._score_out)
        # so a transposed-order re-export still decodes correctly.
        regressors = self._interp.get_tensor(self._reg_out)[0]   # [896,16]
        raw_scores = self._interp.get_tensor(self._score_out)[0]  # [896,1]

        scores = _sigmoid(raw_scores[:, 0])
        mask = scores >= self._threshold
        if not mask.any():
            return []

        boxes_xyxy = _decode_boxes(regressors, self._anchors, s)
        kept_boxes = boxes_xyxy[mask]
        kept_scores = scores[mask]

        # NMS via cv2 — import deferred so this module loads without cv2 at import time
        import cv2  # noqa: PLC0415

        # cv2.dnn.NMSBoxes expects [x,y,w,h] in pixel-like coords; use input-size scale
        nms_input = []
        for b in kept_boxes:
            xmin, ymin, xmax, ymax = b
            nms_input.append([float(xmin * s), float(ymin * s),
                              float((xmax - xmin) * s), float((ymax - ymin) * s)])

        indices = cv2.dnn.NMSBoxes(
            nms_input,
            kept_scores.tolist(),
            score_threshold=self._threshold,
            nms_threshold=0.3,
        )

        results = []
        if len(indices) > 0:
            flat = indices.flatten() if hasattr(indices, "flatten") else list(indices)
            for idx in flat:
                xmin, ymin, xmax, ymax = kept_boxes[idx]
                box = (
                    float(min(max(xmin, 0.0), 1.0)),
                    float(min(max(ymin, 0.0), 1.0)),
                    float(min(max(xmax, 0.0), 1.0)),
                    float(min(max(ymax, 0.0), 1.0)),
                )
                results.append(Detection(box=box, label="face", score=float(kept_scores[idx])))
        return results
