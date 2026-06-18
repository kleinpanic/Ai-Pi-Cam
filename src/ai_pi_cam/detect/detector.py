import numpy as np
from PIL import Image

from ai_edge_litert.interpreter import Interpreter

from .labels import Detection, load_labels

COCO_ANIMAL_CLASSES = frozenset({
    "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe",
})


def _iou(a, b):
    """IoU of two normalized (x1,y1,x2,y2) boxes."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _dedup_same_label(dets, iou_thresh=0.5):
    """Greedy NMS across SAME-label detections: SSD postprocess occasionally emits
    two overlapping boxes for one object (e.g. a person boxed twice). Keep the
    highest-score box and suppress same-label boxes overlapping it beyond iou_thresh."""
    kept = []
    for d in sorted(dets, key=lambda x: x.score, reverse=True):
        if any(k.label == d.label and _iou(k.box, d.box) > iou_thresh for k in kept):
            continue
        kept.append(d)
    return kept


class Detector:
    def __init__(self, model_path, labels_path, threshold, classes, num_threads=4):
        self._interp = Interpreter(model_path=model_path, num_threads=num_threads)
        self._interp.allocate_tensors()
        self._inp = self._interp.get_input_details()[0]
        self._out = self._interp.get_output_details()
        self._is_quantized = (self._inp["dtype"] == np.uint8)
        self._input_size = self._inp["shape"][1]  # 300 for SSD, 320 for EfficientDet
        self._threshold = threshold
        self._allowed = set(classes)  # empty set = all classes pass
        self._labels = load_labels(labels_path)

    def detect(self, rgb_frame):
        """
        Accept an (H, W, 3) uint8 RGB numpy array.
        Returns list[Detection] with box=(x1,y1,x2,y2) NORMALIZED to [0,1].
        Normalized coords are resolution-independent: inference runs on the small
        lores frame but the annotator scales boxes to whatever frame it draws on
        (the larger main/display frame), so boxes land correctly at any resolution.
        Caller is responsible for providing RGB (not BGR).
        """
        s = self._input_size
        img_resized = np.array(
            Image.fromarray(rgb_frame).resize((s, s)), dtype=np.uint8
        )
        inp = np.expand_dims(img_resized, axis=0)  # [1, s, s, 3]
        if not self._is_quantized:
            inp = (inp.astype(np.float32) - 127.5) / 127.5

        self._interp.set_tensor(self._inp["index"], inp)
        self._interp.invoke()

        # Use out[i]['index'] — never the raw integer 0..3 — because the actual
        # tensor index is model-specific (e.g. SSD outputs at tensor 259, not 0).
        boxes   = self._interp.get_tensor(self._out[0]["index"])[0]  # [N,4] ymin,xmin,ymax,xmax
        classes = self._interp.get_tensor(self._out[1]["index"])[0]  # [N] float class indices
        scores  = self._interp.get_tensor(self._out[2]["index"])[0]  # [N] float scores
        count   = int(self._interp.get_tensor(self._out[3]["index"])[0])

        results = []
        for i in range(count):
            score = float(scores[i])
            if score < self._threshold:
                continue
            cls_idx = int(classes[i])
            if cls_idx < 0 or cls_idx >= len(self._labels):
                continue  # out-of-range class index — drop rather than emit an unlabeled box
            label = self._labels[cls_idx]
            if label == "n/a":
                continue
            if self._allowed and label not in self._allowed:
                continue
            ymin, xmin, ymax, xmax = boxes[i]
            # Clip to [0,1] — the model can emit slightly out-of-frame coords.
            box = (
                float(min(max(xmin, 0.0), 1.0)), float(min(max(ymin, 0.0), 1.0)),
                float(min(max(xmax, 0.0), 1.0)), float(min(max(ymax, 0.0), 1.0)),
            )
            results.append(Detection(box=box, label=label, score=score))
        return _dedup_same_label(results)
