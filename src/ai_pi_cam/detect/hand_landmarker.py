import numpy as np
from PIL import Image

from ai_edge_litert.interpreter import Interpreter


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


# CR-03: near-symmetric / flat hand poses drive the wrist->index->pinky cross
# product toward 0, where tiny landmark jitter flips its sign frame-to-frame and
# the handedness label oscillates. Inside this dead-band the chirality is not
# reliably determined, so keep the previous label rather than flip on noise. The
# margin is in cross-product units (normalized [0,1] landmark coords); ~0.01
# corresponds to a clearly-resolved pose at the resolutions used here.
_HANDEDNESS_DEADBAND = 0.01


def _geometric_handedness(points, prev=None, deadband=_HANDEDNESS_DEADBAND):
    # Sign corrected for mirrored camera (mounted ~180 degrees): cross>0 means
    # Left in the mirrored feed. Verified live on-Pi 2026-06-17 UAT (inverted).
    # Unit-tested in test_hand_tracking.py::test_geometric_handedness_*.
    # Add @kp-verified marker once confirmed live on-Pi this phase.
    wx, wy = points[0]
    ix, iy = points[5]
    px, py = points[17]
    cross = (ix - wx) * (py - wy) - (iy - wy) * (px - wx)
    # CR-03 hysteresis: inside the dead-band the pose is too near-symmetric to call
    # reliably — keep the previous label (if any) instead of flipping on jitter.
    if prev in ("Left", "Right") and abs(cross) < deadband:
        return prev
    return "Left" if cross > 0 else "Right"


class HandLandmarker:
    """hand_landmark_lite.tflite — 21-point hand landmark regressor.

    Input  `input_1` [1,224,224,3] float32, pixel/255.0.
    Outputs (read via out[i]['index'] — tensor order is NOT the output index):
      out[0] Identity   [1,63] → 21×(x,y,z), x/y in 0..224 crop pixels → /224 crop-normalized
      out[1] Identity_1 [1,1]  → presence logit → sigmoid
      out[2] Identity_2 [1,1]  → handedness logit → sigmoid (>0.5 vs <0.5)
      out[3] Identity_3 [1,63] → world coords (ignored for v1)
    """

    _INPUT = 224

    def __init__(self, model_path, num_threads=4):
        self._interp = Interpreter(model_path=model_path, num_threads=num_threads)
        self._interp.allocate_tensors()
        self._inp = self._interp.get_input_details()[0]
        self._out = self._interp.get_output_details()

    def landmark(self, rgb_crop, prev_handedness=None):
        """Accept an (H,W,3) uint8 RGB crop (any size; resized to 224).

        prev_handedness : the track's last stable handedness ("Left"/"Right" or
          None). CR-03: feeds the geometric chirality dead-band so a near-symmetric
          pose keeps the previous label instead of flipping on landmark jitter.

        Returns (points_norm, presence, handedness):
          points_norm : list of 21 (x, y) floats normalized [0,1] to the crop
          presence    : float in [0,1]
          handedness  : "Right" if sigmoid(logit) > 0.5 else "Left"
        """
        s = self._INPUT
        img = np.array(Image.fromarray(rgb_crop).resize((s, s)), dtype=np.float32)
        inp = np.expand_dims(img / 255.0, axis=0)  # [1,224,224,3] float32

        self._interp.set_tensor(self._inp["index"], inp)
        self._interp.invoke()

        raw_landmarks = self._interp.get_tensor(self._out[0]["index"])[0]  # [63]
        presence_logit = self._interp.get_tensor(self._out[1]["index"])[0][0]
        # out[2] (model handedness) intentionally unused — unreliable on the lite model;
        # handedness is derived geometrically below from the landmarks instead.

        lm = raw_landmarks.reshape(21, 3)
        xy = lm[:, :2] / float(s)  # crop-normalized [0,1]
        points = [(float(x), float(y)) for x, y in xy]

        presence = float(_sigmoid(presence_logit))
        handedness = _geometric_handedness(points, prev=prev_handedness)

        return points, presence, handedness
