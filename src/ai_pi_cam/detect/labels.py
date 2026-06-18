import dataclasses


@dataclasses.dataclass
class Detection:
    box: tuple   # (x1, y1, x2, y2) normalized [0,1]
    label: str
    score: float


@dataclasses.dataclass
class Hand:
    landmarks: list  # 21 (x, y) tuples, normalized [0,1] to the full frame
    box: tuple       # (x1, y1, x2, y2) normalized [0,1] — the palm box
    score: float     # presence score from the landmark model
    handedness: str  # "Left" or "Right"
    identity: str = dataclasses.field(default=None)  # "RIGHT HAND 1" etc. — set by HandTracker


def load_labels(path: str) -> list:
    with open(path) as f:
        return [line.strip() for line in f.readlines()]
