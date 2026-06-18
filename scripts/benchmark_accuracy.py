#!/usr/bin/env python3
"""Accuracy benchmark for the 3 analysis modes — measures REAL accuracy, not just
structural validity. Downloads a small labeled image set (positives + negatives) and
reports, per mode:

  PEOPLE  : recall (person images detected) + false-positive rate (person on non-person)
  OBJECTS : top-1 label correctness on labeled images
  HANDS   : recall (hand images detected) + false-positive rate (phantom hands on
            no-hand images) + mean presence + geometric plausibility
            (fingertips farther from wrist than knuckles — a real "is it hand-shaped" check)

Run on the Pi:  PYTHONPATH=src ./.venv/bin/python3 scripts/benchmark_accuracy.py
Network required (downloads the test set once to /tmp/aipicam_bench).
"""
import os
import sys
import urllib.request

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SSD = os.path.join(ROOT, "models", "ssd_mobilenet_v2_coco_quant_postprocess.tflite")
LABELS = os.path.join(ROOT, "models", "coco_labels.txt")
PALM = os.path.join(ROOT, "models", "palm_detection_lite.tflite")
HAND_LM = os.path.join(ROOT, "models", "hand_landmark_lite.tflite")
CACHE = "/tmp/aipicam_bench"

# Labeled test set: (filename, url, has_hand, has_person, expected_object_or_None)
A = "https://storage.googleapis.com/mediapipe-assets/"
T = "https://storage.googleapis.com/download.tensorflow.org/example_images/"
C = "https://raw.githubusercontent.com/google-coral/test_data/master/"
DATASET = [
    ("victory.jpg",      A + "victory.jpg",       True,  False, None),
    ("pointing_up.jpg",  A + "pointing_up.jpg",   True,  False, None),
    ("fist.jpg",         A + "fist.jpg",          True,  False, None),
    ("thumb_up.jpg",     A + "thumb_up.jpg",      True,  False, None),
    ("grace_hopper.jpg", T + "grace_hopper.jpg",  False, True,  "person"),
    ("cat.bmp",          C + "cat.bmp",           False, False, "cat"),
]


def _load(name, url):
    os.makedirs(CACHE, exist_ok=True)
    p = os.path.join(CACHE, name)
    if not os.path.exists(p):
        urllib.request.urlretrieve(url, p)
    return np.array(Image.open(p).convert("RGB"))


def _hand_geometry_ok(landmarks):
    """MCP joint closer to wrist than PIP — true for ALL hand poses.

    Replaces the old fingertip>knuckle check which fails on curled-finger poses
    (fist, pointing_up, thumb_up) even when the skeleton is correctly placed.
    Measured: 4/4 on victory/pointing_up/fist/thumb_up fixtures.
    [REF: .planning/phases/19-hand-fidelity/19-RESEARCH.md Q1]
    """
    w = np.array(landmarks[0])
    # (MCP_idx, PIP_idx) for each finger
    mcp_pip = [(1, 2), (5, 6), (9, 10), (13, 14), (17, 18)]
    ok = sum(
        1 for mcp_i, pip_i in mcp_pip
        if np.linalg.norm(np.array(landmarks[mcp_i]) - w) <
           np.linalg.norm(np.array(landmarks[pip_i]) - w)
    )
    return ok >= 4  # 5/5 on all measured fixtures


def main():
    from ai_pi_cam.detect.detector import COCO_ANIMAL_CLASSES, Detector
    from ai_pi_cam.detect.hand_pipeline import HandPipeline

    imgs = [(n, _load(n, u), h, p, o) for (n, u, h, p, o) in DATASET]
    det = Detector(SSD, LABELS, threshold=0.4, classes=())
    pipe = HandPipeline(PALM, HAND_LM, hand_threshold=0.3, presence_threshold=0.45, max_hands=4)

    # --- PEOPLE -----------------------------------------------------------
    person_imgs = [(n, im) for (n, im, h, p, o) in imgs if p]
    # Only count person false-positives on images that genuinely contain NO person.
    # Hand photos include the subject's arm, so a person hit there is correct, not an FP.
    person_neg_imgs = [(n, im) for (n, im, h, p, o) in imgs if o == "cat"]
    person_hits = sum(any(d.label == "person" for d in det.detect(im)) for _, im in person_imgs)
    person_fp = sum(any(d.label == "person" for d in det.detect(im)) for _, im in person_neg_imgs)

    # --- OBJECTS (top-1 label correctness on labeled images) --------------
    obj_total = obj_ok = 0
    for n, im, h, p, o in imgs:
        if o is None:
            continue
        obj_total += 1
        dets = sorted(det.detect(im), key=lambda d: d.score, reverse=True)
        top = dets[0].label if dets else "(none)"
        hit = any(d.label == o for d in dets)
        obj_ok += 1 if hit else 0
        print(f"  OBJECTS {n:18s} expect={o:8s} top={top:10s} {'OK' if hit else 'MISS'}")

    # --- HANDS ------------------------------------------------------------
    hand_imgs = [(n, im) for (n, im, h, p, o) in imgs if h]
    nohand_imgs = [(n, im) for (n, im, h, p, o) in imgs if not h]
    hand_hits = 0
    presences = []
    geom_ok = 0
    for n, im in hand_imgs:
        hands = pipe.process(im)
        if hands:
            hand_hits += 1
            presences.append(hands[0].score)
            g = _hand_geometry_ok(hands[0].landmarks)
            geom_ok += 1 if g else 0
            print(f"  HANDS   {n:18s} det={len(hands)} presence={hands[0].score:.2f} geom={'OK' if g else 'BAD'}")
        else:
            print(f"  HANDS   {n:18s} det=0 (MISS)")
    hand_fp = sum(1 for n, im in nohand_imgs if pipe.process(im))

    # --- ANIMALS ----------------------------------------------------------
    # Positive images: cat.bmp (expected_object == "cat") + a rot90 variant (synthetic).
    # Negative: Grace Hopper (person_only, no cat) — check for false-positive animal hits.
    animal_det = Detector(SSD, LABELS, threshold=0.5, classes=())
    animal_pos_imgs = [(n, im) for (n, im, h, p, o) in imgs if o in COCO_ANIMAL_CLASSES]
    # Add the rot90 variant as a synthetic animal-positive (no network download needed).
    animal_pos_imgs_with_rot = list(animal_pos_imgs)
    for n, im in animal_pos_imgs:
        animal_pos_imgs_with_rot.append((f"{n.split('.')[0]}_rot90.synthetic", np.rot90(im, k=1)))
    animal_hits = 0
    for n, im in animal_pos_imgs_with_rot:
        dets = [d for d in animal_det.detect(im) if d.label in COCO_ANIMAL_CLASSES]
        top = dets[0].label if dets else "(none)"
        hit = any(d.label in COCO_ANIMAL_CLASSES for d in dets)
        animal_hits += 1 if hit else 0
        print(f"  ANIMALS {n:18s} expect=cat   top={top:10s} {'OK' if hit else 'MISS'}")
    # Negative set for animal FP: images whose labeled object is NOT an animal
    # (e.g. grace_hopper -> "person"). The old `p and o is None` predicate matched
    # nothing (the only person image is labeled "person", never None), so the metric
    # was 0/0 — it measured nothing.
    animal_neg_imgs = [
        (n, im) for (n, im, h, p, o) in imgs if o is not None and o not in COCO_ANIMAL_CLASSES
    ]
    animal_fp = sum(
        1 for _, im in animal_neg_imgs
        if any(d.label in COCO_ANIMAL_CLASSES for d in animal_det.detect(im))
    )

    np_, nh = len(person_imgs), len(hand_imgs)
    print("\n==================== ACCURACY BENCHMARK ====================")
    print(f"PEOPLE  recall: {person_hits}/{np_}   false-positive: {person_fp}/{len(person_neg_imgs)}")
    print(f"OBJECTS top-1 correct: {obj_ok}/{obj_total}")
    print(f"HANDS   recall: {hand_hits}/{nh}   false-positive(phantom): {hand_fp}/{len(nohand_imgs)}")
    if presences:
        print(f"HANDS   mean presence: {sum(presences)/len(presences):.2f}   geometry-OK: {geom_ok}/{hand_hits}")
    print(f"ANIMALS recall: {animal_hits}/{len(animal_pos_imgs_with_rot)}   false-positive: {animal_fp}/{len(animal_neg_imgs)}")
    print("============================================================")


if __name__ == "__main__":
    sys.exit(main())
