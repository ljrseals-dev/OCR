"""Synthetic page generators for tests (NOT a substitute for real scans)."""
import random
import cv2
import numpy as np

WORDS = "the society met on the fourth of march and resolved that the minutes be kept".split()


def printed(w=1000, h=1400, seed=0):
    random.seed(seed)
    img = np.full((h, w), 235, np.uint8)
    for r in range(18):
        txt = " ".join(random.choice(WORDS) for _ in range(9))
        cv2.putText(img, txt, (80, 120 + r * 60), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 30, 2, cv2.LINE_AA)
    return img


def table(w=1000, h=1400):
    img = printed(w, h)
    for y in range(150, 1250, 100):
        cv2.line(img, (60, y), (940, y), 20, 2)
    for x in (60, 300, 560, 760, 940):
        cv2.line(img, (x, 150), (x, 1250), 20, 2)
    return img


def rotate(img, deg):
    h, w = img.shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1.0)
    return cv2.warpAffine(img, m, (w, h), borderValue=235)
