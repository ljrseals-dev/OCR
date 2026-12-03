"""Grayscale-preserving page cleanup for historical material.

Design rules
------------
* Never binarize by default: faint pencil / faded ink sits close to the paper
  tone and thresholding erases it.  ``binarize_for_printed`` is a separate,
  explicit step meant only for pages the classifier calls clean print.
* Every geometric change is recorded in a ``Transform`` so recognized boxes can
  be mapped back to the ORIGINAL scan (provenance must live in original
  coordinates).
* Despeckle only touches pixels inside tiny connected components, so broken
  faint strokes are left alone.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Optional

import cv2
import numpy as np


@dataclass
class Transform:
    """Forward map original -> cleaned image, as a 2x3 affine matrix."""
    matrix: list[list[float]] = field(default_factory=lambda: [[1, 0, 0], [0, 1, 0]])
    rotation_deg: float = 0.0
    crop_xywh: Optional[tuple[int, int, int, int]] = None
    skew_confident: bool = True
    notes: list[str] = field(default_factory=list)

    def to_original(self, x: float, y: float) -> tuple[float, float]:
        m = np.array(self.matrix, dtype=np.float64)
        inv = cv2.invertAffineTransform(m)
        ox, oy = inv @ np.array([x, y, 1.0])
        return float(ox), float(oy)

    def to_dict(self) -> dict:
        return asdict(self)


def to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def _ink_mask(gray: np.ndarray) -> np.ndarray:
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return ink


def estimate_skew(gray: np.ndarray, max_angle: float = 6.0) -> tuple[float, bool]:
    """Return (correction_angle_deg, confident).

    Projection-profile search: the rotation that makes text rows sharpest
    (highest row-sum variance) is the deskew angle.  Returns confident=False
    (and 0.0) when the profile is flat, e.g. sparse or non-text pages.
    """
    h, w = gray.shape
    scale = 900.0 / w if w > 900 else 1.0
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale != 1.0 else gray
    ink = _ink_mask(small)
    if ink.mean() / 255.0 < 0.002:
        return 0.0, False
    sh, sw = ink.shape
    center = (sw / 2.0, sh / 2.0)

    def score(angle: float) -> float:
        m = cv2.getRotationMatrix2D(center, angle, 1.0)
        r = cv2.warpAffine(ink, m, (sw, sh), flags=cv2.INTER_NEAREST)
        prof = r.sum(axis=1).astype(np.float64) / 255.0
        return float(np.sum(np.diff(prof) ** 2))

    coarse = np.arange(-max_angle, max_angle + 0.01, 0.5)
    scores = np.array([score(a) for a in coarse])
    best = coarse[int(scores.argmax())]
    fine = np.arange(best - 0.5, best + 0.51, 0.1)
    fscores = np.array([score(a) for a in fine])
    angle = float(fine[int(fscores.argmax())])
    # Confidence: best must clearly beat the typical (median) angle.
    confident = bool(fscores.max() > 1.15 * np.median(scores))
    if not confident:
        return 0.0, False
    return angle, True


def despeckle(gray: np.ndarray, max_area: int = 4) -> np.ndarray:
    """Replace isolated specks (<= max_area px) with local background."""
    ink = _ink_mask(gray)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    small_ids = np.where(stats[1:, cv2.CC_STAT_AREA] <= max_area)[0] + 1
    if small_ids.size == 0:
        return gray
    speck = np.isin(labels, small_ids)
    speck = cv2.dilate(speck.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    k = max(15, (min(gray.shape) // 40) | 1)
    bg = cv2.medianBlur(gray, k)
    out = gray.copy()
    out[speck] = bg[speck]
    return out


def content_bbox(gray: np.ndarray, margin_frac: float = 0.03) -> Optional[tuple[int, int, int, int]]:
    """Conservative content box (x, y, w, h) or None if cropping is not worthwhile."""
    h, w = gray.shape
    k = max(31, (min(h, w) // 8) | 1)
    bg = cv2.medianBlur(cv2.resize(gray, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA), (k // 4) | 1)
    bg = cv2.resize(bg, (w, h), interpolation=cv2.INTER_LINEAR)
    diff = cv2.absdiff(gray, bg).astype(np.float32)
    mad = float(np.median(np.abs(diff - np.median(diff)))) + 1e-6
    thr = max(10.0, 6.0 * mad)
    mask = diff > thr
    cols = np.where(mask.sum(axis=0) >= 2)[0]
    rows = np.where(mask.sum(axis=1) >= 2)[0]
    if cols.size == 0 or rows.size == 0:
        return None
    x0, x1 = int(np.percentile(cols, 0.5)), int(np.percentile(cols, 99.5))
    y0, y1 = int(np.percentile(rows, 0.5)), int(np.percentile(rows, 99.5))
    mx, my = int(w * margin_frac), int(h * margin_frac)
    x0, y0 = max(0, x0 - mx), max(0, y0 - my)
    x1, y1 = min(w, x1 + mx), min(h, y1 + my)
    if (x1 - x0) * (y1 - y0) > 0.95 * w * h:
        return None
    return x0, y0, x1 - x0, y1 - y0


def clean_page(
    img: np.ndarray,
    deskew: bool = True,
    despeckle_specks: bool = True,
    crop: bool = False,
) -> tuple[np.ndarray, Transform]:
    """Grayscale-preserving cleanup.  Returns (gray image, Transform)."""
    gray = to_gray(img)
    t = Transform()
    h, w = gray.shape
    m = np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float64)

    if despeckle_specks:
        gray = despeckle(gray)

    if deskew:
        angle, confident = estimate_skew(gray)
        t.skew_confident = confident
        if not confident:
            t.notes.append("skew_uncertain: profile flat, page left unrotated")
        elif abs(angle) >= 0.1:
            rm = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
            fill = int(np.median(np.concatenate([gray[0], gray[-1], gray[:, 0], gray[:, -1]])))
            gray = cv2.warpAffine(gray, rm, (w, h), flags=cv2.INTER_CUBIC,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=fill)
            t.rotation_deg = angle
            m = rm.astype(np.float64)

    if crop:
        box = content_bbox(gray)
        if box is not None:
            x, y, bw, bh = box
            gray = gray[y:y + bh, x:x + bw]
            t.crop_xywh = box
            m = m.copy()
            m[0, 2] -= x
            m[1, 2] -= y
        else:
            t.notes.append("crop_skipped: content spans nearly whole page")

    t.matrix = m.tolist()
    return gray, t


def binarize_for_printed(gray: np.ndarray, window: int = 31, k: float = 0.2) -> np.ndarray:
    """Sauvola local threshold.  Call ONLY for pages classified as clean print.

    Faint pencil, faded ink and mixed hands should keep the grayscale image.
    """
    g = gray.astype(np.float32)
    w = window | 1
    mean = cv2.boxFilter(g, -1, (w, w), borderType=cv2.BORDER_REFLECT)
    sq = cv2.boxFilter(g * g, -1, (w, w), borderType=cv2.BORDER_REFLECT)
    std = np.sqrt(np.maximum(sq - mean * mean, 0))
    thresh = mean * (1.0 + k * (std / 128.0 - 1.0))
    return np.where(g > thresh, 255, 0).astype(np.uint8)
