"""Heuristic page-profile classifier: printed | handwritten | mixed | form | table | blank.

IMPORTANT: this is an uncalibrated, dependency-free heuristic, not a trained
model.  Indra does not expose a per-line handwriting flag, so something has to
supply that signal; this module does it from image statistics and exposes every
feature so thresholds can be fitted on a labelled sample of YOUR collection.
Replace ``band_score`` with a learned classifier once you have labels
(corrected pages from the review queue are the natural source).

Bias: when unsure it errs toward escalation (handwriting/HTR), never toward
silently treating a hand as print.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Optional

import cv2
import numpy as np

from .cleanup import to_gray


@dataclass
class Band:
    bbox: tuple[float, float, float, float]   # normalized x0,y0,x1,y1
    hw_score: float
    verdict: str                               # print | hand | uncertain
    features: dict = field(default_factory=dict)


@dataclass
class PageProfile:
    kind: str
    handwriting_fraction: float
    uncertain_fraction: float
    ink_fraction: float
    n_hlines: int = 0
    n_vlines: int = 0
    ruled: bool = False
    contrast: float = 0.0
    binarize_ok: bool = False
    bands: list[Band] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    def line_is_handwritten(self, box: tuple[float, float, float, float], min_overlap: float = 0.5) -> Optional[bool]:
        """Per-line handwriting flag for an OCR line box (normalized coords).

        Returns True/False when a band overlaps the line, None when no band
        covers it (unknown -- treat as uncertain, not as print).
        """
        x0, y0, x1, y1 = box
        area = max((x1 - x0) * (y1 - y0), 1e-9)
        best = None
        for b in self.bands:
            bx0, by0, bx1, by1 = b.bbox
            iw = min(x1, bx1) - max(x0, bx0)
            ih = min(y1, by1) - max(y0, by0)
            if iw > 0 and ih > 0 and (iw * ih) / area >= min_overlap:
                if b.verdict == "hand":
                    return True
                best = False if b.verdict == "print" else None
        return best


@dataclass
class RoutingHint:
    use_htr: bool
    binarize: bool
    escalate_layout_engine: bool
    reason: str


def route_page(p: PageProfile, htr_threshold: float = 0.3) -> RoutingHint:
    """Sibling of ``_needs_chandra``: errs toward escalation."""
    eff = p.handwriting_fraction + 0.5 * p.uncertain_fraction
    use_htr = eff >= htr_threshold
    return RoutingHint(
        use_htr=use_htr,
        binarize=p.binarize_ok and not use_htr,
        escalate_layout_engine=p.kind in {"table", "form", "mixed"} or use_htr,
        reason=f"kind={p.kind} hw={p.handwriting_fraction:.2f} unc={p.uncertain_fraction:.2f}",
    )


def _lines(ink: np.ndarray):
    h, w = ink.shape
    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (max(40, w // 12), 1))
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(40, h // 12)))
    hl = cv2.morphologyEx(ink, cv2.MORPH_OPEN, hk)
    vl = cv2.morphologyEx(ink, cv2.MORPH_OPEN, vk)
    return hl, vl


def _count_components(mask: np.ndarray, min_len: int, axis: int) -> int:
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    idx = cv2.CC_STAT_WIDTH if axis == 0 else cv2.CC_STAT_HEIGHT
    return int(sum(1 for i in range(1, n) if stats[i, idx] >= min_len))


def band_features(comp_masks: list[np.ndarray], comp_stats: np.ndarray, line_h: float) -> dict:
    """Features for one text band from its connected components."""
    heights = comp_stats[:, cv2.CC_STAT_HEIGHT].astype(float)
    widths = comp_stats[:, cv2.CC_STAT_WIDTH].astype(float)
    bottoms = (comp_stats[:, cv2.CC_STAT_TOP] + comp_stats[:, cv2.CC_STAT_HEIGHT]).astype(float)
    keep = heights >= 0.4 * np.median(heights)
    strokes = []
    for m, k in zip(comp_masks, keep):
        if not k:
            continue
        dt = cv2.distanceTransform(np.pad(m, 1), cv2.DIST_L2, 3)
        strokes.append(2.0 * float(dt.max()))
    strokes = np.array(strokes) if strokes else np.array([1.0])
    stroke_cv = float(strokes.std() / (strokes.mean() + 1e-6))
    b = bottoms[keep] if keep.any() else bottoms
    base_mad = float(np.median(np.abs(b - np.median(b))) / (np.median(heights) + 1e-6))
    w_over_h = float(np.median(widths[keep] / (heights[keep] + 1e-6))) if keep.any() else 0.0
    return {"stroke_cv": stroke_cv, "baseline_mad": base_mad, "w_over_h": w_over_h,
            "n_components": int(len(heights))}


def band_score(f: dict) -> float:
    """0 = machine-regular, 1 = hand-like.  UNCALIBRATED weights."""
    s_stroke = np.clip((f["stroke_cv"] - 0.10) / 0.35, 0, 1)
    s_base = np.clip((f["baseline_mad"] - 0.05) / 0.25, 0, 1)
    s_wide = np.clip((f["w_over_h"] - 0.9) / 1.2, 0, 1)
    return float(0.4 * s_stroke + 0.4 * s_base + 0.2 * s_wide)


def classify_page(
    img: np.ndarray,
    hand_thr: float = 0.45,
    uncertain_margin: float = 0.12,
) -> PageProfile:
    gray = to_gray(img)
    h0, w0 = gray.shape
    scale = 1000.0 / w0 if w0 > 1000 else 1.0
    g = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale != 1.0 else gray
    h, w = g.shape
    _, ink = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ink_frac = float(ink.mean() / 255.0)
    notes: list[str] = []

    if ink_frac < 0.001:
        return PageProfile("blank", 0.0, 0.0, ink_frac, notes=["almost no ink"])

    # contrast between ink and paper (for the binarize decision)
    mu_ink = float(g[ink > 0].mean()) if (ink > 0).any() else 0.0
    mu_bg = float(g[ink == 0].mean()) if (ink == 0).any() else 255.0
    contrast = (mu_bg - mu_ink) / 255.0

    hl, vl = _lines(ink)
    n_h = _count_components(hl, max(40, w // 12), 0)
    n_v = _count_components(vl, max(40, h // 12), 1)
    inter = cv2.bitwise_and(cv2.dilate(hl, np.ones((5, 5), np.uint8)), cv2.dilate(vl, np.ones((5, 5), np.uint8)))
    n_inter = _count_components(inter, 1, 0)
    grid = n_h >= 3 and n_v >= 2 and n_inter >= 4
    ruled = n_h >= 6 and n_v == 0
    form_like = (not grid) and ((n_h >= 2 and n_v >= 1) or (n_h >= 2 and not ruled))

    line_mask = cv2.dilate(cv2.bitwise_or(hl, vl), np.ones((3, 3), np.uint8))
    text_ink = cv2.bitwise_and(ink, cv2.bitwise_not(line_mask))

    # text bands: close horizontally so words join into lines
    ck = cv2.getStructuringElement(cv2.MORPH_RECT, (max(25, w // 30), 3))
    closed = cv2.morphologyEx(text_ink, cv2.MORPH_CLOSE, ck)
    n, _, bstats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    cn, clabels, cstats, ccent = cv2.connectedComponentsWithStats(text_ink, connectivity=8)

    bands: list[Band] = []
    weights, hand_w, unc_w = 0.0, 0.0, 0.0
    for i in range(1, n):
        bx, by, bw, bh, _ = bstats[i]
        if bw < w * 0.06 or bh < 8 or bh > h * 0.2:
            continue
        ids = [j for j in range(1, cn)
               if bx <= ccent[j][0] <= bx + bw and by <= ccent[j][1] <= by + bh
               and cstats[j, cv2.CC_STAT_AREA] >= 6]
        if len(ids) < 8:
            continue
        masks = [(clabels[cstats[j, 1]:cstats[j, 1] + cstats[j, 3], cstats[j, 0]:cstats[j, 0] + cstats[j, 2]] == j).astype(np.uint8)
                 for j in ids]
        feats = band_features(masks, cstats[ids], float(bh))
        sc = band_score(feats)
        if sc >= hand_thr + uncertain_margin:
            verdict = "hand"
        elif sc <= hand_thr - uncertain_margin:
            verdict = "print"
        else:
            verdict = "uncertain"
        wgt = float(len(ids))
        weights += wgt
        if verdict == "hand":
            hand_w += wgt
        elif verdict == "uncertain":
            unc_w += wgt
        bands.append(Band((bx / w, by / h, (bx + bw) / w, (by + bh) / h), sc, verdict, feats))

    hw_frac = hand_w / weights if weights else 0.0
    unc_frac = unc_w / weights if weights else 0.0
    if not bands:
        notes.append("no text bands found; handwriting fraction unknown")

    if grid:
        kind = "table"
    elif form_like:
        kind = "form"
    elif not bands:
        kind = "mixed"   # unknown -> do not claim print
    elif hw_frac + 0.5 * unc_frac >= 0.6:
        kind = "handwritten"
    elif hw_frac + 0.5 * unc_frac >= 0.12:
        kind = "mixed"
    else:
        kind = "printed"

    binarize_ok = kind == "printed" and contrast >= 0.35 and unc_frac < 0.1
    return PageProfile(kind, round(hw_frac, 4), round(unc_frac, 4), round(ink_frac, 5),
                       n_h, n_v, ruled, round(contrast, 3), binarize_ok, bands, notes)
