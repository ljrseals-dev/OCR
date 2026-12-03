"""Shared helpers: accept PageResult objects OR document.json page dicts."""
from __future__ import annotations
from typing import Any, Iterable

Box = tuple[float, float, float, float]


def get(o: Any, key: str, default=None):
    if isinstance(o, dict):
        return o.get(key, default)
    return getattr(o, key, default)


def norm_box(b) -> Box:
    x0, y0, x1, y1 = (float(v) for v in b)
    return min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)


def px_box(b, width: int, height: int) -> tuple[int, int, int, int]:
    """Normalized (x0,y0,x1,y1) -> pixel (hpos, vpos, w, h), clamped to page."""
    x0, y0, x1, y1 = norm_box(b)
    hp = max(0, min(width, round(x0 * width)))
    vp = max(0, min(height, round(y0 * height)))
    w = max(1, min(width - hp, round((x1 - x0) * width)))
    h = max(1, min(height - vp, round((y1 - y0) * height)))
    return hp, vp, w, h


def assign_lines(blocks: list, lines: list) -> tuple[list[list], list]:
    """Assign each line to the block containing its centre.

    Returns (lines_per_block, orphan_lines).  Orphans are KEPT by exporters
    (never silently dropped).  Line order within a block is input order, which
    is the engine's reading order.
    """
    per_block: list[list] = [[] for _ in blocks]
    orphans: list = []
    for ln in lines:
        x0, y0, x1, y1 = norm_box(get(ln, "box"))
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        placed = False
        for i, b in enumerate(blocks):
            bx0, by0, bx1, by1 = norm_box(get(b, "bbox"))
            if bx0 <= cx <= bx1 and by0 <= cy <= by1:
                per_block[i].append(ln)
                placed = True
                break
        if not placed:
            orphans.append(ln)
    return per_block, orphans


def words_with_boxes(text: str, hpos: int, vpos: int, w: int, h: int):
    """Split a line into words with boxes interpolated by character count.

    Engines here give line-level boxes only, so word geometry is ESTIMATED.
    Exporters state this in their processing metadata.
    """
    words = text.split()
    if not words:
        return []
    total = sum(len(x) for x in words) + (len(words) - 1)  # count spaces as 1
    out, cursor = [], 0
    for i, wd in enumerate(words):
        x_start = hpos + round(w * cursor / total)
        x_end = hpos + round(w * (cursor + len(wd)) / total)
        out.append((wd, x_start, vpos, max(1, x_end - x_start), h))
        cursor += len(wd) + 1
    return out


def conf_pct(c) -> int:
    try:
        c = float(c)
    except (TypeError, ValueError):
        return 0
    return int(round(max(0.0, min(1.0, c)) * 100))
