"""Reading-order and block-merge utilities."""
from typing import Any


def merge_adjacent_blocks(blocks: list[Any], y_threshold: float = 0.02) -> list[Any]:
    """Merge blocks with identical labels and overlapping vertical ranges."""
    if not blocks:
        return []
    merged = [blocks[0]]
    for b in blocks[1:]:
        prev = merged[-1]
        if (
            getattr(b, "label", "") == getattr(prev, "label", "")
            and abs(b.bbox[1] - prev.bbox[3]) < y_threshold
        ):
            merged[-1] = _merge_blocks(prev, b)
        else:
            merged.append(b)
    return merged


def _merge_blocks(a: Any, b: Any) -> Any:
    a.text = (getattr(a, "text", "") + "\n" + getattr(b, "text", "")).strip()
    a.bbox = (
        min(a.bbox[0], b.bbox[0]),
        min(a.bbox[1], b.bbox[1]),
        max(a.bbox[2], b.bbox[2]),
        max(a.bbox[3], b.bbox[3]),
    )
    if hasattr(a, "lines") and hasattr(b, "lines"):
        a.lines = list(a.lines) + list(b.lines)
    return a
