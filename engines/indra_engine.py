"""Indra OCR adapter: CPU-first, layout-aware, box-level provenance."""
from dataclasses import dataclass, field
from typing import Any
import indra_ocr


@dataclass
class OcrLine:
    text: str
    box: tuple[float, float, float, float]  # normalized 0-1
    confidence: float
    alternatives: list[str] = field(default_factory=list)


@dataclass
class OcrBlock:
    label: str
    bbox: tuple[float, float, float, float]
    text: str
    lines: list[OcrLine] = field(default_factory=list)


@dataclass
class PageResult:
    page_number: int
    markdown: str
    text: str
    blocks: list[OcrBlock]
    lines: list[OcrLine]
    source: str  # "native_text" | "ocr" | "hybrid"
    engine: str
    timings_ms: float = 0.0


class IndraEngine:
    def __init__(self, threads: int | None = None, math: bool = True):
        self.conv = indra_ocr.load(threads=threads)
        self.math = math

    def convert(self, path: str) -> list[PageResult]:
        results: list[PageResult] = []
        for i, page in self.conv.convert(path) if hasattr(self.conv, "convert") else self.conv.convert_many([path]):
            lines = [
                OcrLine(
                    text=line.text,
                    box=line.box,
                    confidence=getattr(line, "conf", 0.0),
                    alternatives=getattr(line, "alternatives", []),
                )
                for line in getattr(page, "lines", [])
            ]
            blocks = [
                OcrBlock(
                    label=b.get("label", "text"),
                    bbox=b.get("bbox", (0, 0, 0, 0)),
                    text=b.get("text", ""),
                    lines=[l for l in lines if _line_in_block(l, b)],
                )
                for b in getattr(page, "blocks", [])
            ]
            results.append(
                PageResult(
                    page_number=i + 1,
                    markdown=getattr(page, "markdown", ""),
                    text=getattr(page, "text", ""),
                    blocks=blocks,
                    lines=lines,
                    source=getattr(page, "source", "ocr"),
                    engine="indra",
                    timings_ms=page.timings.get("total_ms", 0.0) if hasattr(page, "timings") else 0.0,
                )
            )
        return results


def _line_in_block(line: OcrLine, block: dict[str, Any]) -> bool:
    """Return True if line's box is contained in the block's bbox."""
    lx1, ly1, lx2, ly2 = line.box
    bx1, by1, bx2, by2 = block.get("bbox", (0, 0, 0, 0))
    cx = (lx1 + lx2) / 2
    cy = (ly1 + ly2) / 2
    return bx1 <= cx <= bx2 and by1 <= cy <= by2
