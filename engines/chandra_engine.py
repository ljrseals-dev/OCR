"""Chandra OCR adapter: fallback for complex tables, forms, handwriting, math."""
from dataclasses import dataclass
from typing import Any


@dataclass
class ChandraPageResult:
    page_number: int
    markdown: str
    html: str
    layout_chunks: list[dict[str, Any]]
    images: list[Any]
    engine: str = "chandra"


class ChandraEngine:
    def __init__(self, method: str = "vllm"):
        from chandra.model import InferenceManager
        from chandra.model.schema import BatchInputItem
        from chandra.input import load_file

        self.manager = InferenceManager(method=method)
        self.BatchInputItem = BatchInputItem
        self.load_file = load_file

    def convert(self, path: str, page_range: str = "1-1000") -> list[ChandraPageResult]:
        images = self.load_file(path, {"page_range": page_range})
        batch = [
            self.BatchInputItem(image=img, prompt_type="ocr_layout")
            for img in images
        ]
        results = self.manager.generate(batch)
        pages: list[ChandraPageResult] = []
        for i, r in enumerate(results):
            pages.append(
                ChandraPageResult(
                    page_number=i + 1,
                    markdown=getattr(r, "markdown", ""),
                    html=getattr(r, "html", ""),
                    layout_chunks=getattr(r, "layout_chunks", []),
                    images=getattr(r, "images", []),
                )
            )
        return pages
