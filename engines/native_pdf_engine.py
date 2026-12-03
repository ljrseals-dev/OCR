"""Digital-native PDF text-layer reader with integrity checks."""
import fitz  # PyMuPDF
from dataclasses import dataclass


@dataclass
class NativePageResult:
    page_number: int
    text: str
    has_text_layer: bool
    script_consistency: float
    engine: str = "native_pdf"


class NativePdfEngine:
    def convert(self, path: str) -> list[NativePageResult]:
        doc = fitz.open(path)
        pages: list[NativePageResult] = []
        for i, page in enumerate(doc):
            text = page.get_text("text")
            pages.append(
                NativePageResult(
                    page_number=i + 1,
                    text=text,
                    has_text_layer=len(text.strip()) > 10,
                    script_consistency=_script_consistency(text),
                )
            )
        return pages


def _script_consistency(text: str) -> float:
    """Rough proportion of characters belonging to the dominant Unicode block."""
    if not text.strip():
        return 0.0
    # Simplified: ratio of alphanumeric + whitespace to total
    import unicodedata
    categories = [unicodedata.category(ch) for ch in text if not ch.isspace()]
    if not categories:
        return 0.0
    good = sum(1 for c in categories if c.startswith("L") or c.startswith("N"))
    return good / len(categories)
