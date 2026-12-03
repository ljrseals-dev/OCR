"""OCR engine adapters for the Document Intelligence Orchestrator."""

from .indra_engine import IndraEngine, PageResult, OcrLine, OcrBlock
from .chandra_engine import ChandraEngine, ChandraPageResult
from .native_pdf_engine import NativePdfEngine, NativePageResult

__all__ = [
    "IndraEngine",
    "PageResult",
    "OcrLine",
    "OcrBlock",
    "ChandraEngine",
    "ChandraPageResult",
    "NativePdfEngine",
    "NativePageResult",
]
