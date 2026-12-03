"""Non-negotiable quality gates for document OCR output."""
from dataclasses import dataclass, field


@dataclass
class GateResult:
    name: str
    passed: bool
    detail: str = ""
    severity: str = "error"  # error | warning | info


class QualityGates:
    def __init__(self, min_confidence: float = 0.5, min_coverage: float = 0.7):
        self.min_confidence = min_confidence
        self.min_coverage = min_coverage

    def run(self, pages, feature_requirements: set[str] | None = None) -> list[GateResult]:
        gates: list[GateResult] = []
        gates.extend(self._confidence_gate(pages))
        gates.extend(self._coverage_gate(pages))
        gates.extend(self._reading_order_gate(pages))
        gates.extend(self._table_gate(pages))
        if feature_requirements and "handwriting" in feature_requirements:
            gates.extend(self._handwriting_gate(pages))
        if feature_requirements and "math" in feature_requirements:
            gates.extend(self._math_gate(pages))
        return gates

    def _confidence_gate(self, pages):
        out = []
        for p in pages:
            low = [l for l in getattr(p, "lines", []) if getattr(l, "confidence", 1.0) < self.min_confidence]
            if low:
                out.append(GateResult(
                    name=f"confidence_p{getattr(p, 'page_number', '?')}",
                    passed=False,
                    detail=f"{len(low)} lines below {self.min_confidence}",
                    severity="warning",
                ))
        return out

    def _coverage_gate(self, pages):
        out = []
        for p in pages:
            blocks = getattr(p, "blocks", [])
            if not blocks:
                continue
            covered = sum(
                1 for b in blocks
                if getattr(b, "text", "").strip() and b.bbox != (0, 0, 0, 0)
            )
            ratio = covered / len(blocks)
            if ratio < self.min_coverage:
                out.append(GateResult(
                    name=f"coverage_p{getattr(p, 'page_number', '?')}",
                    passed=False,
                    detail=f"Block coverage {ratio:.2f} below {self.min_coverage}",
                    severity="error",
                ))
        return out

    def _reading_order_gate(self, pages):
        """Detect obvious reading-order cycles or orphaned blocks."""
        out = []
        for p in pages:
            blocks = getattr(p, "blocks", [])
            if len(blocks) < 2:
                continue
            # Simplified: check that block bboxes are vertically monotonic
            ys = [b.bbox[1] for b in blocks if b.bbox != (0, 0, 0, 0)]
            if len(ys) > 1 and any(ys[i] > ys[i + 1] for i in range(len(ys) - 1)):
                out.append(GateResult(
                    name=f"reading_order_p{getattr(p, 'page_number', '?')}",
                    passed=False,
                    detail="Non-monotonic vertical block order detected",
                    severity="warning",
                ))
        return out

    def _table_gate(self, pages):
        out = []
        for p in pages:
            tables = [b for b in getattr(p, "blocks", []) if getattr(b, "label", "") == "Table"]
            for t in tables:
                if not getattr(t, "text", "").strip():
                    out.append(GateResult(
                        name=f"table_empty_p{getattr(p, 'page_number', '?')}",
                        passed=False,
                        detail="Table block has no recoverable text",
                        severity="warning",
                    ))
        return out

    def _handwriting_gate(self, pages):
        out = []
        for p in pages:
            hw = [l for l in getattr(p, "lines", []) if getattr(l, "handwritten", False)]
            if hw:
                out.append(GateResult(
                    name=f"handwriting_p{getattr(p, 'page_number', '?')}",
                    passed=False,
                    detail=f"{len(hw)} handwritten lines detected; manual review advised",
                    severity="info",
                ))
        return out

    def _math_gate(self, pages):
        out = []
        for p in pages:
            for b in getattr(p, "blocks", []):
                if getattr(b, "label", "") == "Formula" and "$" not in getattr(b, "text", ""):
                    out.append(GateResult(
                        name=f"math_unformatted_p{getattr(p, 'page_number', '?')}",
                        passed=False,
                        detail="Formula block lacks LaTeX markup",
                        severity="info",
                    ))
        return out
