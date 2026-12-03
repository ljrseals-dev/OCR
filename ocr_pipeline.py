"""
Document OCR orchestrator implementing the master prompt:
route by page profile, run quality gates, emit structured output.
"""
from __future__ import annotations
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from engines.indra_engine import IndraEngine, PageResult
from engines.chandra_engine import ChandraEngine
from engines.native_pdf_engine import NativePdfEngine
from quality.gates import QualityGates, GateResult
from postprocess.tables import blocks_to_table_html
from postprocess.reading_order import merge_adjacent_blocks


@dataclass
class DocumentOutput:
    document_id: str
    pages: list[PageResult] = field(default_factory=list)
    quality_report: dict[str, Any] = field(default_factory=dict)
    markdown: str = ""
    json_output: dict[str, Any] = field(default_factory=dict)
    feature_scores: dict[str, float] = field(default_factory=dict)


class DocumentOcrPipeline:
    def __init__(
        self,
        use_chandra_fallback: bool = True,
        use_native_pdf: bool = True,
        min_confidence: float = 0.5,
        quality_requirements: set[str] | None = None,
    ):
        self.indra = IndraEngine()
        self.chandra = ChandraEngine() if use_chandra_fallback else None
        self.native = NativePdfEngine() if use_native_pdf else None
        self.gates = QualityGates(min_confidence=min_confidence)
        self.requirements = quality_requirements or set()

    def process(self, path: str, document_id: str | None = None) -> DocumentOutput:
        doc_id = document_id or Path(path).stem
        out = DocumentOutput(document_id=doc_id)

        # 1. Native PDF text-layer check
        native_pages = {}
        if self.native and path.lower().endswith(".pdf"):
            for p in self.native.convert(path):
                if p.has_text_layer and p.script_consistency >= 0.7:
                    native_pages[p.page_number] = p

        # 2. Primary OCR (Indra)
        indra_pages = self.indra.convert(path)

        # 3. Fallback / escalation
        final_pages: list[PageResult] = []
        routing_log = []
        for ip in indra_pages:
            page_num = ip.page_number
            native = native_pages.get(page_num)
            if native and not any(
                getattr(l, "confidence", 1.0) < self.gates.min_confidence
                for l in ip.lines
            ):
                # Native text passes integrity and Indra confirms no low confidence
                ip.source = "native_text"
                final_pages.append(ip)
                routing_log.append({"page": page_num, "decision": "native_text"})
            elif (
                self.chandra
                and self._needs_chandra(ip)
            ):
                # Escalate to Chandra for feature gaps
                cp = self.chandra.convert(path, page_range=str(page_num))[0]
                ip.markdown = cp.markdown
                ip.engine = "chandra"
                ip.source = "ocr_fallback"
                final_pages.append(ip)
                routing_log.append({"page": page_num, "decision": "chandra_fallback"})
            else:
                final_pages.append(ip)
                routing_log.append({"page": page_num, "decision": "indra"})

        # 4. Post-process
        for p in final_pages:
            p.blocks = merge_adjacent_blocks(p.blocks)

        out.pages = final_pages

        # 5. Quality gates
        gate_results: list[GateResult] = self.gates.run(
            final_pages, feature_requirements=self.requirements
        )
        out.quality_report = {
            "document_id": doc_id,
            "routing": routing_log,
            "gates": [asdict(g) for g in gate_results],
            "passed": all(g.passed for g in gate_results if g.severity == "error"),
            "warnings": [g.name for g in gate_results if g.severity == "warning"],
        }

        # 6. Feature scores
        out.feature_scores = self._feature_scores(final_pages)

        # 7. Structured output
        out.markdown = self._to_markdown(final_pages)
        out.json_output = self._to_json(out)

        return out

    def _needs_chandra(self, page: PageResult) -> bool:
        """Heuristic: escalate when Indra's output has feature gaps."""
        low_conf = any(
            getattr(l, "confidence", 1.0) < self.gates.min_confidence
            for l in page.lines
        )
        has_complex = any(
            b.label in {"Table", "Form", "Formula"} and len(b.text) < 20
            for b in page.blocks
        )
        has_handwriting = any(
            getattr(l, "handwritten", False) for l in page.lines
        )
        return low_conf or has_complex or has_handwriting

    def _feature_scores(self, pages: list[PageResult]) -> dict[str, float]:
        total_lines = sum(len(p.lines) for p in pages) or 1
        total_blocks = sum(len(p.blocks) for p in pages) or 1
        confident = sum(
            sum(1 for l in p.lines if getattr(l, "confidence", 1.0) >= self.gates.min_confidence)
            for p in pages
        )
        tables = sum(1 for p in pages for b in p.blocks if b.label == "Table")
        math_blocks = sum(1 for p in pages for b in p.blocks if b.label == "Formula")
        handwritten = sum(
            1 for p in pages for l in p.lines if getattr(l, "handwritten", False)
        )
        return {
            "text_confidence": round(confident / total_lines, 4),
            "layout_coverage": round(
                sum(1 for p in pages for b in p.blocks if b.text.strip()) / total_blocks, 4
            ),
            "table_presence": round(tables / max(total_blocks, 1), 4),
            "math_presence": round(math_blocks / max(total_blocks, 1), 4),
            "handwriting_ratio": round(handwritten / max(total_lines, 1), 4),
        }

    def _to_markdown(self, pages: list[PageResult]) -> str:
        parts = []
        for p in pages:
            parts.append(f"<!-- page {p.page_number} | engine: {p.engine} | source: {p.source} -->")
            parts.append(p.markdown)
            table_html = blocks_to_table_html(p.blocks)
            if table_html:
                parts.append(table_html)
        return "\n\n".join(parts)

    def _to_json(self, out: DocumentOutput) -> dict[str, Any]:
        return {
            "document_id": out.document_id,
            "pages": [
                {
                    "page_number": p.page_number,
                    "engine": p.engine,
                    "source": p.source,
                    "markdown": p.markdown,
                    "lines": [
                        {
                            "text": l.text,
                            "box": list(l.box),
                            "confidence": l.confidence,
                            "alternatives": l.alternatives,
                        }
                        for l in p.lines
                    ],
                    "blocks": [
                        {
                            "label": b.label,
                            "bbox": list(b.bbox),
                            "text": b.text,
                        }
                        for b in p.blocks
                    ],
                }
                for p in out.pages
            ],
            "quality_report": out.quality_report,
            "feature_scores": out.feature_scores,
        }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Document OCR orchestrator")
    parser.add_argument("input", help="PDF or image path")
    parser.add_argument("--out", default="ocr_output", help="Output directory")
    parser.add_argument("--no-chandra", action="store_true", help="Disable Chandra fallback")
    parser.add_argument("--requirements", nargs="*", default=["handwriting", "math"],
                        help="Feature requirements: handwriting, math, tables")
    args = parser.parse_args()

    pipeline = DocumentOcrPipeline(
        use_chandra_fallback=not args.no_chandra,
        quality_requirements=set(args.requirements),
    )
    result = pipeline.process(args.input)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    (out_dir / "document.md").write_text(result.markdown, encoding="utf-8")
    (out_dir / "document.json").write_text(
        json.dumps(result.json_output, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "quality_report.json").write_text(
        json.dumps(result.quality_report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"Wrote {out_dir}/document.md, document.json, quality_report.json")
    print(f"Feature scores: {result.feature_scores}")
    if not result.quality_report["passed"]:
        print("⚠ Error-level gate failures. Review quality_report.json.")
