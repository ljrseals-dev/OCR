# Document Intelligence Orchestrator

A production-oriented Python OCR pipeline that treats every page as a structured object with text, layout, reading order, tables, formulas, handwriting, and provenance. It never hides uncertainty.

**Core design principles**

- **Route, don't assume** — Indra OCR (CPU-first) is the default; Chandra is escalated for complex tables, forms, handwriting, and math.
- **Native PDF awareness** — Prefer the embedded text layer when it passes integrity checks; OCR only missing or image-only regions.
- **Quality gates are non-negotiable** — Confidence, coverage, reading-order, table structure, handwriting, and math gates run before any output is released.
- **Provenance everywhere** — Every span carries a page, bounding box, confidence, and engine decision.
- **Fearless research flags** — Low-confidence handwriting, ambiguous math, hallucination risk, and script uncertainty are explicitly reported rather than smoothed over.

## Feature contract

| Layer | What is recovered |
|-------|-------------------|
| Character & text | Printed (Latin, Cyrillic, Greek, CJK, Arabic, Persian, Urdu, Hebrew, Indic, Thai, Khmer + historical variants), handwriting (cursive, faint pencil), scene text, rotated/perspective text |
| Layout & reading order | Bounding boxes for every line and block; labels (heading, paragraph, list, table, caption, footnote, header/footer, form, figure, formula, stamp, page-number); globally consistent reading order |
| Tables | Rows, columns, headers, merged cells, cell-level text → structured HTML + machine-readable grids |
| Math | Inline and display formulas → LaTeX when confidence is high; otherwise flagged |
| Forms | Fields, checkboxes, stamps, signature regions with spatial label–value relationships |
| Digital PDF | Prefer native text layer; OCR only gaps |
| Provenance | Page + box + confidence + alternatives; Markdown + structured JSON + plain text |

## Project layout

```text
doc_ocr/
├── requirements.txt
├── master_prompt.txt          # Full system-level instruction (Document Intelligence Orchestrator)
├── ocr_pipeline.py            # Main orchestrator + CLI
├── engines/
│   ├── __init__.py
│   ├── indra_engine.py        # CPU-first layout-aware primary engine
│   ├── chandra_engine.py      # Fallback for complex tables / handwriting / math
│   └── native_pdf_engine.py   # PyMuPDF text-layer reader + integrity checks
├── quality/
│   ├── __init__.py
│   ├── gates.py               # Non-negotiable quality gates
│   └── report.py              # quality_report.json builder
└── postprocess/
    ├── __init__.py
    ├── tables.py              # Table → HTML / Markdown helpers
    └── reading_order.py       # Adjacent-block merge (placeholder for learned ordering)
```

## Installation

```bash
pip install -r requirements.txt
```

- `indra-ocr` — lightweight ONNX / CPU primary engine
- `chandra-ocr` — optional GPU/CPU fallback (disable with `--no-chandra` if unavailable)
- `pymupdf` — native PDF text layer
- `pydantic`, `numpy`

## Usage

```bash
python ocr_pipeline.py path/to/document.pdf --out ocr_output
```

Options:

| Flag | Meaning |
|------|---------|
| `--out DIR` | Output directory (default: `ocr_output`) |
| `--no-chandra` | Disable Chandra fallback (CPU-only / constrained environments) |
| `--requirements handwriting math tables` | Feature requirements that trigger extra gates |

Outputs written to the chosen directory:

- `document.md` — human-readable Markdown (headings, lists, tables as HTML, math as LaTeX)
- `document.json` — page-level structured output with lines, blocks, confidences, provenance
- `quality_report.json` — per-feature scores, gate results, engine routing decisions, uncertainty flags

## Routing policy

| Page profile | Primary | Fallback / verifier |
|--------------|---------|---------------------|
| Clean printed text, high volume, CPU-only | Indra OCR (ONNX) | Native text layer if available |
| Complex tables, forms, handwriting, math | Chandra OCR | Indra layout + text cross-check |
| Legacy archive / historical script / degraded | Chandra or specialized HTR | TrOCR / Kraken for handwriting regions |
| Digital PDF with reliable text layer | PDF text layer (PyMuPDF) | Indra for image-only regions |
| Multilingual / low-resource script | Engine with language pack | Manual / lingual review flag |

When primary confidence falls below a configurable threshold, the region is escalated rather than accepting fluent but uncertain text.

## Quality gates

1. **Text-layer integrity** — script consistency, character coverage, geometry
2. **Reading-order sanity** — cycles, orphaned blocks, multi-header cell assignment
3. **Table structural** — row/column consistency, header–cell binding
4. **Confidence calibration** — span-level uncertainty; hallucination-prone regions flagged
5. **Feature-completeness** — separate scores for text, layout, tables, math, handwriting, multilingual, provenance (no single scalar)

## Production notes

1. Indra is CPU-first and lightweight (≈18–76 MB models, ONNX Runtime). Suitable as the always-on default.
2. Chandra is heavier; keep `use_chandra_fallback=False` in memory- or latency-constrained environments.
3. The native PDF gate is conservative (requires text layer **and** script-consistency ≥ 0.7). Garbage text layers from prior OCR are rejected automatically.
4. `merge_adjacent_blocks` is a simple placeholder. Replace with a learned ordering model or constraint solver in production.
5. Hallucination risk is only partially addressed by the confidence gate. A production system should add cross-engine agreement checks (Indra vs Chandra on the same region) and surface disagreements.

## License

This repository packages the Document Intelligence Orchestrator design and reference implementation. Engine packages (`indra-ocr`, `chandra-ocr`, PyMuPDF) carry their own licenses.

## Archive modules (historical societies, Periscope-style collections)

Collection-agnostic stages that sit around the recognition core. They read and
write the same `document.json` contract; `ocr_pipeline.py` is untouched.

| Module | Purpose |
|---|---|
| `preprocess/cleanup.py` | Deskew + conservative despeckle, **no binarization by default**; optional content crop; `Transform` maps boxes back to original scan coordinates; `binarize_for_printed` (Sauvola) is opt-in |
| `preprocess/page_classifier.py` | Heuristic `printed / handwritten / mixed / form / table / blank` + per-band handwriting regions + `route_page` (errs toward HTR escalation). Supplies the per-line handwriting signal Indra does not expose |
| `export/alto.py`, `export/hocr.py` | ALTO 4.2 and hOCR from `PageResult` or `document.json` pages; orphan lines kept in an `unassigned` block; structural validator (`validate_alto_xsd` for full XSD with a schema file you download) |
| `search/index.py` | SQLite FTS5 line-level index: exact, historical-variant (`search/data/variants_en_seed.tsv`, extend it), OCR-tolerant fuzzy (trigram + confusable-weighted edit distance), opt-in Soundex, entity filter. Hits carry doc/page/box/confidence/match type |
| `archive_cli.py` | `prep`, `export`, `index`, `search` subcommands |

Run tests: `python -m unittest tests.test_all`

### Known limits
- Page classifier thresholds are **uncalibrated**; validated only on synthetic pages. Fit them on labelled pages from your collection (corrected review-queue pages are ideal).
- ALTO word boxes are interpolated from line boxes; word confidence = line confidence.
- ALTO was checked structurally, not against the official XSD (not available offline here).
- Not built: PDF text-layer embedding, audio/film indexing, FromThePage bridge, entity extraction.
