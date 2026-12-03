"""ALTO XML (v4.2) serializer for PageResult objects or document.json pages.

Honest limitations (also written into the file's OCRProcessing step):
* Boxes are line-level in the engines; word (String) boxes are interpolated.
* Confidence (WC) is the line confidence copied to each word.
* Table blocks are emitted as TextBlocks tagged "table" (cell structure lives
  in the JSON/HTML output, not in ALTO); figure blocks become <Illustration>.
* ``validate_alto_structure`` checks internal consistency; full XSD validation
  needs the official schema file, which is not bundled (see validate_alto_xsd).
"""
from __future__ import annotations

import re
from typing import Iterable, Optional

from lxml import etree

from .common import get, assign_lines, px_box, words_with_boxes

NS = "http://www.loc.gov/standards/alto/ns-v4#"
XSI = "http://www.w3.org/2001/XMLSchema-instance"
SCHEMA_LOC = f"{NS} http://www.loc.gov/standards/alto/v4/alto-4-2.xsd"
ILLUSTRATION_LABELS = {"figure", "picture", "image", "illustration"}


def _q(tag: str) -> str:
    return f"{{{NS}}}{tag}"


def _slug(label: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "-", (label or "text").strip().lower()) or "text"


def _page_el(layout, page, page_id: str, width: int, height: int, tags_seen: dict, idx: int):
    page_el = etree.SubElement(layout, _q("Page"), ID=page_id, PHYSICAL_IMG_NR=str(idx),
                               WIDTH=str(width), HEIGHT=str(height))
    ps = etree.SubElement(page_el, _q("PrintSpace"), ID=f"{page_id}_PS", HPOS="0", VPOS="0",
                          WIDTH=str(width), HEIGHT=str(height))
    blocks = list(get(page, "blocks", []) or [])
    lines = list(get(page, "lines", []) or [])
    # engines may nest lines inside blocks; if lines is empty, gather them
    if not lines:
        for b in blocks:
            lines.extend(get(b, "lines", []) or [])
    per_block, orphans = assign_lines(blocks, lines)

    def emit_block(label: str, bbox, block_lines, bid: str):
        slug = _slug(label)
        hp, vp, w, h = px_box(bbox, width, height)
        if slug in ILLUSTRATION_LABELS and not block_lines:
            etree.SubElement(ps, _q("Illustration"), ID=bid, HPOS=str(hp), VPOS=str(vp),
                             WIDTH=str(w), HEIGHT=str(h), TYPE=label)
            return
        tags_seen.setdefault(slug, label)
        tb = etree.SubElement(ps, _q("TextBlock"), ID=bid, HPOS=str(hp), VPOS=str(vp),
                              WIDTH=str(w), HEIGHT=str(h), TAGREFS=f"TAG_{slug}")
        for li, ln in enumerate(block_lines, 1):
            lhp, lvp, lw, lh = px_box(get(ln, "box"), width, height)
            tl = etree.SubElement(tb, _q("TextLine"), ID=f"{bid}_L{li}", HPOS=str(lhp), VPOS=str(lvp),
                                  WIDTH=str(lw), HEIGHT=str(lh))
            wc = max(0.0, min(1.0, float(get(ln, "confidence", 0.0) or 0.0)))
            words = words_with_boxes(get(ln, "text", "") or "", lhp, lvp, lw, lh)
            for wi, (txt, x, y, ww, hh) in enumerate(words, 1):
                etree.SubElement(tl, _q("String"), ID=f"{bid}_L{li}_W{wi}", CONTENT=txt,
                                 HPOS=str(x), VPOS=str(y), WIDTH=str(ww), HEIGHT=str(hh), WC=f"{wc:.2f}")
                if wi < len(words):
                    nx = words[wi][1]
                    gap = max(1, nx - (x + ww))
                    etree.SubElement(tl, _q("SP"), ID=f"{bid}_L{li}_S{wi}", HPOS=str(x + ww),
                                     VPOS=str(y), WIDTH=str(gap), HEIGHT=str(hh))

    for bi, (b, bl) in enumerate(zip(blocks, per_block), 1):
        emit_block(get(b, "label", "text") or "text", get(b, "bbox"), bl, f"{page_id}_B{bi}")
    if orphans:
        # never drop text that no block claims
        xs = [px_box(get(l, "box"), width, height) for l in orphans]
        x0 = min(a[0] for a in xs); y0 = min(a[1] for a in xs)
        x1 = max(a[0] + a[2] for a in xs); y1 = max(a[1] + a[3] for a in xs)
        nb = (x0 / width, y0 / height, x1 / width, y1 / height)
        emit_block("unassigned", nb, orphans, f"{page_id}_BX")
    return page_el


def document_to_alto(
    pages: Iterable,
    page_sizes: dict[int, tuple[int, int]] | tuple[int, int],
    source_files: Optional[dict[int, str]] = None,
    software: str = "doc_ocr",
    software_version: str = "0.1",
) -> bytes:
    """Serialize pages to ONE ALTO document (one <Page> per input page).

    page_sizes: pixel (width, height) per page number, or one size for all.
    """
    pages = list(pages)
    root = etree.Element(_q("alto"), nsmap={None: NS, "xsi": XSI})
    root.set(f"{{{XSI}}}schemaLocation", SCHEMA_LOC)
    root.set("SCHEMAVERSION", "4.2")
    desc = etree.SubElement(root, _q("Description"))
    etree.SubElement(desc, _q("MeasurementUnit")).text = "pixel"
    if source_files:
        sii = etree.SubElement(desc, _q("sourceImageInformation"))
        etree.SubElement(sii, _q("fileName")).text = next(iter(source_files.values()))
    proc = etree.SubElement(desc, _q("OCRProcessing"), ID="OCR_1")
    step = etree.SubElement(proc, _q("ocrProcessingStep"))
    etree.SubElement(step, _q("processingStepDescription")).text = (
        "Word boxes interpolated from line boxes; word confidence copied from line confidence; "
        "table cell structure not represented (see JSON output).")
    sw = etree.SubElement(step, _q("processingSoftware"))
    etree.SubElement(sw, _q("softwareName")).text = software
    etree.SubElement(sw, _q("softwareVersion")).text = software_version
    tags_el = etree.SubElement(root, _q("Tags"))
    layout = etree.SubElement(root, _q("Layout"))

    tags_seen: dict[str, str] = {}
    for i, p in enumerate(pages, 1):
        num = int(get(p, "page_number", i) or i)
        size = page_sizes if isinstance(page_sizes, tuple) else page_sizes[num]
        _page_el(layout, p, f"P{num}", int(size[0]), int(size[1]), tags_seen, num)
    for slug, label in tags_seen.items():
        etree.SubElement(tags_el, _q("LayoutTag"), ID=f"TAG_{slug}", LABEL=label)
    return etree.tostring(root, xml_declaration=True, encoding="UTF-8", pretty_print=True)


def validate_alto_structure(xml: bytes) -> list[str]:
    """Internal consistency checks.  Returns a list of problems (empty = ok).

    NOT a substitute for XSD validation.
    """
    problems: list[str] = []
    root = etree.fromstring(xml)
    ids = [e.get("ID") for e in root.iter() if e.get("ID")]
    dup = {i for i in ids if ids.count(i) > 1}
    if dup:
        problems.append(f"duplicate IDs: {sorted(dup)[:5]}")
    tag_ids = {e.get("ID") for e in root.iter(_q("LayoutTag"))}
    for tb in root.iter(_q("TextBlock")):
        for ref in (tb.get("TAGREFS") or "").split():
            if ref not in tag_ids:
                problems.append(f"{tb.get('ID')}: TAGREFS {ref} has no LayoutTag")
    for page in root.iter(_q("Page")):
        pw, ph = int(page.get("WIDTH")), int(page.get("HEIGHT"))
        for el in page.iter():
            if el.get("HPOS") is None:
                continue
            x, y, w, h = (int(el.get(k)) for k in ("HPOS", "VPOS", "WIDTH", "HEIGHT"))
            if x < 0 or y < 0 or w <= 0 or h <= 0 or x + w > pw + 1 or y + h > ph + 1:
                problems.append(f"{el.get('ID')}: box outside page or non-positive size")
    for s in root.iter(_q("String")):
        if not (s.get("CONTENT") or "").strip():
            problems.append(f"{s.get('ID')}: empty CONTENT")
        wc = float(s.get("WC", "0"))
        if not 0.0 <= wc <= 1.0:
            problems.append(f"{s.get('ID')}: WC out of range")
    return problems


def validate_alto_xsd(xml: bytes, xsd_path: str) -> list[str]:
    """Validate against an ALTO XSD you supply (download alto-4-2.xsd from loc.gov)."""
    schema = etree.XMLSchema(etree.parse(xsd_path))
    doc = etree.fromstring(xml)
    schema.validate(doc)
    return [str(e) for e in schema.error_log]
