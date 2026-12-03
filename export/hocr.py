"""hOCR (HTML) serializer: ocr_page > ocr_carea > ocr_line > ocrx_word."""
from __future__ import annotations

import html
from typing import Iterable, Optional

from .common import get, assign_lines, px_box, words_with_boxes, conf_pct


def _bbox(hp, vp, w, h) -> str:
    return f"bbox {hp} {vp} {hp + w} {vp + h}"


def page_to_hocr_div(page, width: int, height: int, page_no: int, image_name: str = "") -> str:
    blocks = list(get(page, "blocks", []) or [])
    lines = list(get(page, "lines", []) or [])
    if not lines:
        for b in blocks:
            lines.extend(get(b, "lines", []) or [])
    per_block, orphans = assign_lines(blocks, lines)
    groups = [(get(b, "label", "text") or "text", get(b, "bbox"), bl) for b, bl in zip(blocks, per_block)]
    if orphans:
        xs = [px_box(get(l, "box"), width, height) for l in orphans]
        x0 = min(a[0] for a in xs); y0 = min(a[1] for a in xs)
        x1 = max(a[0] + a[2] for a in xs); y1 = max(a[1] + a[3] for a in xs)
        groups.append(("unassigned", (x0 / width, y0 / height, x1 / width, y1 / height), orphans))

    img = f'; image "{html.escape(image_name, quote=True)}"' if image_name else ""
    out = [f"<div class='ocr_page' id='page_{page_no}' title='bbox 0 0 {width} {height}; ppageno {page_no - 1}{img}'>"]
    for bi, (label, bbox, bl) in enumerate(groups, 1):
        hp, vp, w, h = px_box(bbox, width, height)
        out.append(f"  <div class='ocr_carea' id='block_{page_no}_{bi}' data-label='{html.escape(str(label), quote=True)}' "
                   f"title='{_bbox(hp, vp, w, h)}'>")
        for li, ln in enumerate(bl, 1):
            lhp, lvp, lw, lh = px_box(get(ln, "box"), width, height)
            out.append(f"    <span class='ocr_line' id='line_{page_no}_{bi}_{li}' title='{_bbox(lhp, lvp, lw, lh)}'>")
            conf = conf_pct(get(ln, "confidence", 0.0))
            for wi, (txt, x, y, ww, hh) in enumerate(words_with_boxes(get(ln, "text", "") or "", lhp, lvp, lw, lh), 1):
                out.append(f"      <span class='ocrx_word' id='word_{page_no}_{bi}_{li}_{wi}' "
                           f"title='{_bbox(x, y, ww, hh)}; x_wconf {conf}'>{html.escape(txt)}</span>")
            out.append("    </span>")
        out.append("  </div>")
    out.append("</div>")
    return "\n".join(out)


def document_to_hocr(pages: Iterable, page_sizes, software: str = "doc_ocr") -> str:
    pages = list(pages)
    body = []
    for i, p in enumerate(pages, 1):
        num = int(get(p, "page_number", i) or i)
        size = page_sizes if isinstance(page_sizes, tuple) else page_sizes[num]
        body.append(page_to_hocr_div(p, int(size[0]), int(size[1]), num))
    return (
        "<?xml version='1.0' encoding='UTF-8'?>\n"
        "<!DOCTYPE html>\n<html xmlns='http://www.w3.org/1999/xhtml' lang='en'>\n<head>\n"
        "<meta charset='utf-8'/>\n<title></title>\n"
        f"<meta name='ocr-system' content='{html.escape(software)}'/>\n"
        "<meta name='ocr-capabilities' content='ocr_page ocr_carea ocr_line ocrx_word'/>\n"
        "<!-- word boxes interpolated from line boxes; x_wconf is the line confidence -->\n"
        "</head>\n<body>\n" + "\n".join(body) + "\n</body>\n</html>\n"
    )
