"""Archive tools: prep images, export ALTO/hOCR, build/search the index.

  python archive_cli.py prep   scan.png --out prep/ [--crop] [--binarize-if-print]
  python archive_cli.py export ocr_output/document.json --out export/ [--images scans/]
  python archive_cli.py index  ocr_output/document.json --db archive.db [--variants file.tsv]
  python archive_cli.py search archive.db "publick" [--phonetic]
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path


def _sizes(doc, images_dir):
    sizes, files = {}, {}
    if images_dir:
        import cv2
        imgs = sorted(p for p in Path(images_dir).iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff"})
        for i, p in enumerate(imgs, 1):
            im = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
            if im is not None:
                sizes[i] = (im.shape[1], im.shape[0]); files[i] = p.name
    for i, pg in enumerate(doc["pages"], 1):
        n = pg.get("page_number", i)
        if n not in sizes:
            w, h = pg.get("page_width"), pg.get("page_height")
            if w and h:
                sizes[n] = (int(w), int(h))
            else:
                sizes[n] = (1000, 1000)
                print(f"warning: no pixel size for page {n}; using 1000x1000 virtual units "
                      "(pass --images to get real coordinates)", file=sys.stderr)
    return sizes, files


def main(argv=None):
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prep"); p.add_argument("image"); p.add_argument("--out", default="prep")
    p.add_argument("--crop", action="store_true"); p.add_argument("--binarize-if-print", action="store_true")
    e = sub.add_parser("export"); e.add_argument("document_json"); e.add_argument("--out", default="export")
    e.add_argument("--images")
    i = sub.add_parser("index"); i.add_argument("document_json"); i.add_argument("--db", default="archive.db")
    i.add_argument("--variants"); i.add_argument("--title", default="")
    s = sub.add_parser("search"); s.add_argument("db"); s.add_argument("query")
    s.add_argument("--phonetic", action="store_true"); s.add_argument("--variants"); s.add_argument("--limit", type=int, default=10)
    a = ap.parse_args(argv)

    if a.cmd == "prep":
        import cv2
        from preprocess.cleanup import clean_page, binarize_for_printed
        from preprocess.page_classifier import classify_page, route_page
        from dataclasses import asdict
        img = cv2.imread(a.image, cv2.IMREAD_UNCHANGED)
        if img is None:
            sys.exit(f"cannot read {a.image}")
        out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
        gray, t = clean_page(img, crop=a.crop)
        prof = classify_page(gray)
        hint = route_page(prof)
        final = binarize_for_printed(gray) if (a.binarize_if_print and hint.binarize) else gray
        stem = Path(a.image).stem
        cv2.imwrite(str(out / f"{stem}_clean.png"), final)
        (out / f"{stem}_profile.json").write_text(json.dumps(
            {"transform": t.to_dict(), "profile": prof.to_dict(), "routing": asdict(hint)}, indent=2))
        print(prof.kind, asdict(hint))
    elif a.cmd == "export":
        from export.alto import document_to_alto, validate_alto_structure
        from export.hocr import document_to_hocr
        doc = json.loads(Path(a.document_json).read_text(encoding="utf-8"))
        sizes, files = _sizes(doc, a.images)
        out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
        alto = document_to_alto(doc["pages"], sizes, files or None)
        problems = validate_alto_structure(alto)
        (out / "document.alto.xml").write_bytes(alto)
        (out / "document.hocr.html").write_text(document_to_hocr(doc["pages"], sizes), encoding="utf-8")
        print("ALTO structure problems:", problems or "none")
    elif a.cmd == "index":
        from search.index import SearchIndex
        from search.variants import VariantMap
        doc = json.loads(Path(a.document_json).read_text(encoding="utf-8"))
        vm = VariantMap.load(a.variants) if a.variants else VariantMap()
        idx = SearchIndex(a.db, vm)
        print("indexed lines:", idx.index_document(doc, title=a.title))
    elif a.cmd == "search":
        from search.index import SearchIndex
        from search.variants import VariantMap
        idx = SearchIndex(a.db, VariantMap.load(a.variants) if a.variants else VariantMap())
        for h in idx.search(a.query, limit=a.limit, phonetic=a.phonetic):
            flag = " [LOW CONF]" if h.low_confidence else ""
            print(f"{h.match_type:8} {h.doc_id} p{h.page} l{h.line_no} conf={h.confidence:.2f}{flag}  {h.text}")


if __name__ == "__main__":
    main()
