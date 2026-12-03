"""SQLite FTS5 line-level search index with variants, fuzzy and phonetic match.

Zero-dependency (stdlib sqlite3).  Every hit carries doc, page, line box,
engine confidence and HOW it matched, so a UI can show provenance and never
present a fuzzy or low-confidence hit as exact.

Tables: docs, lines (+ lines_fts word index, lines_tri trigram index when the
SQLite build supports it), phon (Soundex per word), entities (optional facets).
"""
from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass, field
from typing import Iterable, Optional

from .variants import VariantMap, fold

# OCR/hand confusable pairs get a cheap substitution cost in fuzzy matching.
_CONFUSABLE = {frozenset(p) for p in [
    ("l", "1"), ("l", "i"), ("i", "1"), ("o", "0"), ("c", "e"), ("u", "n"), ("h", "b"),
    ("f", "s"), ("a", "o"), ("m", "n"), ("v", "y"), ("t", "l"), ("r", "n"), ("5", "s"),
]}


def _weighted_lev(a: str, b: str) -> float:
    if a == b:
        return 0.0
    prev = [float(j) for j in range(len(b) + 1)]
    for i, ca in enumerate(a, 1):
        cur = [float(i)]
        for j, cb in enumerate(b, 1):
            sub = 0.0 if ca == cb else (0.4 if frozenset((ca, cb)) in _CONFUSABLE else 1.0)
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + sub))
        prev = cur
    return prev[-1]


def fuzzy_distance(a: str, b: str) -> float:
    """Weighted edit distance, also trying rn<->m / cl<->d / vv<->w folds."""
    def fold2(s):
        return s.replace("rn", "m").replace("cl", "d").replace("vv", "w")
    return min(_weighted_lev(a, b), _weighted_lev(fold2(a), fold2(b)))


def soundex(word: str) -> str:
    w = re.sub(r"[^a-z]", "", fold(word))
    if not w:
        return ""
    codes = {**dict.fromkeys("bfpv", "1"), **dict.fromkeys("cgjkqsxz", "2"), **dict.fromkeys("dt", "3"),
             "l": "4", **dict.fromkeys("mn", "5"), "r": "6"}
    out, last = w[0].upper(), codes.get(w[0], "")
    for ch in w[1:]:
        c = codes.get(ch, "")
        if c and c != last:
            out += c
        if ch not in "hw":
            last = c
    return (out + "000")[:4]


@dataclass
class Hit:
    doc_id: str
    page: int
    line_no: int
    text: str
    box: tuple[float, float, float, float]
    confidence: float
    score: float
    match_type: str          # exact | variant | fuzzy | phonetic
    matched: list[str] = field(default_factory=list)
    label: str = ""
    low_confidence: bool = False


_SCHEMA = """
CREATE TABLE IF NOT EXISTS docs(doc_id TEXT PRIMARY KEY, title TEXT, date TEXT, meta TEXT);
CREATE TABLE IF NOT EXISTS lines(
  id INTEGER PRIMARY KEY, doc_id TEXT, page INTEGER, line_no INTEGER, text TEXT, norm TEXT,
  x0 REAL, y0 REAL, x1 REAL, y1 REAL, confidence REAL, engine TEXT, label TEXT);
CREATE INDEX IF NOT EXISTS lines_doc ON lines(doc_id, page);
CREATE VIRTUAL TABLE IF NOT EXISTS lines_fts USING fts5(norm, tokenize='unicode61 remove_diacritics 2');
CREATE TABLE IF NOT EXISTS phon(line_id INTEGER, code TEXT, word TEXT);
CREATE INDEX IF NOT EXISTS phon_code ON phon(code);
CREATE TABLE IF NOT EXISTS entities(line_id INTEGER, doc_id TEXT, page INTEGER, type TEXT, name TEXT, linked_uri TEXT);
CREATE INDEX IF NOT EXISTS ent_name ON entities(type, name);
"""


class SearchIndex:
    def __init__(self, path: str = ":memory:", variants: Optional[VariantMap] = None):
        self.db = sqlite3.connect(path)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(_SCHEMA)
        self.variants = variants or VariantMap()
        try:
            self.db.execute("CREATE VIRTUAL TABLE IF NOT EXISTS lines_tri USING fts5(norm, tokenize='trigram')")
            self.has_trigram = True
        except sqlite3.OperationalError:
            self.has_trigram = False

    # ---------------- indexing ----------------
    def remove_document(self, doc_id: str) -> None:
        ids = [r[0] for r in self.db.execute("SELECT id FROM lines WHERE doc_id=?", (doc_id,))]
        for i in ids:
            self.db.execute("DELETE FROM lines_fts WHERE rowid=?", (i,))
            if self.has_trigram:
                self.db.execute("DELETE FROM lines_tri WHERE rowid=?", (i,))
        self.db.execute("DELETE FROM phon WHERE line_id IN (SELECT id FROM lines WHERE doc_id=?)", (doc_id,))
        self.db.execute("DELETE FROM entities WHERE doc_id=?", (doc_id,))
        self.db.execute("DELETE FROM lines WHERE doc_id=?", (doc_id,))
        self.db.execute("DELETE FROM docs WHERE doc_id=?", (doc_id,))

    def index_document(self, doc: dict, title: str = "", date: str = "") -> int:
        """Index a document.json dict (pages -> lines with normalized boxes). Idempotent."""
        from export.common import get, assign_lines, norm_box
        doc_id = doc["document_id"]
        self.remove_document(doc_id)
        self.db.execute("INSERT INTO docs VALUES(?,?,?,?)",
                        (doc_id, title, date, json.dumps({"feature_scores": doc.get("feature_scores", {})})))
        n = 0
        for p in doc.get("pages", []):
            blocks, lines = list(p.get("blocks", [])), list(p.get("lines", []))
            per_block, orphans = assign_lines(blocks, lines)
            label_of = {}
            for b, bl in zip(blocks, per_block):
                for ln in bl:
                    label_of[id(ln)] = b.get("label", "")
            for li, ln in enumerate(lines, 1):
                text = ln.get("text", "") or ""
                if not text.strip():
                    continue
                norm = fold(text)
                x0, y0, x1, y1 = norm_box(ln["box"])
                cur = self.db.execute(
                    "INSERT INTO lines(doc_id,page,line_no,text,norm,x0,y0,x1,y1,confidence,engine,label) "
                    "VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                    (doc_id, int(p.get("page_number", 0)), li, text, norm, x0, y0, x1, y1,
                     float(ln.get("confidence", 0.0) or 0.0), p.get("engine", ""), label_of.get(id(ln), "unassigned")))
                rid = cur.lastrowid
                self.db.execute("INSERT INTO lines_fts(rowid,norm) VALUES(?,?)", (rid, norm))
                if self.has_trigram:
                    self.db.execute("INSERT INTO lines_tri(rowid,norm) VALUES(?,?)", (rid, norm))
                for w in set(norm.split()):
                    code = soundex(w)
                    if code:
                        self.db.execute("INSERT INTO phon VALUES(?,?,?)", (rid, code, w))
                n += 1
        self.db.commit()
        return n

    def add_entities(self, doc_id: str, page: int, entities: Iterable[dict]) -> int:
        """entities: dicts with type, name, optional linked_uri, optional line_no."""
        n = 0
        for e in entities:
            lid = None
            if e.get("line_no") is not None:
                r = self.db.execute("SELECT id FROM lines WHERE doc_id=? AND page=? AND line_no=?",
                                    (doc_id, page, e["line_no"])).fetchone()
                lid = r["id"] if r else None
            self.db.execute("INSERT INTO entities VALUES(?,?,?,?,?,?)",
                            (lid, doc_id, page, e["type"], fold(e["name"]).strip(), e.get("linked_uri")))
            n += 1
        self.db.commit()
        return n

    # ---------------- search ----------------
    def _row_to_hit(self, r, score, mtype, matched, min_conf) -> Hit:
        return Hit(r["doc_id"], r["page"], r["line_no"], r["text"], (r["x0"], r["y0"], r["x1"], r["y1"]),
                   r["confidence"], score, mtype, matched, r["label"] or "",
                   low_confidence=(r["confidence"] < min_conf))

    @staticmethod
    def _parse(query: str) -> list[tuple[str, bool]]:
        out = []
        for m in re.finditer(r'"([^"]+)"|(\S+)', query):
            if m.group(1):
                out.append((fold(m.group(1)).strip(), True))
            else:
                t = fold(m.group(2)).strip()
                if t:
                    out.extend((x, False) for x in t.split())
        return out

    def search(self, query: str, limit: int = 20, fuzzy: bool = True, phonetic: bool = False,
               doc_id: Optional[str] = None, entity: Optional[tuple[str, str]] = None,
               max_fuzzy_distance: float = 1.2, low_conf_below: float = 0.5) -> list[Hit]:
        terms = self._parse(query)
        if not terms:
            return []
        hits: dict[int, Hit] = {}
        filt, params = "", []
        if doc_id:
            filt += " AND l.doc_id=?"; params.append(doc_id)
        if entity:
            filt += (" AND l.id IN (SELECT line_id FROM entities WHERE type=? AND name=?)")
            params += [entity[0], fold(entity[1]).strip()]

        # 1) exact + variant via FTS5
        clauses, any_variant = [], False
        for t, is_phrase in terms:
            if is_phrase:
                clauses.append('"' + t.replace('"', '') + '"')
            else:
                alts = self.variants.expand(t)
                any_variant |= len(alts) > 1
                clauses.append("(" + " OR ".join('"' + a.replace('"', '') + '"' for a in sorted(alts)) + ")")
        fts_q = " AND ".join(clauses)
        try:
            rows = self.db.execute(
                "SELECT l.*, bm25(lines_fts) AS s FROM lines_fts JOIN lines l ON l.id=lines_fts.rowid "
                f"WHERE lines_fts MATCH ?{filt} ORDER BY s LIMIT ?", [fts_q, *params, limit]).fetchall()
        except sqlite3.OperationalError:
            rows = []
        qwords = {t for t, p in terms if not p}
        for r in rows:
            words = set(r["norm"].split())
            is_exact = bool(qwords) and qwords <= words or any(t in r["norm"] for t, p in terms if p)
            hits[r["id"]] = self._row_to_hit(r, 100.0 - r["s"], "exact" if is_exact else "variant",
                                             sorted(qwords & words) or [t for t, _ in terms], low_conf_below)

        # 2) fuzzy (OCR-error tolerant): trigram candidates -> weighted edit distance
        if fuzzy and self.has_trigram and len(hits) < limit:
            for t, is_phrase in terms:
                if is_phrase or len(t) < 4:
                    continue
                grams = {t[i:i + 3] for i in range(len(t) - 2)}
                tri_q = " OR ".join(f'"{g}"' for g in grams)
                cand = self.db.execute(
                    "SELECT l.* FROM lines_tri JOIN lines l ON l.id=lines_tri.rowid "
                    f"WHERE lines_tri MATCH ?{filt} LIMIT 500", [tri_q, *params]).fetchall()
                for r in cand:
                    if r["id"] in hits:
                        continue
                    best, bw = 99.0, ""
                    for w in r["norm"].split():
                        d = fuzzy_distance(t, w)
                        if d < best:
                            best, bw = d, w
                    if best <= min(max_fuzzy_distance, max(0.8, len(t) / 4)):
                        hits[r["id"]] = self._row_to_hit(r, 50.0 - best, "fuzzy", [bw], low_conf_below)

        # 3) phonetic (opt-in: names)
        if phonetic and len(hits) < limit:
            for t, is_phrase in terms:
                if is_phrase:
                    continue
                code = soundex(t)
                if not code:
                    continue
                for pr in self.db.execute("SELECT line_id, word FROM phon WHERE code=? LIMIT 500", (code,)):
                    if pr["line_id"] in hits:
                        continue
                    r = self.db.execute(f"SELECT l.* FROM lines l WHERE l.id=?{filt}", [pr["line_id"], *params]).fetchone()
                    if r:
                        hits[pr["line_id"]] = self._row_to_hit(r, 10.0, "phonetic", [pr["word"]], low_conf_below)

        order = {"exact": 0, "variant": 1, "fuzzy": 2, "phonetic": 3}
        return sorted(hits.values(), key=lambda h: (order[h.match_type], -h.score))[:limit]
