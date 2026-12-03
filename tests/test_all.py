import json, sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from lxml import etree

from tests import synth
from preprocess.cleanup import clean_page, estimate_skew, binarize_for_printed, Transform
from preprocess.page_classifier import classify_page, route_page
from export.alto import document_to_alto, validate_alto_structure, NS
from export.hocr import document_to_hocr
from search.index import SearchIndex, soundex, fuzzy_distance
from search.variants import VariantMap

DOC = {
    "document_id": "minutes_1871",
    "feature_scores": {},
    "pages": [{
        "page_number": 1, "engine": "indra", "source": "ocr",
        "blocks": [
            {"label": "SectionHeader", "bbox": [0.1, 0.05, 0.9, 0.10], "text": "Minutes"},
            {"label": "Text", "bbox": [0.1, 0.12, 0.9, 0.40], "text": "body"},
            {"label": "Picture", "bbox": [0.1, 0.5, 0.5, 0.7], "text": ""},
        ],
        "lines": [
            {"text": "Minutes of the Society", "box": [0.1, 0.05, 0.9, 0.10], "confidence": 0.97, "alternatives": []},
            {"text": "The publick meeting was held", "box": [0.1, 0.12, 0.9, 0.16], "confidence": 0.91, "alternatives": []},
            {"text": "Governour Smyth presided", "box": [0.1, 0.17, 0.9, 0.21], "confidence": 0.42, "alternatives": []},
            {"text": "stray marginal note", "box": [0.92, 0.80, 0.99, 0.84], "confidence": 0.60, "alternatives": []},
        ],
    }],
}


class Preprocess(unittest.TestCase):
    def test_deskew_recovers_angle(self):
        for deg in (-3.0, 2.0):
            img = synth.rotate(synth.printed(), deg)
            ang, ok = estimate_skew(img)
            self.assertTrue(ok)
            self.assertAlmostEqual(ang, -deg, delta=0.5)

    def test_flat_profile_not_rotated(self):
        blank = np.full((800, 600), 230, np.uint8)
        gray, t = clean_page(blank)
        self.assertEqual(t.rotation_deg, 0.0)

    def test_no_binarization_by_default(self):
        gray, _ = clean_page(synth.printed())
        self.assertGreater(len(np.unique(gray)), 8)  # still grayscale

    def test_faint_strokes_survive_despeckle(self):
        img = np.full((600, 800), 230, np.uint8)
        img[300:304, 100:700] = 205          # faint pencil line (4 px thick)
        out, _ = clean_page(img, deskew=False)
        self.assertTrue((out[300:304, 100:700] < 215).mean() > 0.9)

    def test_transform_maps_back_to_original(self):
        img = synth.rotate(synth.printed(), 2.0)
        gray, t = clean_page(img, crop=True)
        self.assertIsNotNone(t.crop_xywh)
        # centre of the cleaned image must map inside the original page
        x, y = t.to_original(gray.shape[1] / 2, gray.shape[0] / 2)
        self.assertTrue(0 < x < img.shape[1] and 0 < y < img.shape[0])

    def test_binarize_only_on_request(self):
        b = binarize_for_printed(synth.printed())
        self.assertEqual(set(np.unique(b)), {0, 255})


class Classifier(unittest.TestCase):
    def test_printed_and_table(self):
        self.assertEqual(classify_page(synth.printed()).kind, "printed")
        self.assertEqual(classify_page(synth.table()).kind, "table")

    def test_printed_gets_binarize_and_no_htr(self):
        h = route_page(classify_page(synth.printed()))
        self.assertTrue(h.binarize); self.assertFalse(h.use_htr)

    def test_blank(self):
        self.assertEqual(classify_page(np.full((500, 500), 240, np.uint8)).kind, "blank")

    def test_unknown_is_not_claimed_as_print(self):
        noise = (np.random.RandomState(0).rand(400, 400) * 255).astype(np.uint8)
        self.assertNotEqual(classify_page(noise).kind, "printed")


class Export(unittest.TestCase):
    def setUp(self):
        self.alto = document_to_alto(DOC["pages"], (2000, 3000), {1: "p1.tif"})

    def test_alto_wellformed_and_consistent(self):
        self.assertEqual(validate_alto_structure(self.alto), [])
        root = etree.fromstring(self.alto)
        self.assertEqual(root.get("SCHEMAVERSION"), "4.2")

    def test_alto_keeps_all_text_including_orphans(self):
        root = etree.fromstring(self.alto)
        text = " ".join(s.get("CONTENT") for s in root.iter(f"{{{NS}}}String"))
        for ln in DOC["pages"][0]["lines"]:
            for word in ln["text"].split():
                self.assertIn(word, text)
        self.assertEqual(len(list(root.iter(f"{{{NS}}}Illustration"))), 1)

    def test_alto_pixel_boxes(self):
        root = etree.fromstring(self.alto)
        first = next(root.iter(f"{{{NS}}}TextLine"))
        self.assertEqual((first.get("HPOS"), first.get("WIDTH")), ("200", "1600"))

    def test_validator_catches_bad_box(self):
        bad = self.alto.replace(b'WIDTH="1600"', b'WIDTH="99999"', 1)
        self.assertTrue(validate_alto_structure(bad))

    def test_hocr_structure(self):
        h = document_to_hocr(DOC["pages"], (2000, 3000))
        for cls in ("ocr_page", "ocr_carea", "ocr_line", "ocrx_word"):
            self.assertIn(f"class='{cls}'", h)
        self.assertIn("x_wconf 42", h)
        self.assertIn("bbox 0 0 2000 3000", h)


class Search(unittest.TestCase):
    def setUp(self):
        vm = VariantMap([{"public", "publick"}, {"governor", "governour"}])
        self.idx = SearchIndex(":memory:", vm)
        self.idx.index_document(DOC, title="Minutes")

    def test_exact(self):
        h = self.idx.search("minutes")
        self.assertEqual(h[0].match_type, "exact")

    def test_variant_spelling(self):
        h = self.idx.search("public meeting")
        self.assertTrue(h and h[0].match_type in {"variant", "exact"})
        self.assertIn("publick", h[0].text)

    def test_fuzzy_ocr_error(self):
        h = self.idx.search("Soeiety")   # c->e confusion
        self.assertTrue(any(x.match_type == "fuzzy" and "Society" in x.text for x in h))

    def test_low_confidence_flagged(self):
        h = self.idx.search("governor")
        self.assertTrue(h and h[0].low_confidence)

    def test_phonetic_names_opt_in(self):
        self.assertFalse(any(x.match_type == "phonetic" for x in self.idx.search("Smith")))
        ph = self.idx.search("Smith", phonetic=True)
        self.assertTrue(any("Smyth" in x.text for x in ph))

    def test_provenance_box(self):
        h = self.idx.search("presided")[0]
        self.assertEqual(h.box, (0.1, 0.17, 0.9, 0.21))
        self.assertEqual((h.doc_id, h.page), ("minutes_1871", 1))

    def test_reindex_is_idempotent(self):
        self.idx.index_document(DOC)
        self.assertEqual(len(self.idx.search("minutes")), 1)
        n = self.idx.db.execute("SELECT COUNT(*) FROM lines").fetchone()[0]
        self.assertEqual(n, 4)

    def test_entity_filter(self):
        self.idx.add_entities("minutes_1871", 1, [{"type": "person", "name": "Smyth", "line_no": 3}])
        h = self.idx.search("presided", entity=("person", "smyth"))
        self.assertEqual(len(h), 1)
        self.assertEqual(self.idx.search("minutes", entity=("person", "smyth")), [])

    def test_soundex_and_distance(self):
        self.assertEqual(soundex("Smith"), soundex("Smyth"))
        self.assertLess(fuzzy_distance("society", "soeiety"), 1.0)
        self.assertLess(fuzzy_distance("modern", "rnodern"), 1.0)  # m -> rn fold


if __name__ == "__main__":
    unittest.main(verbosity=1)
