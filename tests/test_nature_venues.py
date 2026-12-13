"""Offline regression tests. Use synthetic inputs, never published paper PDFs."""
import io
import json
import os
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlsplit

import pymupdf
from PIL import Image

from p_accept.blind import (
    RawPaper, audit_blinding, blind_paper, blind_pdf_file, render_blind_page_montages,
)
from p_accept.cli import lookup_venue_params
from p_accept.fetchers import datasets as ds
from p_accept.protocol import audit_reference_pool

SOURCE = "S137773608"


def record(number, source=SOURCE, year=2021):
    return {
        "id": f"https://openalex.org/W{number}",
        "publication_year": year, "type": "article",
        "title": f"Resonant inertial sensor {number}",
        "doi": f"https://doi.org/10.1038/s41586-021-0000{number}-1",
        "primary_location": {
            "source": {"id": f"https://openalex.org/{source}"},
            "pdf_url": f"https://example.org/{number}.pdf",
        },
    }


class NatureTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_registry(self):
        self.assertEqual(lookup_venue_params(" nature ", 2022), (.08, None, None))
        self.assertEqual(lookup_venue_params("NC")[0], .25)
        self.assertEqual(lookup_venue_params("ICLR", 2026)[0], .274)
        self.assertEqual(lookup_venue_params("Unknown")[0], .25)
        self.assertEqual(ds._resolve_primary_openalex_source("Nature", headers={})[1], SOURCE)

    def test_terms(self):
        p = RawPaper("a", "Exceptional-point-based accelerometers with enhanced signal-to-noise ratio",
                     "The sensor with the noise and the noise. " * 8)
        terms = ds.extract_candidate_topic_query(p).lower().split()
        self.assertIn("accelerometers", terms)
        self.assertIn("exceptional-point", terms)
        self.assertFalse(set(terms) & {"the", "and", "with", "enhanced", "ratio"})
        self.assertEqual(ds.extract_candidate_topic_query(p, max_terms=0), "")

    def test_independent_leak_detection(self):
        for leak in ("Accepted: 25 May 2022", "Published online: 27 July 2022",
                     "Received: 19 August 2021", "Aidan Lane1, Betty Smith2 & Charlie Smith3",
                     "Peer review information Nature thanks reviewers."):
            self.assertFalse(audit_blinding(leak)[0], leak)
        self.assertFalse(audit_blinding("Aidan Lane1", known_authors=["Aidan Lane"])[0])
        self.assertTrue(audit_blinding("Accepted samples are normalized.")[0])

    def test_pdf_and_montage(self):
        path = self.root / "synthetic.pdf"
        with pymupdf.open() as doc:
            page = doc.new_page(width=600, height=800)
            for y, line in [(65, "Draft title"), (100, "Aidan Lane1, Betty Smith2"),
                            (130, "https://doi.org/10.1038/s41586-021-12345-1"),
                            (165, "Accepted: 12 May 2022"), (230, "Abstract signal survives.")]:
                page.insert_text((75, y), line)
            page = doc.new_page(width=600, height=800)
            page.insert_text((70, 150), "Main results survive.")
            page.insert_text((70, 300), "Online content")
            page.insert_text((70, 450), "Sensitive citation Aidan Lane")
            page = doc.new_page(width=600, height=800)
            page.insert_text((70, 100), "Methods")
            page.insert_text((70, 180), "Allan deviation measurement.")
            page.insert_text((70, 340), "Author contributions Aidan Lane")
            doc.save(path)
        raw = blind_pdf_file(path)
        text = blind_paper(raw, "Paper_01").blind_text
        for term in ("Abstract signal", "Main results", "Allan deviation"):
            self.assertIn(term, text)
        for term in ("Aidan", "Betty", "Accepted:", "s41586", "Sensitive"):
            self.assertNotIn(term, text)
        images = render_blind_page_montages(path, self.root / "images", dpi=72)
        with Image.open(images[0]) as im:
            self.assertLess(im.crop((65, 130, 260, 155)).convert("L").getextrema()[0], 100)
            self.assertGreater(im.crop((65, 425, 260, 460)).convert("L").getextrema()[0], 240)

    def test_verified_download_and_cache(self):
        rows = [record(1), record(1), record(2, "S999"), record(3, year=2020),
                dict(record(4), is_retracted=True), record(5)]
        with pymupdf.open() as doc:
            for _ in range(6):
                doc.new_page().insert_text((100, 200), "Synthetic experimental sensor study")
            pdf = doc.tobytes()
        queries = []

        def request(req, **kwargs):
            params = parse_qs(urlsplit(req.full_url).query)
            self.assertIn("primary_location.source.id:" + SOURCE, params["filter"][0])
            self.assertIn("publication_year:2021", params["filter"][0])
            queries.append(params["search"][0])
            return io.BytesIO(json.dumps({"results": rows if len(queries) > 1 else []}).encode())

        with patch.object(ds.urllib.request, "urlopen", request), patch.object(
            ds, "_read_url", return_value=pdf
        ), patch.object(ds, "fetch_arxiv_references", side_effect=AssertionError):
            files = ds.fetch_open_access_peers("Nature", 2021, self.root, topic="sensor noise circuit",
                                               candidate_title=rows[-1]["title"])
        self.assertIn("sensor", queries)
        self.assertEqual(len(files), 1)
        (self.root / "stale.pdf").write_bytes(pdf)
        valid = ds.load_local_pdf_dir(self.root, venue="Nature", year=2021, prefer_verified=True)
        self.assertEqual(len(valid), 1)
        self.assertEqual(audit_reference_pool(valid[0], valid).valid_refs, [])

    def test_auth_error_without_key_disclosure(self):
        err = io.StringIO()
        with patch.dict(os.environ, OPENALEX_API_KEY="not-a-real-key"), redirect_stderr(err), patch.object(
            ds.urllib.request, "urlopen", side_effect=HTTPError("url", 429, "quota", {}, None)
        ):
            self.assertEqual(ds._journal_works(SOURCE, 2021, "noise", {}, oa_only=True, target=10), [])
        self.assertIn("429", err.getvalue())
        self.assertNotIn("not-a-real-key", err.getvalue())

    def test_ten_distinct_local_downloads(self):
        names = "optical inertial magnetic acoustic photonic current thermal capacitive microwave mechanical".split()
        rows = [dict(record(i), title=f"{name} transducers and precision sensing instruments")
                for i, name in enumerate(names)]

        def download(url, timeout):
            with pymupdf.open() as doc:
                for _ in range(6):
                    doc.new_page().insert_text((100, 200), f"Precision sensing instruments {url[-5]}")
                return doc.tobytes()

        with patch.object(ds.urllib.request, "urlopen", return_value=io.BytesIO(
                json.dumps({"results": rows}).encode())), patch.object(ds, "_read_url", download):
            saved = ds.fetch_open_access_peers("Nature", 2021, self.root, k=10)
        self.assertEqual(len(saved), 10)
        papers = ds.load_local_pdf_dir(self.root, venue="Nature", year=2021, prefer_verified=True)
        self.assertEqual(len(papers), 10)
        self.assertEqual(ds.load_local_pdf_dir(self.root, venue="Nature", year=2020, prefer_verified=True), [])
