"""Checks for the audit's own logic: how an entry is classified, with no network involved."""
from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import audit


class Identification(unittest.TestCase):
    def test_doi_is_read_from_a_doi_link(self):
        self.assertEqual(audit.identify("https://doi.org/10.1080/10407790.2024.2325648"),
                         {"kind": "doi", "id": "10.1080/10407790.2024.2325648"})

    def test_a_doi_inside_a_publisher_url_is_found(self):
        self.assertEqual(audit.identify("https://doi.org/10.1016/j.watres.2025.123779."),
                         {"kind": "doi", "id": "10.1016/j.watres.2025.123779"})

    def test_arxiv_abs_and_pdf_agree(self):
        for link in ("https://arxiv.org/abs/2212.07564", "https://arxiv.org/pdf/2212.07564"):
            self.assertEqual(audit.identify(link), {"kind": "arxiv", "id": "2212.07564"})

    def test_zenodo_record_is_not_mistaken_for_a_doi(self):
        ident = audit.identify("https://zenodo.org/records/15809637")
        self.assertEqual(ident["kind"], "url")

    def test_openalex_id(self):
        self.assertEqual(audit.identify("https://openalex.org/W7165272645"),
                         {"kind": "openalex", "id": "W7165272645"})


class TitleMatch(unittest.TestCase):
    def test_a_vague_issue_title_does_not_confirm_a_paper(self):
        # issue row "Wind turbine power and evidential uncertainty" against an IEC-style paper
        self.assertLess(audit.title_overlap(
            "Wind turbine power and evidential uncertainty",
            "Wind turbine generator systems: Wind turbine power performance testing"), 0.5)

    def test_the_right_paper_is_confirmed(self):
        self.assertGreaterEqual(audit.title_overlap(
            "Pipe network pressure reconstruction",
            "Reconstructing transient pressures in pipe networks from local observations"), 0.5)

    def test_nothing_is_claimed_without_words(self):
        self.assertEqual(audit.title_overlap("Heat exchanger", None), 0.0)


class Sources(unittest.TestCase):
    def test_the_backlog_is_one_hundred_numbered_entries(self):
        sources = json.loads((Path(audit.__file__).with_name("sources.json"))
                             .read_text(encoding="utf-8"))["studies"]
        self.assertEqual([s["index"] for s in sources], list(range(1, 101)))
        self.assertEqual(len({s["slug"] for s in sources}), 100)
        for study in sources:
            self.assertTrue(study["link"].startswith("http"), study)


class Report(unittest.TestCase):
    def test_every_round_appears_with_its_rows(self):
        records = [
            {"index": 1, "round": 1, "issue_title": "a", "link": "https://x", "access": "open",
             "licenses": [], "status": "not_started", "title": "A"},
            {"index": 2, "round": 2, "issue_title": "b", "link": "https://y", "access": "closed",
             "licenses": [], "status": "in_progress", "title": "B"},
        ]
        with TemporaryDirectory() as folder:
            original = audit.REPORT
            audit.REPORT = Path(folder) / "REGISTRY.md"
            try:
                audit.write_report(records, "2026-12-03T00:00:00Z")
                text = audit.REPORT.read_text(encoding="utf-8")
            finally:
                audit.REPORT = original
        self.assertIn("## Round 1 — 1 study", text)
        self.assertIn("## Round 2 — 1 study", text)
        self.assertIn("(in_progress)", text)


if __name__ == "__main__":
    unittest.main()
