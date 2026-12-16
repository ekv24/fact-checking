import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from evals.stage_coverage import REVIEW, audit, format_report


class CoverageTests(unittest.TestCase):
    def write_rows(self, name, rows):
        body = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        (self.data / name).write_text(body, encoding="utf-8-sig")

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.data = Path(temp.name)
        urls = ["https://example.org/a", "https://www.example.org/b"]
        fact = {"quote": "Факт", "span": [0, 4], "kind": "fact", "label": "supports", "origin": "natural",
                "evidence": [{"url": url, "quote": "Цитата"} for url in urls]}
        opinion = {"quote": "Мнение", "span": [5, 11], "kind": "opinion", "label": None, "evidence": []}
        self.post = {
            "id": "p", "split": "test", "event_group": "event", "text": "Факт Мнение",
            "claims": [fact, opinion], "source": {"url": urls[0]},
            "annotation": {"status": "labeled", "checked_by": []},
        }
        single = dict(self.post, id="s", event_group="other", split="dev", text="Мнение",
                      claims=[dict(opinion, span=[0, 6])])
        self.write_rows("tasks.jsonl", [self.post, single])
        self.write_rows("live.jsonl", [self.post])
        self.write_rows("annotations.jsonl", [{"id": "p", "provenance": {"scope": "full_post"}},
                                              {"id": "s", "provenance": {"scope": "pilot"}}])
        self.write_rows("sources.jsonl", [{"url": url, "retrieval": "direct", "excerpts": ["Цитата"]}
                                          for url in urls])
        self.write_rows("link_check.jsonl", [{"outcome": "matched"}, {"outcome": "unreachable"}])
        review = self.data / REVIEW
        review.parent.mkdir()
        with review.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(["id", "span_start", "quote", "kind", "label", "reviewer", "reviewed_on",
                             "decision", "comment"])
            writer.writerow(["p", 0, "Факт", "fact", "supports", "", "", "", "Заметка"])
            writer.writerow(["p", 5, "Мнение", "opinion", "", "Читатель", "2026-12-01", "ok", ""])

    def test_denominators_and_source_coverage(self):
        report = audit(self.data)
        self.assertEqual(report["tasks"]["all"]["tasks"], 2)
        self.assertEqual(report["tasks"]["all"]["claims"], 3)
        self.assertEqual(report["tasks"]["dev"]["whole_input_claims"], 1)
        self.assertEqual(report["live"]["dev"]["claims"], 0)
        live = report["live"]["test"]
        self.assertEqual(live["kinds"], {"fact": 1, "opinion": 1})
        self.assertEqual(live["verdicts"], {"supports": 1})
        self.assertEqual(live["full_post_tasks"], 1)
        self.assertEqual(live["mixed_kind_tasks"], 1)
        self.assertEqual(live["domains"], {"example.org": 2})
        self.assertEqual(live["distinct_urls"], 2)
        self.assertEqual(live["facts_with_multiple_urls"], 1)
        self.assertEqual(live["quotes_in_saved_excerpts"], 2)
        self.assertEqual(report["link_check"]["unreachable"], 1)
        self.assertIn("live test", format_report(report))

    def test_review_notes_are_not_decisions_and_template_is_supported(self):
        report = audit(self.data)
        self.assertEqual(report["review"]["rows"], 2)
        self.assertEqual(report["review"]["decisions_with_reviewer_and_date"], 1)
        self.assertEqual(report["tasks"]["all"]["checked_tasks"], 0)
        (self.data / REVIEW).rename(self.data / "review_60.template.csv")
        self.assertEqual(audit(self.data)["review"]["file"], "review_60.template.csv")

    def test_stale_live_data_and_corrupt_spans_are_rejected(self):
        self.write_rows("live.jsonl", [dict(self.post, split="dev")])
        with self.assertRaisesRegex(ValueError, "live.jsonl"):
            audit(self.data)
        self.post["claims"][0]["span"] = [1, 4]
        for name in ("tasks.jsonl", "live.jsonl"):
            self.write_rows(name, [self.post])
        with self.assertRaisesRegex(ValueError, "границы"):
            audit(self.data)
