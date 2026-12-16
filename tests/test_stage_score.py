import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from evals.stage_score import main, score


URL = "https://www.example.org/page/?id=4"
GOLD = {"url": URL, "quote": "Рост на 5%", "stance": "supports"}
FACT = {"span": [0, 10], "kind": "fact", "label": "supports", "evidence": [GOLD]}
OPINION = {"span": [11, 18], "kind": "opinion", "label": None, "evidence": []}


def task(*claims, key="case"):
    return {"id": key, "text": "Рост на 5%. Успех!", "split": "test", "claims": list(claims),
            "annotation": {"status": "labeled"}}


def card(**fields):
    base = {"span": [0, 10], "kind": "fact", "status": "completed", "verdict": "supports",
            "evidence": [], "trace": []}
    return {**base, **fields}


def query(url, allowed=True):
    return {"branch": "yandex", "operation": "search", "status": "ok" if allowed else "filtered",
            "hits": [{"url": url}], "matched": [url] if allowed else []}


def read(url, method="snippet_fragment", scope="main"):
    return {"branch": "yandex", "operation": "read", "status": "ok", "url": url, "candidate_id": url,
            "excerpt_text": "В мае. Рост\u00a0на\n5% составил...", "excerpt": {"method": method, "parser_scope": scope}}


class StageScoreTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def save(self, *cards, status="completed", key="case"):
        (self.root / f"{key}.json").write_text(json.dumps({"cards": cards, "status": status}), encoding="utf-8")

    def test_partial_run_missing_claims_and_extra_predictions(self):
        self.save(card(span=[0, 18]), card(span=None, kind="opinion", status="incomplete"), status="partial")
        self.save(status="incomplete", key="failed")
        result = score([task(FACT, OPINION), task(FACT, key="failed"), task(FACT, key="absent")], self.root)
        self.assertEqual(result["tasks"]["missing_ids"], ["absent"])
        self.assertEqual(result["tasks"]["status"], {"partial": 1, "incomplete": 1})
        self.assertEqual(result["extraction"]["any_overlap"]["precision"]["rate"], 0.5)
        self.assertEqual(result["extraction"]["exact_span"]["recall"]["rate"], 0)
        self.assertEqual(result["kind"]["confusion"]["opinion->missing"], 1)
        self.assertEqual(result["kind"]["confusion"]["extra->opinion"], 1)
        self.assertEqual(result["kind"]["accuracy_when_matched"]["rate"], 1)
        self.assertEqual(result["kind"]["accuracy"]["total"], 3)
        self.assertEqual(result["fact_verdict"]["accuracy"]["rate"], 0.5)
        self.assertEqual(result["known_sources"]["raw_top5"]["total"], 2)

    def test_actual_routing_includes_search_failures_but_not_just_plan(self):
        failure = {"branch": "yandex", "operation": "search", "status": "search_error"}
        self.save(card(kind="opinion", verdict=None),
                  card(span=[11, 18], status="incomplete", verdict=None, trace=[{"round": 1, "steps": [failure]}]))
        result = score([task(FACT, OPINION)], self.root)
        self.assertEqual(result["kind"]["confusion"], {"fact->opinion": 1, "opinion->fact": 1})
        self.assertEqual(result["kind"]["fact_vs_nonfact_accuracy_when_matched"]["rate"], 0)
        attempts = result["web_search_attempted_by_gold_kind"]
        self.assertEqual(attempts["fact"]["rate"], 0)
        self.assertEqual(attempts["opinion"]["rate"], 1)
        self.assertIsNone(attempts["unverifiable"]["rate"])
        self.assertEqual(result["web"]["search_success"]["rate"], 0)
        self.assertEqual(result["fact_verdict"]["accuracy"]["rate"], 0)
        self.assertIsNone(result["known_sources"]["raw_top5_given_search_attempt"]["rate"])

    def test_first_discovery_then_duplicate_and_saved_window(self):
        alias = "https://example.org/page?id=4#top"
        other = "https://example.org/page?id=5"
        rounds = [
            {"round": 1, "steps": [query(other), read(other, "query_fallback"), read(other, "no_snippet_fallback")]},
            {"round": 2, "steps": [query(alias), query(URL), read(alias), read(other, scope="pdf_first_10_pages"),
                                   {"operation": "read", "branch": "yandex", "url": other, "status": "http_403"}],
             "critic": [{"candidate_id": alias, "decision": "keep"}, {"candidate_id": other, "decision": "reject"}],
             "discarded": [{"candidate_id": other, "reason": "quote_mismatch"}]},
        ]
        evidence = dict(GOLD, direct=True, covers_conditions=True, quote="Рост\nна 5%")
        self.save(card(trace=rounds, evidence=[evidence]))
        result = score([task(FACT)], self.root)
        sources = result["known_sources"]
        self.assertEqual([r["new"] for r in sources["raw_by_query"]], [0, 1, 0])
        self.assertEqual([r["new"] for r in sources["raw_by_round"]], [0, 1])
        self.assertEqual([r["new"] for r in sources["read_by_round"]], [0, 1])
        self.assertEqual(sources["raw_by_query"][-1]["cumulative"]["rate"], 1)
        self.assertEqual(sources["gold_quote_in_saved_window"]["rate"], 1)
        self.assertEqual(sources["keep_given_decision"]["rate"], 1)
        self.assertEqual(sources["also_exact_gold_quote"]["rate"], 1)
        self.assertEqual(result["web"]["read_success"]["rate"], 0.8)
        self.assertEqual(result["web"]["html_anchor_given_snippet"]["rate"], 0.5)
        self.assertEqual(result["web"]["html_anchor_all_reads_with_method"]["total"], 3)
        self.assertEqual(result["web"]["quote_passed_agent_text_check"]["rate"], 0.5)

    def test_found_before_it_was_read(self):
        self.save(card(trace=[{"round": 1, "steps": [query(URL)]},
                              {"round": 2, "steps": [query(URL), read(URL)]}]))
        sources = score([task(FACT)], self.root)["known_sources"]
        self.assertEqual([r["new"] for r in sources["raw_by_round"]], [1, 0])
        self.assertEqual([r["new"] for r in sources["read_by_round"]], [0, 1])

    def test_filtered_hit_and_legacy_unknown_are_not_counted_as_equal(self):
        self.save(card(trace=[{"round": 1, "steps": [query(URL, allowed=False)]}]))
        legacy = query(URL)
        del legacy["hits"]
        page = read(URL)
        del page["excerpt_text"]
        self.save(card(trace=[{"round": 1, "steps": [legacy, page]}]), key="old")
        result = score([task(FACT), task(FACT, key="old")], self.root)["known_sources"]
        self.assertEqual(result["raw_top5"], {"n": 1, "total": 1, "rate": 1})
        self.assertEqual(result["after_host_filter"]["rate"], 0.5)
        self.assertIsNone(result["gold_quote_in_saved_window"]["rate"])
        self.assertIsNone(result["keep_given_decision"]["rate"])

    def test_no_gold_evidence_and_no_runs(self):
        no_evidence = dict(FACT, label="insufficient_data", evidence=[])
        result = score([task(no_evidence)], self.root)
        self.assertIsNone(result["fact_verdict"]["accuracy"]["rate"])
        self.assertIsNone(result["kind"]["macro_f1"])
        self.save(card(verdict="insufficient_data"))
        result = score([task(no_evidence)], self.root)
        self.assertIsNone(result["known_sources"]["raw_top5"]["rate"])
        self.assertEqual(result["fact_verdict"]["accuracy"]["rate"], 1)

    def test_incomplete_card_and_wrong_input_version(self):
        self.save(card(status="incomplete", quote="Рост на 5%"), status="incomplete")
        result = score([task(FACT)], self.root)
        self.assertEqual(result["fact_verdict"]["card_status"], {"incomplete": 1})
        self.assertEqual(result["fact_verdict"]["accuracy"]["rate"], 0)
        self.save(card(quote="Рост на 6%"))
        with self.assertRaisesRegex(ValueError, "версию набора"):
            score([task(FACT)], self.root)

    def test_cli_jsonl_split_and_status(self):
        data = self.root / "tasks.jsonl"
        tasks = [task(FACT), dict(task(FACT, key="dev"), split="dev"),
                 dict(task(FACT, key="ignored"), annotation={"status": "draft"})]
        data.write_text("\n".join(map(json.dumps, tasks)), encoding="utf-8")
        self.save(card())
        output = io.StringIO()
        with patch.object(sys, "argv", ["stage_score", str(data), "--run-dir", str(self.root)]), redirect_stdout(output):
            main()
        result = json.loads(output.getvalue())
        self.assertEqual(result["tasks"]["selected"], 1)
        self.assertEqual(result["tasks"]["scored"], 1)
