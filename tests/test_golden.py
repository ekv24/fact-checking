import asyncio
import unittest

import httpx
from pydantic import ValidationError

from evals.golden.score import norm_url, score_task, summarize
from golden.links import check_one
from golden.migrate import migrate
from golden.schema import Task
from golden.sheet import build_tasks, draft_rows, split_for
from golden.stats import summarize as dataset_summary

TEXT = "Банк России сохранил ключевую ставку на уровне 14%. Это верное решение."
NEWS = {"id": "web_1", "kind": "web", "url": "https://tass.ru/a", "outlet": "ТАСС", "published_at": "2026-10-23",
        "text": TEXT}
CBR = "https://www.cbr.ru/press/PR?file=23102026_133000key.htm"


def task(**claim):
    base = {"quote": TEXT[:51], "span": [0, 51], "kind": "fact", "label": "supports",
            "evidence": [{"url": CBR, "quote": "сохранить ключевую ставку на уровне 14,00%", "stance": "supports"}]}
    return Task.model_validate({"id": "t1", "split": "dev", "event_group": "cbr", "text": TEXT,
                                "source": {"kind": "web"}, "claims": [dict(base, **claim)]})


class SchemaTests(unittest.TestCase):
    def test_span_must_match_quote(self):
        with self.assertRaises(ValidationError):
            task(span=[1, 52])

    def test_span_cannot_overrun_last_character(self):
        with self.assertRaises(ValidationError):
            task(quote=TEXT, span=[0, len(TEXT) + 1])

    def test_decisive_label_needs_evidence_and_opinion_has_no_label(self):
        with self.assertRaises(ValidationError):
            task(evidence=[])
        with self.assertRaises(ValidationError):
            task(kind="opinion")
        self.assertIsNone(task(kind="opinion", label=None, evidence=[]).claims[0].label)


class SheetTests(unittest.TestCase):
    def rows(self):
        rows = draft_rows(NEWS, [{"quote": TEXT[:51], "kind": "fact"}, {"quote": "Это верное решение.",
                                                                        "kind": "opinion"}])
        rows[0].update(event_group="cbr_oct", label="supports", evidence_url=CBR, evidence_stance="supports",
                       evidence_quote="решил сохранить ключевую ставку", labeled_by="llm")
        return rows

    def test_build_computes_spans_and_split(self):
        tasks, problems = build_tasks(self.rows(), {"web_1": NEWS})
        self.assertEqual(problems, [])
        self.assertEqual(tasks[0].claims[1].span, (52, 71))
        self.assertEqual(tasks[0].split, split_for("cbr_oct"))
        self.assertEqual(tasks[0].annotation.status, "labeled")

    def test_unlabeled_news_is_skipped_and_bad_quote_reported(self):
        rows = self.rows()
        rows[0]["label"] = ""
        self.assertEqual(build_tasks(rows, {"web_1": NEWS}), ([], []))
        rows = self.rows()
        rows[1]["quote"] = "Этого нет в тексте."
        tasks, problems = build_tasks(rows, {"web_1": NEWS})
        self.assertEqual(tasks, [])
        self.assertIn("строка 3", problems[0])

    def test_partial_or_self_review_does_not_promote_task(self):
        rows = self.rows()
        rows[0]["checked_by"] = "reader"
        news = {"web_1": NEWS}
        self.assertEqual(build_tasks(rows, news)[0][0].annotation.status, "labeled")
        rows[1].update(labeled_by="reader", checked_by="reader")
        self.assertEqual(build_tasks(rows, news)[0][0].annotation.status, "labeled")
        rows[1]["checked_by"] = "other_reader"
        self.assertEqual(build_tasks(rows, news)[0][0].annotation.status, "checked")

    def test_split_is_stable_per_event(self):
        self.assertEqual({split_for("cbr_oct") for _ in range(3)}, {split_for("cbr_oct")})


class MigrateTests(unittest.TestCase):
    def test_dead_evidence_excludes_task(self):
        corpus = [{"doc_id": "d1", "url": "https://rosstat.gov.ru/x", "publisher": "Росстат",
                   "sentences": [{"sentence_id": 0, "text": "Цены выросли на 0,11%."}]}]
        claims = [{"id": "claim_001", "claim": "Цены выросли на 0,11%.", "label": "SUPPORTS", "kind": "fact",
                   "evidence": [{"doc_id": "d1", "sentence_id": 0}], "event_group": "cpi", "split": "dev",
                   "annotator": "A0", "origin_detail": "extracted", "news_id": None}]
        alive, = migrate(claims, corpus, [], {})
        dead, = migrate(claims, corpus, [], {"https://rosstat.gov.ru/x": "не существует"})
        self.assertEqual(alive.annotation.status, "labeled")
        self.assertEqual(dead.annotation.status, "excluded")
        self.assertEqual(dataset_summary([alive, dead])["excluded_tasks"], 1)


class LinkTests(unittest.TestCase):
    def check(self, url, handler):
        async def go():
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler), follow_redirects=True) as http:
                return await check_one(http, url)
        return asyncio.run(go())

    def test_http_error_soft_404_and_site_root(self):
        self.assertEqual(self.check("https://a.ru/x", lambda r: httpx.Response(404))["verdict"], "dead")
        for status in (403, 429, 503):
            self.assertEqual(self.check("https://a.ru/x", lambda r: httpx.Response(status))["verdict"], "unreachable")
        page = httpx.Response(200, headers={"content-type": "text/html"}, text="<h1>Страница не найдена</h1>")
        self.assertEqual(self.check("https://a.ru/x", lambda r: page)["verdict"], "dead")
        self.assertEqual(self.check("https://www.who.int/", lambda r: httpx.Response(200))["verdict"],
                         "not_a_document")
        ok = httpx.Response(200, headers={"content-type": "text/html"}, text="<p>Решение Банка России</p>")
        self.assertEqual(self.check("https://a.ru/x", lambda r: ok)["verdict"], "ok")


class ScoreTests(unittest.TestCase):
    def card(self, verdict, url=CBR, span=(0, 51)):
        return {"span": list(span), "kind": "fact", "verdict": verdict, "status": "completed",
                "evidence": [{"url": url, "stance": verdict, "direct": True, "covers_conditions": True}]}

    def test_correct_verdict_with_gold_link(self):
        rows, extra = score_task(task(), {"cards": [self.card("supports", CBR.replace("www.", ""))]})
        metrics = summarize(rows, extra)
        self.assertEqual(metrics["verdict_accuracy"], 1.0)
        self.assertEqual(metrics["supporting_links_gold_url_share"], 1.0)

    def test_wrong_verdict_missing_card_and_extra_card(self):
        rows, extra = score_task(task(), {"cards": [self.card("refutes", "https://ria.ru/b", span=(52, 71))]})
        metrics = summarize(rows, extra)
        self.assertEqual(metrics["verdict_accuracy"], 0.0)
        self.assertEqual(metrics["incomplete_or_missing"], 1)
        self.assertEqual(metrics["extra_cards"], 1)
        rows, extra = score_task(task(), {"cards": [self.card("refutes", "https://ria.ru/b")]})
        self.assertEqual(summarize(rows, extra)["false_decisive"], 1)

    def test_url_normalization(self):
        self.assertEqual(norm_url("https://www.tass.ru/a/"), norm_url("http://tass.ru/a"))


if __name__ == "__main__":
    unittest.main()
