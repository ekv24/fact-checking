import copy
import json
import unittest

from fact_agent.heuristics import aggregate, diagnose
from fact_agent.settings import MAX_ROUNDS


def fact(quote="Предприятие открылось.", steps=(), evidence=(), **fields):
    return {"quote": quote, "kind": "fact", "status": "completed", "verdict": "insufficient_data",
            "trace": [{"round": 1, "steps": list(steps)}], "evidence": list(evidence), **fields}


def search(query="site:example.org открытие", status="empty", **fields):
    return {"branch": "yandex", "operation": "search", "query": query, "status": status, **fields}


def telegram(channel="example_news", status="empty", **fields):
    return {"branch": "telegram", "channel": channel, "status": status, "query": "открытие", **fields}


def evidence(url="https://example.org/a", **fields):
    return {"url": url, "quote": "Предприятие открылось.", "direct": True, "covers_conditions": True,
            "stance": "supports", **fields}


def codes(card):
    return {f["code"] for f in diagnose(card)["flags"]}


class SourceTests(unittest.TestCase):
    def test_scoped_empty_search_is_not_a_refutation(self):
        card = fact("На https://www.example.org/notice сообщили об открытии.", [search()])
        original = copy.deepcopy(card)
        diagnostic = diagnose(card)
        self.assertEqual(diagnostic["sources"], [{"source": "example.org", "branch": "yandex", "status": "empty"}])
        self.assertIn("не опровергает", diagnostic["flags"][0]["message"])
        self.assertEqual(card, original)
        self.assertEqual(set(diagnostic), {"level", "flags", "sources"})
        json.dumps(diagnostic)

    def test_similar_addresses_and_other_steps_do_not_prove_empty_search(self):
        target = "https://example.org/x"
        other = "https://example.org.other/x"
        for expected, steps in [
            ("not_queried", [search("example.org открытие")]),
            ("not_queried", [search("слово -site:example.org")]),
            ("not_queried", [search("site:example.org.other")]),
            ("not_queried", [search("site:sub.example.org")]),
            ("not_queried", [search("site:example.org | site:other.org")]),
            ("unknown", [search(status="filtered")]),
            ("other_hosts", [search(status="filtered", hits=[{"url": other}])]),
            ("unread", [search(status="filtered", hits=[{"url": target}])]),
            ("unread", [search("открытие", "ok", matched=[target]), search()]),
            ("error", [search(), search(status="http_403")]),
            ("error", [search(), {"branch": "yandex", "operation": "read", "url": target, "status": "read_error"}]),
            ("read", [search(), {"branch": "yandex", "operation": "read", "url": target, "status": "ok"}]),
            ("unread", [{"branch": "yandex", "operation": "read", "url": target, "candidate_id": other,
                         "status": "ok"}]),
        ]:
            with self.subTest(expected=expected, steps=steps):
                result = diagnose(fact("Сайт example.org", steps))
                self.assertEqual(result["sources"][0]["status"], expected)
                self.assertNotIn("source_empty", [f["code"] for f in result["flags"]])

    def test_explicit_alias_only_in_original_claim(self):
        card = fact("По данным Банка России и ТАСС.", [search("SITE:www.cbr.ru решение")])
        self.assertEqual([(s["source"], s["status"]) for s in diagnose(card)["sources"]],
                         [("cbr.ru", "empty"), ("tass.ru", "not_queried")])
        other = fact("Отдел ТАСС-сервис и ПРИТАСС, почта mail@tass.ru", text="РИА Новости", steps=[search()])
        self.assertEqual(diagnose(other)["sources"], [])

    def test_names_in_link_parameters_do_not_create_sources(self):
        card = fact("https://example.org/a?q=t.me/some_channel&source=tass.ru")
        self.assertEqual([s["source"] for s in diagnose(card)["sources"]], ["example.org"])

    def test_missing_trace_and_unexecuted_plan(self):
        card = fact("Сайт example.org", trace=[{"plan": {"yandex": [{"q": "site:example.org"}]}}])
        self.assertEqual(codes(card), {"source_not_queried"})
        del card["trace"]
        self.assertEqual(codes(card), {"source_unknown"})

    def test_telegram_requires_matching_channel_and_query(self):
        for expected, step in [
            ("empty", telegram("EXAMPLE_NEWS")),
            ("not_queried", telegram("example_news2")),
            ("not_queried", search("site:t.me/example_news")),
            ("error", telegram(status="policy_blocked")),
            ("error", telegram(status="rate_limited")),
            ("unknown", telegram(query="")),
            ("unread", telegram(status="ok", matched=["tg:42:1"])),
        ]:
            with self.subTest(step=step):
                card = fact("Опубликовано в t.me/s/example_news/1", [step])
                self.assertEqual(diagnose(card)["sources"],
                                 [{"branch": "telegram", "source": "@example_news", "status": expected}])
        self.assertEqual(diagnose(fact("Канал в Telegram", [telegram()]))["sources"], [])

    def test_telegram_matched_is_not_selected(self):
        card = fact("Канал @example_news", [telegram(status="ok", matched=["tg:42:1"])])
        critic = [{"candidate_id": "tg:24:1", "decision": "keep"}]
        card["trace"][0]["critic"] = critic
        self.assertIn("source_unread", codes(card))
        critic[0]["candidate_id"] = "tg:42:1"
        self.assertEqual(diagnose(card)["sources"][0]["status"], "read")


class ReviewTests(unittest.TestCase):
    def test_nonfacts_and_empty_reports(self):
        self.assertEqual(codes(fact("РИА Новости", kind="opinion", verdict=None)), set())
        self.assertEqual(aggregate([])["ranked"], [])

    def test_conflict_and_partial_refutation(self):
        support, against = evidence(), evidence("https://other.example/x", stance="refutes")
        card = fact(evidence=[support, against])
        self.assertEqual(codes(card), {"conflicting_evidence"})
        card["verdict"] = "supports"
        self.assertIn("inconsistent_verdict", codes(card))
        against["covers_conditions"] = False
        self.assertEqual(codes(card), {"partial_refutation", "one_source"})

    def test_inconsistent_evidence_and_interruption(self):
        self.assertIn("context_covers", codes(fact(evidence=[evidence(stance="context")])))
        self.assertIn("inconsistent_verdict", codes(fact(verdict="refutes")))
        self.assertIn("inconsistent_verdict", codes(fact(evidence=[evidence()])))
        self.assertIn("missing_provenance", codes(fact(evidence=[evidence(url="")], verdict="supports")))
        self.assertEqual(codes(fact(verdict=None, status="incomplete")), {"incomplete"})

    def test_repeated_quotes_and_distinct_publishers(self):
        quote = "Завод запустил производство новой серии станков в начале прошлого месяца."
        docs = [evidence("https://example.org/a", quote=quote), evidence("https://www.example.org/b", quote=quote)]
        card = fact(evidence=docs, verdict="supports")
        self.assertEqual(codes(card), {"same_publisher", "one_source"})
        card["evidence"].append(evidence("https://other.example/a", quote=quote.upper()))
        self.assertEqual(codes(card), {"same_publisher", "possible_reprint"})
        posts = [evidence(f"https://t.me/{name}/1") for name in ("agency_one", "agency_two")]
        self.assertEqual(codes(fact(evidence=posts, verdict="supports")), set())

    def test_only_executed_rounds_and_discarded_quotes(self):
        card = fact(trace=[{"round": MAX_ROUNDS, "steps": [], "discarded": [{"reason": "quote_mismatch"}]}])
        self.assertEqual(codes(card), {"quote_mismatch"})
        card["trace"][0]["steps"] = [search()]
        self.assertEqual(codes(card), {"quote_mismatch", "round_limit"})

    def test_read_budget_uses_accepted_urls_and_respects_later_reads(self):
        urls = [f"https://example.org/{i}" for i in range(5)]
        reads = [dict(branch="yandex", operation="read", status="ok", url=url) for url in urls]
        card = fact(steps=[search(status="ok", matched=urls), *reads[:3]])
        self.assertNotIn("read_limit", codes(card))
        card["trace"][0]["steps"].append(reads[3])
        self.assertIn("read_limit", codes(card))
        card["trace"].append({"round": 2, "steps": reads[4:]})
        self.assertNotIn("read_limit", codes(card))

    def test_aggregate_ranks_cards_and_deduplicates_codes(self):
        rows = [fact("ТАСС и РИА Новости", claim_id="a"), fact(), fact(verdict="supports", claim_id="b")]
        result = aggregate(rows)
        self.assertEqual((result["cards"], result["flagged"]), (3, 2))
        self.assertEqual(result["by_code"]["source_not_queried"], 1)
        self.assertEqual([r["index"] for r in result["ranked"]], [2, 0])
        self.assertEqual(result["by_level"]["none"], 1)
        json.dumps(result)
