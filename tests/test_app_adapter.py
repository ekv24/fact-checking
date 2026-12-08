import asyncio
from html.parser import HTMLParser
import json
import random
import re
import time
from pathlib import Path
import unittest
from unittest.mock import AsyncMock, patch

from app import adapter
from fact_agent.contracts import Candidate
from fact_agent.llm import StageError
from test_agent import Model, NEWS, URL, branch


class AdapterTests(unittest.TestCase):
    def test_completed_claim_counts(self):
        for count, noun in [(1, "тезис"), (2, "тезиса"), (5, "тезисов"), (11, "тезисов"), (21, "тезис")]:
            with self.subTest(count=count):
                report = {"status": "completed", "cards": [{"kind": "fact"}] * count}
                self.assertEqual(adapter.report_label(report), f"Проверка завершена: {count} {noun}, из них фактов: {count}")

    def test_document_states(self):
        cases = [
            ({"status": "completed", "cards": []}, "В тексте не найдено проверяемых тезисов"),
            ({"status": "partial", "cards": [{"kind": "opinion", "status": "completed"},
                                             {"kind": "fact", "status": "completed"},
                                             {"kind": "fact", "status": "incomplete"}]},
             "Проверено частично: готово 1 из 2 фактов"),
            ({"status": "completed", "cards": [{"kind": "opinion"}]},
             "Фактов для проверки нет: 1 тезис — мнение или непроверяемая фраза"),
            ({"status": "completed", "cards": [{"kind": "unverifiable"}] * 3},
             "Фактов для проверки нет: 3 тезиса — мнения и непроверяемые фразы"),
            ({"status": "completed", "cards": [{"kind": "opinion"}, {"kind": "fact"}]},
             "Проверка завершена: 2 тезиса, из них фактов: 1"),
            ({"status": "incomplete", "reason": "neuraldeep_not_configured"},
             "Не удалось начать: сервис модели не настроен"),
            ({"status": "incomplete", "reason": "neuraldeep_http_403"},
             "Сервис модели не ответил, проверка не выполнена"),
            ({"status": "incomplete", "cards": [{}]}, "Проверка не завершена"),
            ({"status": "invalid_input"}, "Агент не принял текст новости"),
            ({"status": "no_response"}, "Не удалось получить результат"),
            ({"status": "future_code"}, "Не удалось получить результат"),
            ({}, "Не удалось получить результат"),
        ]
        for report, label in cases:
            with self.subTest(report=report):
                self.assertEqual(adapter.report_label(report, "x\r\ny"), label)

    def test_card_states_and_expanders(self):
        cases = [
            ({"verdict": "supports"}, "supports", "Подтверждается", False),
            ({"verdict": "refutes"}, "refutes", "Опровергается", True),
            ({"kind": "opinion"}, "unchecked", "Мнение — не проверялось", False),
            ({"kind": "unverifiable"}, "unchecked", "Непроверяемая фраза", False),
            ({"verdict": "insufficient_data"}, "insufficient_data", "Не хватило данных", True),
            ({"status": "incomplete", "kind": "opinion"}, "incomplete", "Проверка прервалась", True),
            ({"status": "incomplete", "verdict": "supports", "gap": "future_gap"},
             "incomplete", "Проверка прервалась", True),
            ({}, "unknown", "Неизвестный результат", False),
        ]
        for card, category, label, expanded in cases:
            with self.subTest(card=card):
                self.assertEqual(adapter.card_category(card), category)
                self.assertEqual(adapter.card_label(card), label)
                self.assertEqual(adapter.expanded(card), expanded)
                with_refutes = card | {"evidence": [{"stance": "context"}, {"stance": "refutes"}]}
                suffix = ", но есть цитата против" if category in ("incomplete", "insufficient_data") else ""
                self.assertEqual(adapter.card_label(with_refutes), label + suffix)
                self.assertEqual(adapter.card_category(with_refutes), "counterevidence" if suffix else category)

    def test_reasons(self):
        for gap, reason in adapter.INSUFFICIENT.items():
            self.assertEqual(adapter.card_reason({"verdict": "insufficient_data", "gap": gap}), reason)
        for gap, reason in adapter.INCOMPLETE.items():
            self.assertEqual(adapter.card_reason({"status": "incomplete", "gap": gap}), reason)
        self.assertEqual(adapter.card_reason({"status": "incomplete", "gap": "new_code"}),
                         "техническая ошибка")

    def test_report_summary_order_and_inflection(self):
        cards = ([{"kind": "opinion"}] * 11 + [{"status": "incomplete"}] * 2
                 + [{"verdict": "insufficient_data"}] + [{"verdict": "refutes"}] * 5
                 + [{"kind": "unverifiable"}] * 21 + [{"verdict": "supports"}])
        cards += [{"verdict": "insufficient_data", "evidence": [{"stance": "refutes"}]}]
        self.assertEqual(adapter.report_summary({"cards": cards}),
                         "Итог: 5 опровергаются · 1 с цитатой против · 1 подтверждается · "
                         "1 не хватило данных · 2 проверки прервались · 32 не проверялось")
        cards.append({"status": "incomplete", "evidence": [{"stance": "refutes"}]})
        self.assertEqual(adapter.report_summary({"cards": cards}),
                         "Итог: 5 опровергаются · 2 с цитатой против · 1 подтверждается · "
                         "1 не хватило данных · 2 проверки прервались · 32 не проверялось · из них прервано: 3")
        for count in (1, 2, 14, 22, 111):
            self.assertEqual(adapter.report_summary({"cards": [{"kind": "opinion"}] * count}),
                             f"Итог: {count} не проверялось")
        for status in ("completed", "partial", "incomplete", "no_response", "invalid_input"):
            report = {"status": status, "cards": []}
            self.assertEqual(adapter.report_summary(report), adapter.report_label(report))

    def test_best_evidence(self):
        context = {"stance": "context"}
        pro = {"stance": "supports"}
        con = {"stance": "refutes"}
        for verdict, evidence, expected in [
            ("supports", [context, con, pro, pro.copy()], pro),
            ("refutes", [context, pro, con, con.copy()], con),
            ("insufficient_data", [context, pro, con], con),
            (None, [context, pro], pro),
            ("refutes", [context, context.copy()], context),
            (None, [], None),
        ]:
            with self.subTest(verdict=verdict, evidence=evidence):
                self.assertIs(adapter.best_evidence({"verdict": verdict, "evidence": evidence}), expected)

    def test_best_quote_matches_side_before_quality_and_preserves_ties(self):
        for side in ("supports", "refutes"):
            weak = {"stance": side, "direct": True, "covers_conditions": False}
            strong = weak | {"covers_conditions": True}
            other = strong | {"stance": "supports" if side == "refutes" else "refutes"}
            for evidence, best in (([other, weak, strong, strong.copy()], strong),
                                   ([other, weak, weak.copy()], weak)):
                self.assertIs(adapter.best_evidence({"verdict": side, "evidence": evidence}), best)

    def test_interruption_reason_uses_only_search_steps(self):
        card = {"status": "incomplete", "gap": "incomplete_search"}
        for operation, status, expected in [
            ("read", "http_401", "поиск выполнен не полностью"),
            ("search", "http_401", "поиск не принял ключ доступа — повтор не поможет, сообщите тому, кто запустил сервис."),
            ("search", "http_403", "поиск не принял ключ доступа — повтор не поможет, сообщите тому, кто запустил сервис."),
            ("search", "http_429", "поиск временно ограничил запросы — повторите через несколько минут."),
        ]:
            trace = [{"steps": []}, {"steps": [{"status": status, "operation": operation}]}]
            self.assertEqual(adapter.card_reason(card | {"trace": trace}), expected)
        self.assertEqual(adapter.card_reason(card), "поиск выполнен не полностью")
        self.assertEqual(adapter.card_reason({"verdict": "insufficient_data", "gap": "unexpected"}),
                         "техническая ошибка")

    def test_search_steps(self):
        for code, label in [("empty", "Ничего не найдено"), ("filtered", "Результаты вне списка разрешённых сайтов"),
                            ("http_403", "Страница не открылась"), ("read_error", "Страница не открылась"),
                            ("future_code", "future_code"), (None, "Исход неизвестен")]:
            self.assertEqual(adapter.step_label({"operation": "read", "status": code}), label)
        self.assertEqual(adapter.step_label({"operation": "search", "status": "http_401"}), "Ошибка поиска (HTTP 401)")

    def test_normalization_repairs_types_and_preserves_original_json(self):
        raw = {"status": 401, "cards": [None, {"quote": None, "text": [], "evidence": "bad",
               "trace": [None, {"plan": None, "steps": ["bad", {"status": 503}]}]}]}
        report = adapter.normalize_report(raw)
        self.assertEqual(report["status"], "401")
        self.assertEqual(len(report["cards"]), 1)
        card = report["cards"][0]
        self.assertEqual((card["quote"], card["text"], card["evidence"]), ("", "", []))
        self.assertEqual(card["trace"][0]["steps"], [{"status": "503"}])
        self.assertEqual(card["trace"][0]["plan"], {})
        self.assertIsNone(raw["cards"][1]["quote"])
        for bad in (None, {}, "bad", 1):
            self.assertEqual(adapter.normalize_report({"cards": bad})["cards"], [])

    def test_moscow_report_time(self):
        self.assertEqual(adapter.check_time("2026-12-08T18:41:15+00:00"), "08.12.2026 21:41 МСК")
        self.assertEqual(adapter.check_time("bad"), "—")

    def test_highlight_and_escaping(self):
        text = "😀 <script> один два! <script>"
        cards = [
            {"span": [11, 15], "quote": "один", "verdict": "refutes"},
            {"span": [2, 10], "quote": "<script>", "verdict": "supports"},
            {"span": [10, 15], "quote": " один"},
            {"span": [15, 19], "quote": " два", "kind": "opinion"},
        ]
        html = adapter.highlighted_news(text, cards)
        self.assertNotIn("<script>", html)
        self.assertEqual(html.count("&lt;script&gt;"), 2)
        self.assertEqual(html.count("<mark "), 3)
        self.assertIn("&lt;script&gt;<sup>[2]</sup></mark> ", html)
        self.assertIn("один<sup>[1]</sup></mark><mark ", html)
        self.assertIn(" два<sup>[4]</sup></mark>! &lt;script&gt;", html)
        self.assertNotIn("[3]", html)
        for bad in ({"quote": "zzz"}, {"span": [-1, 5]}, {"span": [2, 200]}, {"span": [True, 10]},
                    {"span": None}, {"gap": "claim_quote_mismatch"}):
            self.assertNotIn("<mark ", adapter.highlighted_news(text, [cards[1] | bad]))
        label = r"\*_[]$#`!<>"
        self.assertEqual(adapter.escape_label(label), "".join("\\" + char for char in label))
        self.assertEqual(adapter.source_url(URL), URL)
        for url in ("javascript:void(1)", "data:text/html,test", "//cbr.ru/", "https://[", "https:", None):
            self.assertIsNone(adapter.source_url(url))

    def test_highlight_colors_and_interrupted_markers(self):
        cards = [{"verdict": "refutes"}, {"verdict": "insufficient_data", "evidence": [{"stance": "refutes"}]},
                 {"verdict": "supports"}, {"verdict": "insufficient_data"}, {"status": "incomplete"},
                 {"kind": "opinion"}, {"kind": "unverifiable"}, {"status": "incomplete", "evidence": [{"stance": "refutes"}]}]
        marks = []
        for card in cards:
            html = adapter.highlighted_news("x", [card | {"span": [0, 1], "quote": "x"}])
            self.assertEqual("border: 1px dashed" in html, card.get("status") == "incomplete")
            marks.append(re.search(r"background-color: (rgba\([^)]+\))", html)[1])
            self.assertIn("[1 ⚠]" if card.get("status") == "incomplete" else "[1]", html)
        self.assertEqual(len(set(marks[:6])), 6)
        self.assertEqual(marks[5], marks[6])
        self.assertEqual(marks[1], marks[7])

    def test_highlight_roundtrip_with_arbitrary_text_and_spans(self):
        class NewsParser(HTMLParser):
            def __init__(self):
                super().__init__()
                self.tags = []
                self.body = []

            def handle_starttag(self, tag, attrs):
                self.tags.append((tag, tuple(name for name, _ in attrs)))

            def handle_data(self, data):
                self.body.append(data)

        rnd = random.Random(4)
        allowed = {("div", ("style",)), ("mark", ("style",)), ("sup", ())}
        for _ in range(3000):
            news = "".join(rnd.choices(['<script>', 'onerror=', '&', '<', '>', '"', "'", 'я', '😀', ' ', '\n'],
                                       k=rnd.randrange(31)))
            cards = []
            for _ in range(rnd.randrange(6)):
                a = rnd.randint(0, len(news))
                b = rnd.randint(a, len(news))
                span = rnd.choice([[a, b], (a, b), None, ["0", 1], [True, 1], [0, 10**9]])
                cards.append({"span": span, "quote": news[a:b], "status": rnd.choice(["completed", "incomplete"])})
            parser = NewsParser()
            parser.feed(adapter.highlighted_news(news, cards))
            self.assertTrue(set(parser.tags) <= allowed)
            self.assertEqual(re.sub(r"\[\d+(?: ⚠)?\]", "", "".join(parser.body)), news)

    def test_saved_examples(self):
        def read(name):
            path = Path(__file__).resolve().parents[1] / "app" / "examples" / f"{name}.json"
            return json.loads(path.read_text(encoding="utf-8"))

        example = read("H09")
        card = example["output"]["cards"][1]
        self.assertEqual(card["span"], [53, 93])
        self.assertEqual(example["input_text"][53:93], card["quote"])
        self.assertIn(f'{card["quote"]}<sup>[2]</sup></mark>',
                      adapter.highlighted_news(example["input_text"], example["output"]["cards"]))
        self.assertIn("9,52%", card["evidence"][0]["quote"])
        self.assertEqual(adapter.card_category(card), "counterevidence")
        card = read("H02")["output"]["cards"][0]
        self.assertEqual([(e["stance"], e["covers_conditions"]) for e in card["evidence"]],
                         [("context", False), ("refutes", False)])
        self.assertEqual(adapter.card_label(read("D09")["output"]["cards"][1]), "Мнение — не проверялось")

    def test_input_and_password(self):
        self.assertEqual(adapter.normalize("a\rb\r\nc"), "a\nb\nc")
        self.assertIsNone(adapter.validate(adapter.normalize("😀" * 15999 + "\r\n")))
        self.assertIn("16001", adapter.validate("😀" * 16001))
        self.assertIsNotNone(adapter.validate(" \t\n"))
        self.assertTrue(adapter.credentials_match("Егор", "ёж", "Егор", "ёж"))
        self.assertFalse(adapter.credentials_match("Егор", "еж", "Егор", "ёж"))
        self.assertFalse(adapter.credentials_match("", "", "", ""))


class RunTests(unittest.IsolatedAsyncioTestCase):
    async def test_real_pipeline_fake_clients(self):
        doc = Candidate(id=URL, source_id="cbr.ru", url=URL, text=NEWS)
        result = await adapter.run_check(NEWS, None, llm=Model(), web=branch([doc], "ok"))
        self.assertEqual(result["cards"][0]["verdict"], "supports")

    async def test_failures(self):
        for error, status, reason in [(StageError("neuraldeep_invalid_output"), "incomplete", "neuraldeep_invalid_output"),
                                      (RuntimeError("private"), "no_response", "unexpected_error")]:
            model = AsyncMock()
            model.ask.side_effect = error
            result = await adapter.run_check(NEWS, None, llm=model, web=branch())
            self.assertEqual((result["status"], result["reason"]), (status, reason))
            self.assertNotIn("private", str(result))

    async def test_blocking_runner_that_overruns_deadline(self):
        async def blocking(*args, **kwargs):
            time.sleep(0.02)
            return {"status": "completed", "cards": []}

        with patch.object(adapter, "TIMEOUT", 0.005):
            result = await adapter.run_check(NEWS, None, llm=None, web=None, runner=blocking)
        self.assertEqual(result["reason"], "timeout")

    async def test_timeout_and_validation_before_runner(self):
        async def slow(*args, **kwargs):
            await asyncio.sleep(10)

        with patch.object(adapter, "TIMEOUT", 0.001):
            result = await adapter.run_check(NEWS, None, llm=None, web=None, runner=slow)
        self.assertEqual((result["reason"], result["cards"]), ("timeout", []))
        runner = AsyncMock()
        for text in (" \r\n", "я" * 16001):
            result = await adapter.run_check(text, None, llm=None, web=None, runner=runner)
            self.assertEqual(result["status"], "invalid_input")
        runner.assert_not_awaited()
        await adapter.run_check("а\r\nб", "2026-01-16", llm=None, web=None, runner=runner)
        runner.assert_awaited_once_with("а\nб", None, None, telegram=None, published_at="2026-01-16")
