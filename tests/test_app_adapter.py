import asyncio
import json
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
            ({"verdict": "supports"}, "Подтверждается", False),
            ({"verdict": "refutes"}, "Опровергается", True),
            ({"kind": "opinion"}, "Мнение — не проверялось", False),
            ({"kind": "unverifiable"}, "Непроверяемая фраза", False),
            ({"verdict": "insufficient_data", "gap": "conflicting_evidence"},
             "Недостаточно данных: источники расходятся", True),
            ({"verdict": "insufficient_data", "gap": "missing_direct_evidence"},
             "Недостаточно данных: нет цитаты, покрывающей все условия тезиса", True),
            ({"verdict": "insufficient_data", "gap": "no_readable_candidates"},
             "Недостаточно данных: новых материалов не нашлось, подходящих цитат нет", True),
            ({"status": "incomplete", "gap": "pages_unavailable"},
             "Не удалось прочитать найденные страницы", True),
            ({"status": "incomplete", "gap": "incomplete_search"}, "Поиск выполнен не полностью", True),
            ({"status": "incomplete", "gap": "claim_quote_mismatch", "kind": "opinion"},
             "Агент не смог сопоставить тезис с текстом", True),
            ({"status": "incomplete", "gap": "unknown"}, "Техническая ошибка", True),
            ({}, "Неизвестный результат", False),
        ]
        for card, label, expanded in cases:
            with self.subTest(card=card):
                self.assertEqual(adapter.card_label(card), label)
                self.assertEqual(adapter.expanded(card), expanded)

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
        text = "😀 <i>&"
        card = {"span": [2, 5], "quote": "<i>"}
        self.assertIn("😀 <mark>&lt;i&gt;</mark>&amp;", adapter.highlighted_news(text, card))
        for bad in ({"quote": "zzz"}, {"span": [-1, 5]}, {"span": None}, {"gap": "claim_quote_mismatch"}):
            self.assertNotIn("<mark>", adapter.highlighted_news(text, card | bad))
        label = r"\*_[]$#`!<>"
        self.assertEqual(adapter.escape_label(label), "".join("\\" + char for char in label))
        self.assertEqual(adapter.source_url(URL), URL)
        for url in ("javascript:void(1)", "data:text/html,test", "//cbr.ru/", "https://[", "https:", None):
            self.assertIsNone(adapter.source_url(url))

    def test_saved_examples(self):
        def read(name):
            path = Path(__file__).resolve().parents[1] / "app" / "examples" / f"{name}.json"
            return json.loads(path.read_text(encoding="utf-8"))

        example = read("H09")
        card = example["output"]["cards"][1]
        self.assertEqual(card["span"], [53, 93])
        self.assertEqual(example["input_text"][53:93], card["quote"])
        self.assertIn(f'<mark>{card["quote"]}</mark>', adapter.highlighted_news(example["input_text"], card))
        self.assertIn("9,52%", card["evidence"][0]["quote"])
        card = read("H02")["output"]["cards"][0]
        self.assertEqual([(e["stance"], e["covers_conditions"]) for e in card["evidence"]], [("refutes", False)] * 2)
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
