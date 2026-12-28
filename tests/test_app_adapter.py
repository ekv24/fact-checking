import asyncio
import json
import re
import time
from pathlib import Path
import unittest
from unittest.mock import AsyncMock, patch

from app import adapter, scheme
from fact_agent.contracts import Candidate
from fact_agent.llm import StageError
from test_agent import Model, NEWS, URL, branch


class AdapterTests(unittest.TestCase):
    def test_document_states(self):
        cases = [
            ({"status": "completed", "cards": []}, "В тексте не найдено проверяемых тезисов"),
            ({"status": "partial", "cards": [{"kind": "opinion", "status": "completed"},
                                             {"kind": "fact", "status": "completed"},
                                             {"kind": "fact", "status": "incomplete"}]},
             "Проверено частично, готово фактов: 1 из 2"),
            ({"status": "completed", "cards": [{"kind": "opinion"}]},
             "Фактов для проверки нет. Мнений и непроверяемых фраз: 1"),
            ({"status": "completed", "cards": [{"kind": "unverifiable"}] * 3},
             "Фактов для проверки нет. Мнений и непроверяемых фраз: 3"),
            ({"status": "completed", "cards": [{"kind": "opinion"}, {"kind": "fact"}]},
             "Тезисов: 2. Фактов: 1"),
            ({"status": "incomplete", "reason": "neuraldeep_not_configured"},
             "Не удалось начать: сервис модели не настроен"),
            ({"status": "incomplete", "reason": "neuraldeep_http_403"},
             "Сервис модели не ответил, проверка не выполнена"),
            ({"status": "incomplete", "cards": [{}]}, "Проверка прервалась"),
            ({"status": "invalid_input"}, "Агент не принял текст новости"),
            ({"status": "no_response"}, "Не удалось получить результат"),
            ({"status": "future_code"}, "Не удалось получить результат"),
            ({}, "Не удалось получить результат"),
        ]
        for report, label in cases:
            with self.subTest(report=report):
                self.assertEqual(adapter.report_label(report, "x\r\ny"), label)

    def test_card_states(self):
        cases = [
            ({"verdict": "supports"}, "supports", "Подтверждается"),
            ({"verdict": "refutes"}, "refutes", "Опровергается"),
            ({"kind": "opinion"}, "unchecked", "Мнение автора"),
            ({"kind": "unverifiable"}, "unchecked", "Непроверяемая фраза"),
            ({"verdict": "insufficient_data"}, "insufficient_data", "Не хватило данных"),
            ({"status": "incomplete", "kind": "opinion"}, "incomplete", "Проверка прервалась"),
            ({"status": "incomplete", "verdict": "supports", "gap": "future_gap"},
             "incomplete", "Проверка прервалась"),
            ({}, "unknown", "Неизвестный результат"),
        ]
        for card, category, label in cases:
            with self.subTest(card=card):
                self.assertEqual(adapter.card_category(card), category)
                self.assertEqual(adapter.card_label(card), label)
                with_refutes = card | {"evidence": [{"stance": "context"}, {"stance": "refutes"}]}
                against = {"incomplete": "Проверка прервалась, но есть цитата против",
                           "insufficient_data": "Есть цитата против"}.get(category)
                self.assertEqual(adapter.card_label(with_refutes), against or label)
                self.assertEqual(adapter.card_category(with_refutes), "counterevidence" if against else category)

    def test_reasons(self):
        for gap, reason in adapter.INSUFFICIENT.items():
            self.assertEqual(adapter.card_reason({"verdict": "insufficient_data", "gap": gap}), reason)
        for gap, reason in adapter.INCOMPLETE.items():
            self.assertEqual(adapter.card_reason({"status": "incomplete", "gap": gap}), reason)
        self.assertEqual(adapter.card_reason({"status": "incomplete", "gap": "new_code"}),
                         "техническая ошибка")

    def test_search_failure_does_not_replace_agent_gap(self):
        card = {"status": "incomplete", "gap": "neuraldeep_http_500",
                "trace": [{"steps": [{"operation": "search", "status": "http_429"},
                                     {"operation": "search", "status": "ok"}]}]}
        self.assertEqual(adapter.card_reason(card), "техническая ошибка")
        self.assertEqual(adapter.card_reason(card | {"gap": "pages_unavailable"}), adapter.INCOMPLETE["pages_unavailable"])

    def test_summary_line(self):
        def summary(cards):
            return re.sub(r"<[^>]+>", "", adapter.summary_line(cards).replace("</span>", "|")).strip("|").replace("|", " · ")

        cards = ([{"kind": "opinion"}] * 11 + [{"status": "incomplete"}] * 2
                 + [{"verdict": "insufficient_data"}] + [{"verdict": "refutes"}] * 5
                 + [{"kind": "unverifiable"}] * 21 + [{"verdict": "supports"}])
        cards += [{"verdict": "insufficient_data", "evidence": [{"stance": "refutes"}]}]
        self.assertEqual(summary(cards),
                         "Опровергается: 5 · Есть цитата против: 1 · Подтверждается: 1 · "
                         "Не хватило данных: 1 · Проверка прервалась: 2 · Не проверялось: 32")
        cards.append({"status": "incomplete", "evidence": [{"stance": "refutes"}]})
        self.assertEqual(summary(cards),
                         "Опровергается: 5 · Есть цитата против: 2 · Подтверждается: 1 · "
                         "Не хватило данных: 1 · Проверка прервалась: 2 · Не проверялось: 32 · Всего прервано: 3")
        self.assertIn("1px dashed", adapter.summary_line([{"status": "incomplete"}]))

    def test_plain_comment_keeps_meaning(self):
        for value, expected in [
            ("Источник пишет о ставке. Но слот даты не покрыт.", "Источник пишет о ставке. Но условие даты не покрыт."),
            ("Азотная кислота опасна.", "Азотная кислота опасна."),
            ("В документе D2 суммы нет. Витамин D3 ни при чём.", "В документе 2 суммы нет. Витамин D3 ни при чём."),
            ("Суммы нет. Поскольку сумма не названа, статус — context.", "Суммы нет."),
            ("Сумма совпала. " + "а" * 270 + " либо тезис неточен (им", "Сумма совпала. " + "а" * 270 + " либо тезис неточен…"),
            (None, ""),
        ]:
            self.assertEqual(adapter.plain_comment(value), expected)

    def test_deciding_sites_and_quote_count(self):
        def card(*urls):
            return {"verdict": "supports", "evidence": [{"stance": "supports", "url": url} for url in urls]}

        self.assertEqual(scheme.deciding_sites(card("https://www.rbc.ru/1", "https://rbc.ru/2")), ["rbc.ru"])
        two = card("https://ria.ru/1", "https://rbc.ru/2")
        self.assertEqual(scheme.deciding_sites(two), ["ria.ru", "rbc.ru"])
        two["evidence"][1]["covers_conditions"] = False
        self.assertEqual(scheme.deciding_sites(two), ["ria.ru"])
        self.assertEqual(scheme.deciding_sites({"verdict": "supports", "evidence": None}), [])
        self.assertEqual([scheme.counted(n, "цитата", "цитаты", "цитат") for n in (1, 2, 5, 11, 21)],
                         ["1 цитата", "2 цитаты", "5 цитат", "11 цитат", "21 цитата"])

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

        def reason(operation, status):
            trace = [{"steps": []}, {"steps": [{"status": status, "operation": operation}]}]
            return adapter.card_reason(card | {"trace": trace})

        self.assertEqual(reason("read", "http_401"), adapter.INCOMPLETE["incomplete_search"])
        self.assertIn("ключ доступа", reason("search", "http_401"))
        self.assertEqual(reason("search", "http_403"), reason("search", "http_401"))
        self.assertIn("повторите через несколько минут", reason("search", "http_429"))
        self.assertEqual(adapter.card_reason(card), adapter.INCOMPLETE["incomplete_search"])
        self.assertEqual(adapter.card_reason({"verdict": "insufficient_data", "gap": "unexpected"}),
                         "техническая ошибка")

    def test_search_steps(self):
        for code, label in [("empty", "Ничего не найдено"), ("filtered", "Результаты вне списка разрешённых сайтов"),
                            ("http_403", "Страница не открылась"), ("read_error", "Страница не открылась"),
                            ("future_code", "future_code"), (None, "Исход неизвестен")]:
            self.assertEqual(adapter.step_label({"operation": "read", "status": code}), label)
        self.assertEqual(adapter.step_label({"operation": "search", "status": "http_401"}), "Ошибка поиска (HTTP 401)")

    def test_read_failure_reasons(self):
        for reason, marker in [("access_challenge", "проверку посетителя"),
                               ("tls_certificate_error", "сертификат"), ("read_timeout", "ожидания"),
                               ("untrusted", "Страница не открылась")]:
            step = dict(operation="read", status="read_error", reason=reason)
            self.assertIn(marker, adapter.step_label(step))

    def test_moscow_report_time(self):
        self.assertEqual(adapter.format_date("2026-12-08T18:41:15+00:00"), "08.12.2026 21:41 МСК")
        self.assertEqual(adapter.format_date("bad"), "—")

    def test_claim_scheme_explains_steps_and_escapes_text(self):
        page = "https://rbc.ru/<b>"
        shown = {"candidate_id": page, "url": page, "stance": "supports", "quote": "видна", "direct": True,
                 "covers_conditions": True}
        other = {"candidate_id": "https://ria.ru/2", "url": "https://ria.ru/2", "stance": "refutes",
                 "quote": "<script>", "covers_conditions": False}
        card = {"verdict": "supports", "evidence": [shown, other], "trace": [{"round": 1, "steps": [
            {"operation": "search", "query": "<i>запрос", "status": "ok", "returned": 5, "matched": [page],
             "hits": [{"url": page, "title": "<b>Заголовок"}]},
            {"operation": "search", "query": "site:www.tass.ru ставка", "status": "empty", "hits": None},
            {"operation": "search", "query": "второй", "status": "http_429"},
            {"operation": "read", "url": page, "status": "ok", "candidate_id": page},
            {"operation": "read", "url": "https://rbc.ru/no", "status": "ok", "candidate_id": "no"},
            {"operation": "read", "url": "https://tass.ru/1", "status": "read_error", "reason": "access_challenge"},
        ], "critic": [{"candidate_id": page, "decision": "keep"}, {"candidate_id": "no", "decision": "reject"}]}]}
        html = scheme.claim_scheme(card, [shown])
        for text in ("3 запроса → 1 ссылка с разрешённых сайтов → 2 страницы прочитаны → 1 по теме",
                     "ставка <em>на tass.ru</em>", "1 из 5",
                     "отказ, слишком часто", "&lt;b&gt;Заголовок", "цитата в карточке", "не подошла",
                     "цитата против, совпало не всё", "<q>&lt;script&gt;</q>", "сайт просит пройти проверку посетителя"):
            self.assertIn(text, html)
        self.assertNotIn("видна", html)
        for raw in ("<i>запрос", "<b>Заголовок", "<script>"):
            self.assertNotIn(raw, html)
        self.assertIn("0 запросов", scheme.claim_scheme({}, []))
        unsafe = scheme.claim_scheme({"evidence": [{"url": "javascript:alert(1)", "quote": "ц"}]}, [])
        self.assertNotIn("href", unsafe)

    def test_run_scheme_shows_basis_and_pages(self):
        def read(url, status="ok"):
            return {"operation": "read", "url": url, "candidate_id": url, "status": status}

        ria, rbc, tass = "https://ria.ru/1", "https://www.rbc.ru/1", "https://tass.ru/1"
        quote = {"stance": "supports", "direct": True, "covers_conditions": True, "url": ria, "candidate_id": ria}
        report = {"max_rounds": 3, "cards": [
            {"claim_id": "claim_1", "quote": "<b>", "verdict": "supports", "evidence": [quote],
             "trace": [{"steps": [{"operation": "search"}, read(ria), read(rbc), read(tass, "read_error")]}]},
            {"claim_id": "claim_2", "verdict": "insufficient_data",
             "evidence": [{"stance": "context", "covers_conditions": False, "url": rbc, "candidate_id": rbc}],
             "trace": [{"steps": [{"operation": "search"}, read(rbc)]}, {"steps": []}, {"steps": []}]},
            {"claim_id": "claim_3", "status": "incomplete", "trace": []},
            {"kind": "opinion", "trace": []}]}
        html = scheme.run_scheme(report)
        self.assertEqual(html.count('class="sv-row"'), 3)
        self.assertEqual([html.count(f'sv-page sv-p-{state}" title') for state in scheme.STATES], [1, 0, 0, 1, 1, 1])
        self.assertNotIn("цитата опровергает", html)
        for text in ("1 сайт</b><span>подтверждает", 'href="#fact-1"',
                     "Точной цитаты нет</b><span>1 страница по теме", "Проверка прервалась</b><span>вывода нет",
                     "Ни одной страницы не прочитано"):
            self.assertIn(text, html)
        self.assertNotIn("Искал", html)
        self.assertNotIn("₽", html)
        self.assertEqual(scheme.run_line(report), "Агент сделал 2 запроса, прочитал 2 страницы и нашёл 2 цитаты")
        report["usage"] = {"seconds": 99.3, "rub": 8.02, "claims": {"claim_1": {"model": 28, "search": 4, "read": 2, "rub": 1.77}}}
        self.assertIn("34 с · 1,8 ₽", scheme.run_scheme(report))
        self.assertTrue(scheme.run_line(report).endswith("(1 мин 39 с, около 8 ₽)"))
        self.assertEqual(scheme.run_scheme({"cards": []}) + scheme.run_line({}), "")

    def test_attempts_count_only_real_searches(self):
        search, empty = {"steps": [{"operation": "search"}]}, {"steps": []}
        for verdict, trace, expected in [
            ("insufficient_data", [search] * 3, "Искал 3 раза, больше попыток не положено</div>"),
            ("insufficient_data", [search, search, empty], "Искал 2 раза, новых запросов не придумал</div>"),
            ("supports", [search] * 3, "Искал 3 раза</div>"),
        ]:
            html = scheme.run_scheme({"max_rounds": 3, "cards": [{"verdict": verdict, "trace": trace}]})
            self.assertIn(expected, html)

    def test_quote_against_is_not_lost_in_the_scheme(self):
        url = "https://ria.ru/1"
        quote = {"url": url, "stance": "refutes", "covers_conditions": False}
        card = {"verdict": "insufficient_data", "gap": "missing_direct_evidence", "trace": [{"steps": [
            {"operation": "read", "url": url, "candidate_id": url, "status": "ok"}]}]}
        html = scheme.run_scheme({"cards": [card | {"evidence": [{"url": url, "stance": "context"}, quote]}]})
        self.assertIn("Есть цитата против</b><span>для вывода её не хватило", html)
        self.assertIn("sv-p-against", html)
        full = quote | {"stance": "supports", "covers_conditions": True, "direct": False}
        self.assertIn("Есть только пересказ", scheme.run_scheme({"cards": [card | {"evidence": [full]}]}))

    def test_unopened_links_are_listed_without_guessing(self):
        listed = "https://rbc.ru/1"
        hits = [{"url": url, "title": "<i>"} for url in (listed + "#top", "https://ngs.ru/1", "javascript:alert(1)")]
        card = {"verdict": "insufficient_data", "trace": [{"steps": [
            {"operation": "search", "status": "ok", "matched": [listed], "hits": hits}]}]}
        self.assertEqual(scheme.unopened(card), [("https://ngs.ru/1", "<i>")])
        self.assertIn("Ещё 1 ссылку не открывал", scheme.run_scheme({"cards": [card]}))
        html = scheme.claim_scheme(card, [])
        self.assertIn(">ngs.ru</a>", html)
        self.assertNotIn("<i>", html)
        self.assertNotIn("не открывал", scheme.run_scheme({"cards": [card | {"verdict": "supports"}]}))

    def test_reworded_claim_is_shown_only_when_it_differs(self):
        same = {"quote": "Ставку снизили до 14% в мае", "text": "Ставку снизили до 14% в мае 2026 года"}
        self.assertEqual(scheme.reworded(same), "")
        changed = {"quote": "Годом ранее этот показатель был ниже 6%.", "text": "В декабре 2024 года рост цен составил менее 6%."}
        self.assertEqual(scheme.reworded(changed), changed["text"])

    def test_highlight_and_escaping(self):
        text = "😀 <script> один два! <script>"
        cards = [
            {"span": [11, 15], "quote": "один", "verdict": "refutes"},
            {"span": [2, 10], "quote": "<script>", "verdict": "supports"},
            {"span": [10, 15], "quote": " один"},
            {"span": [15, 19], "quote": " два", "kind": "opinion"},
        ]
        html = adapter.news_highlights(text, cards)[0]
        self.assertNotIn("<script>", html)
        self.assertEqual(html.count("&lt;script&gt;"), 2)
        self.assertEqual(re.findall(r">(\d)</span></span></a>", html), ["2", "1", "4"])
        self.assertEqual(re.sub(r"<[^>]+>", "", html),
                         "😀 &lt;script&gt;&nbsp;2 один&nbsp;1 два&nbsp;4! &lt;script&gt;")
        for bad in ({"quote": "zzz"}, {"span": [2, 200]}, {"span": None}):
            self.assertNotIn("<mark ", adapter.news_highlights(text, [cards[1] | bad])[0])
        self.assertEqual(adapter.source_url(URL), URL)
        for url in ("javascript:void(1)", "data:text/html,test", "//cbr.ru/", "https://[", "https:", None):
            self.assertIsNone(adapter.source_url(url))

    def test_highlight_colors_and_interrupted_markers(self):
        cards = [{"verdict": "refutes"}, {"verdict": "insufficient_data", "evidence": [{"stance": "refutes"}]},
                 {"verdict": "supports"}, {"verdict": "insufficient_data"}, {"status": "incomplete"},
                 {"kind": "opinion"}, {"kind": "unverifiable"}, {"status": "incomplete", "evidence": [{"stance": "refutes"}]}]
        marks = []
        for card in cards:
            html = adapter.news_highlights("x", [card | {"span": [0, 1], "quote": "x"}])[0]
            self.assertEqual("outline: 1px dashed" in html, card.get("status") == "incomplete")
            marks.append(re.search(r"background-color: (#\w+)", html)[1])
        self.assertEqual(len(set(marks[:6])), 6)
        self.assertEqual(marks[5], marks[6])
        self.assertEqual(marks[1], marks[7])

    def test_saved_examples(self):
        folder = Path(__file__).resolve().parents[1] / "app" / "examples"
        for name in ("rate", "coin", "opinion"):
            with self.subTest(name=name):
                data = json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))
                report = data["output"]
                self.assertEqual(report["status"], "completed")
                self.assertNotIn("langfuse_trace_id", report)
                html, omitted = adapter.news_highlights(data["input_text"], report["cards"])
                self.assertFalse(omitted)
                for number, card in enumerate(report["cards"], 1):
                    self.assertIn(f'{card["quote"]}&nbsp;{number}', re.sub(r"<[^>]+>", "", html))
                    if card["kind"] == "opinion":
                        self.assertFalse(card["trace"])
                        self.assertIsNone(card["verdict"])
                        continue
                    best = adapter.best_evidence(card)
                    self.assertEqual(best["stance"], card["verdict"])
                    self.assertTrue(best["direct"] and best["covers_conditions"])
                    self.assertTrue(adapter.source_url(best["url"]))
                    self.assertTrue(scheme.path(card)["searches"])
                    for step in scheme.path(card)["reads"]:
                        self.assertNotIn("excerpt_text", step)

    def test_input_validation(self):
        self.assertEqual(adapter.normalize("a\rb\r\nc"), "a\nb\nc")
        self.assertIsNone(adapter.validate(adapter.normalize("😀" * 15999 + "\r\n")))
        self.assertIn("16 001", adapter.validate("😀" * 16001))
        self.assertIsNotNone(adapter.validate(" \t\n"))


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

    async def test_finished_report_is_kept_after_blocking_stage(self):
        async def blocking(*args, **kwargs):
            time.sleep(0.02)
            return {"status": "completed", "cards": []}

        with patch.object(adapter, "TIMEOUT", 0.005):
            result = await adapter.run_check(NEWS, None, llm=None, web=None, runner=blocking)
        self.assertEqual(result["status"], "completed")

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
