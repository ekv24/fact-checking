from concurrent.futures import Future
from datetime import date, datetime
import json
import os
import re
from pathlib import Path
import tempfile
from threading import Event
import time
import unittest
from unittest.mock import AsyncMock, patch

import streamlit as st
from streamlit.testing.v1 import AppTest

from app import adapter, runtime
from test_app_runtime import reset_runtime


APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


def leaves(node):
    """Элементы внутри колонок и контейнеров, раскрывающийся блок целиком."""
    if node.type == "expander" or not hasattr(node, "children"):
        return [node]
    return [leaf for child in node.children.values() for leaf in leaves(child)]


class Card:
    def __init__(self, nodes):
        nodes = self.nodes = [leaf for node in nodes for leaf in leaves(node)]
        self.heading = nodes[0].proto.body
        expanders = {node.label: node for node in nodes if node.type == "expander"}
        self.details = next((node for label, node in expanders.items() if label.lower().endswith("ход поиска")), None)

    def scheme(self):
        return next(node.proto.body for node in self.details.get("html") if "sv-path" in node.proto.body)

    def values(self, kind):
        """Только видимое сразу, без раскрывающихся блоков."""
        return [node.proto.body if kind == "html" else node.value for node in self.nodes[1:] if node.type == kind]


class ScreenCase(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("dotenv.load_dotenv", return_value=False))
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, {
            "SVERKA_LOG_DIR": directory, "SVERKA_LOGIN": "читатель", "SVERKA_PASSWORD": "ёж",
            "NEURALDEEP_API_KEY": "", "YANDEX_API_KEY": "", "WEB_HOSTS": "example.test",
            "SVERKA_MAX_RUNS_PER_DAY": "100",
        }))
        reset_runtime(self)
        self.app = AppTest.from_file(str(APP)).run()

    def click(self, label):
        next(b for b in self.app.button if b.label == label).click().run()
        self.assertFalse(self.app.exception)

    def login(self):
        self.app.text_input(key="login").set_value("читатель")
        self.app.text_input(key="password").set_value("ёж")
        self.click("Войти")

    def open_example(self, title):
        self.login()
        self.click(title)

    def open_report(self, cards, *, status="completed", text="новость", hosts=()):
        if self.app.text_input:
            self.open_example("Ключевая ставка")
        state = self.app.session_state
        state.report = {"status": status, "cards": cards}
        state.example, state.report_text, state.params = None, text, {"hosts": list(hosts)}
        self.app.run()
        self.assertFalse(self.app.exception)
        self.assertFalse(self.app.error)

    def texts(self, element):
        return [item.value for item in element.text]

    def cards(self):
        """Карточка начинается с HTML-заголовка внутри собственного контейнера."""
        blocks = [leaves(block) for block in self.app.main.children.values() if block.type == "flex_container"]
        return [Card(nodes) for nodes in blocks
                if nodes and nodes[0].type == "html" and 'id="fact-' in nodes[0].proto.body]

    def summary(self):
        html = next(h.proto.body for h in self.app.get("html") if "flex-wrap" in h.proto.body)
        return re.sub(r"<[^>]+>", "", html.replace("</span>", "|")).strip("|").replace("|", " · ")


class ScreenTests(ScreenCase):
    def setUp(self):
        super().setUp()
        self.submit = self.enterContext(patch.object(runtime, "start_check"))

    def test_empty_named_source_is_a_review_hint(self):
        news = "На tass.ru сообщили об открытии школы."
        step = dict(branch="yandex", operation="search", query="site:tass.ru открытие школы",
                    status="empty", returned=0, matched=[], hits=[])
        card = dict(kind="fact", quote=news, text=news, span=[0,len(news)], status="completed",
                    gap="no_readable_candidates", verdict="insufficient_data", evidence=[],
                    trace=[dict(round=1, steps=[step])])
        self.open_report([card], text=news)
        self.assertTrue(any("Это не опровергает тезис" in t for t in self.cards()[0].values("caption")))
        self.assertFalse(any("tass.ru" in t.value for t in self.cards()[0].details.caption))
        self.assertIn("Не хватило данных", self.cards()[0].heading)
        self.submit.assert_not_called()

    def test_partial_counterevidence_visible_even_when_confirmed(self):
        news = "Ставку снизили в мае."
        url = "https://cbr.ru/1"
        support = dict(stance="supports", quote=news, direct=True, covers_conditions=True, url=url)
        against = dict(stance="refutes", quote="Ставку сохранили.", direct=True,
                       covers_conditions=False, url="https://cbr.ru/2")
        card = dict(kind="fact", quote=news, text=news, span=[0,len(news)], status="completed",
                    verdict="supports", evidence=[support,against], trace=[])
        self.open_report([card], text=news)
        self.assertTrue(any("Есть цитата против." in t for t in self.cards()[0].values("caption")))
        self.assertIn("Подтверждается", self.cards()[0].heading)
        self.submit.assert_not_called()

    def test_authentication(self):
        self.assertFalse(self.app.text_area)
        self.app.text_input(key="password").set_value("неверный")
        self.click("Войти")
        self.assertFalse(self.app.text_area)
        self.assertTrue(self.app.error)
        self.login()
        self.assertTrue(self.app.text_area)
        with patch.dict(os.environ, SVERKA_PASSWORD=""):
            self.app.run()
            self.assertEqual(self.app.info[0].value, "Вход не настроен")
            self.assertFalse(self.app.button)
        self.submit.assert_not_called()

    def test_examples_open_without_keys_and_keep_draft(self):
        self.login()
        self.app.text_area[0].set_value("Черновик").run()
        examples = [
            ("Ключевая ставка", "rate", "Опровергается: 1"),
            ("Памятная монета", "coin", "Подтверждается: 2"),
            ("Мнение автора", "opinion", "Не проверялось: 1"),
        ]
        for title, name, summary in examples:
            self.click(title)
            self.assertEqual(self.app.session_state.example, name)
            self.assertFalse(self.app.error)
            self.assertTrue(any(c.value.startswith("Сохранённый пример") for c in self.app.caption))
            self.assertEqual(self.summary(), summary)
            self.assertNotIn("Повторить (платно)", [b.label for b in self.app.button])
            about = self.app.expander[-1]
            self.assertFalse(about.proto.expanded)
            self.assertTrue(about.get("download_button"))
            self.app.button(key="edit_top").click().run()
            self.assertEqual(self.app.text_area[0].value, "Черновик")
        self.submit.assert_not_called()

    def test_example_with_refutation(self):
        self.open_example("Ключевая ставка")
        card, = self.cards()
        self.assertIn("<span>Опровергается</span>", card.heading)
        self.assertNotIn("Цитата против", card.values("caption"))
        self.assertIn("Что искал", card.scheme())
        self.assertIn("Что прочитал", card.scheme())
        self.assertTrue(self.app.get("link_button"))

    def test_partial_counterevidence_is_not_a_refutation(self):
        first = "Цены выросли."
        second = "Годом ранее рост был ниже 6%."
        text = f"{first} {second}"
        self.open_report([
            dict(kind="fact", quote=first, span=[0, len(first)], verdict="supports", evidence=[
                dict(stance="supports", quote="Цены выросли.", direct=True, covers_conditions=True,
                     url="https://cbr.ru/1"),
                dict(stance="supports", quote="Зафиксирован рост цен.", covers_conditions=True,
                     url="https://ria.ru/1")]),
            dict(kind="fact", quote=second, span=[len(first) + 1, len(text)], verdict="insufficient_data",
                 text="В декабре 2024 года цены увеличились менее чем на 6%.", gap="missing_direct_evidence",
                 evidence=[dict(stance="context", quote="Рост цен.", covers_conditions=False, url="https://ria.ru/2"),
                           dict(stance="refutes", quote="Годовая инфляция 9,52%.", covers_conditions=False,
                                url="https://cbr.ru/2")]),
        ], text=text)
        confirmed, partial = self.cards()
        self.assertEqual(self.summary(), "Есть цитата против: 1 · Подтверждается: 1")
        self.assertEqual(confirmed.values("text"), [])
        self.assertEqual(confirmed.values("caption"), [])
        self.assertIn("В декабре 2024 года", " ".join(self.texts(partial.details)))
        self.assertIn("Цитата против", partial.values("caption"))
        self.assertIn("Источник говорит другое, но условия совпали не полностью. Проверьте сами.", partial.values("text"))
        self.assertEqual(partial.details.label, "Ещё 1 цитата и ход поиска")
        self.assertIn("цитата по теме, совпало не всё", partial.scheme())

    def test_example_with_opinion(self):
        self.open_example("Мнение автора")
        opinion, = self.cards()
        self.assertIn("Мнение автора", opinion.heading)
        self.assertIsNone(opinion.details)
        self.assertEqual(opinion.values("text"), ["Мнения агент не проверяет."])
        self.assertFalse(self.app.get("link_button"))

    def test_missing_keys_and_empty_input(self):
        self.login()
        for missing in ("YANDEX_API_KEY", "NEURALDEEP_API_KEY"):
            with patch.dict(os.environ, NEURALDEEP_API_KEY="test", YANDEX_API_KEY="test"):
                os.environ[missing] = ""
                self.app.run()
                self.assertTrue(next(b for b in self.app.button if b.label == "Проверить").disabled)
                self.assertTrue(any(missing in t.value for t in self.app.info))
        with patch.dict(os.environ, NEURALDEEP_API_KEY="test", YANDEX_API_KEY="test"):
            self.app.run()
            self.click("Проверить")
            self.assertEqual(self.app.error[0].value, adapter.validate(""))
            self.app.text_area[0].set_value("я" * 16001).run()
            self.assertFalse(self.app.error)
            self.assertTrue(self.app.warning)
            self.click("Проверить")
            self.assertEqual(self.app.error[0].value, adapter.validate("я" * 16001))
            self.assertFalse(self.app.warning)
            self.assertEqual(len(self.app.text_area[0].value), 16001)
        self.submit.assert_not_called()

    def test_empty_host_registry_disables_paid_check(self):
        with patch.dict(os.environ, NEURALDEEP_API_KEY="test", YANDEX_API_KEY="test", WEB_HOSTS=" , , "):
            self.login()
            self.assertTrue(next(b for b in self.app.button if b.label == "Проверить").disabled)
            self.assertTrue(any("WEB_HOSTS" in t.value for t in self.app.info))
            self.click("Ключевая ставка")
            self.submit.assert_not_called()

    def test_partial_report_keeps_evidence(self):
        report = {"status": "partial", "cards": [
            {"kind": "opinion", "status": "completed"},
            {"kind": "fact", "status": "incomplete", "gap": "future_error", "evidence": [
                {"stance": "refutes", "quote": "<b>Цитата</b>", "url": "javascript:void(1)"}
            ]},
        ]}

        def finish(text, published_at):
            job = Future()
            job.set_result((report, {"hosts": ["example.test"]}))
            return runtime.RunningCheck(job, text, published_at, datetime.now(adapter.MOSCOW), time.monotonic())

        with patch.dict(os.environ, NEURALDEEP_API_KEY="test", YANDEX_API_KEY="test"):
            self.login()
            self.submit.side_effect = finish
            self.app.text_area[0].set_value("Новость")
            self.click("Проверить")
            self.assertEqual(self.summary(), "Есть цитата против: 1 · Не проверялось: 1 · Всего прервано: 1")
            self.assertEqual(self.app.warning[0].value, adapter.report_label(report))
            card = self.cards()[1]
            self.assertIn("Проверка прервалась, но есть цитата против", card.heading)
            self.assertEqual(len(card.values("warning")), 1)
            self.assertIn("Цитата против", card.values("caption"))
            self.assertIn("&lt;b&gt;Цитата&lt;/b&gt;", card.values("html")[0])
            self.assertFalse(self.app.get("link_button"))
            self.assertIn("Техническая ошибка. Вывода нет", card.values("warning")[0])
            self.assertIn("Проверить другой текст", [b.label for b in self.app.button])
            self.assertIn("Сайты поиска: example.test", [c.value for c in self.app.caption])

    def test_failed_check_and_paid_retry_with_same_text_and_date(self):
        failed, finished = Future(), Future()
        failed.set_exception(RuntimeError("private"))
        finished.set_result(({"status": "completed", "cards": []}, {}))
        jobs = iter([failed, finished])
        self.submit.side_effect = lambda text, published_at: runtime.RunningCheck(
            next(jobs), text, published_at, datetime.now(adapter.MOSCOW), time.monotonic())
        with patch.dict(os.environ, NEURALDEEP_API_KEY="test", YANDEX_API_KEY="test"):
            self.login()
            self.app.text_area[0].set_value("Новость")
            self.app.date_input[0].set_value(date(2026, 1, 16))
            self.click("Проверить")
            self.assertEqual(self.app.subheader[0].value, adapter.NO_RESULT)
            self.click("Повторить (платно)")
            self.assertEqual(self.app.subheader[0].value, "В тексте не найдено проверяемых тезисов")
            self.assertEqual([call.args[:2] for call in self.submit.call_args_list], [("Новость", "2026-01-16")] * 2)
            self.click("Проверить другой текст")
            self.assertEqual(self.app.date_input[0].value, date(2026, 1, 16))
            self.assertEqual(self.app.text_area[0].value, "Новость")

    def test_conflicting_quotes_are_ranked_per_side_and_warning_is_truthful(self):
        def quote(side, value, covers):
            return {"stance": side, "quote": value, "direct": True, "covers_conditions": covers}

        evidence = [quote("refutes", "слабая против", False), quote("supports", "слабая за", False),
                    quote("refutes", "полная против", True), quote("supports", "полная за", True)]
        card = {"kind": "fact", "verdict": "insufficient_data", "gap": "conflicting_evidence", "evidence": evidence}
        for coverage in (True, None):
            evidence[2]["covers_conditions"] = coverage
            self.open_report([card])
            main = self.cards()[0]
            self.assertEqual(main.values("text"), ["Источники расходятся. Проверьте сами."])
            self.assertEqual([c for c in main.values("caption") if c in ("Цитата за", "Цитата против")],
                             ["Цитата за", "Цитата против"])
            shown = "".join(main.values("html"))
            self.assertIn("полная за", shown)
            self.assertIn("полная против" if coverage else "слабая против", shown)
            self.assertNotIn("слабая за", shown)
            self.assertEqual(self.summary(), "Есть цитата против: 1")

    def test_missing_unknown_and_context_stances(self):
        card = {"kind": "fact", "evidence": [{"quote": "первая"}, {"stance": "future", "quote": "вторая"},
                                              {"stance": "context", "quote": "третья"}]}
        self.open_report([card])
        main = self.cards()[0]
        self.assertIn("Позиция не указана", main.values("caption"))
        self.assertNotIn("Цитата по теме", main.values("caption"))
        self.assertEqual(main.details.label, "Ещё 2 цитаты и ход поиска")
        for text in ("позиция не указана", "<q>вторая</q>", "цитата по теме", "<q>третья</q>"):
            self.assertIn(text, main.scheme())

    def test_search_domains_are_listed_once(self):
        self.open_report([{"kind": "fact"}], hosts=["www.example.test", "example.test", "second.test"])
        about = self.app.expander[-1]
        self.assertIn("Сайты поиска: example.test, second.test", [c.value for c in about.caption])
        self.assertTrue(any("Она может ошибиться" in m.value for m in about.markdown))

    def test_one_site_note_counts_real_sites(self):
        def quote(url):
            return {"stance": "supports", "direct": url.endswith("1"), "covers_conditions": True, "quote": "ц", "url": url}

        for urls, notes in [(("https://rbc.ru/1", "https://www.rbc.ru/2"), ["Подтверждение нашлось только на одном сайте"]),
                            (("https://rbc.ru/1", "https://ria.ru/2"), []),
                            (("https://rbc.ru/1",), ["Подтверждение нашлось только на одном сайте"])]:
            self.open_report([{"kind": "fact", "status": "completed", "verdict": "supports",
                               "quote": "новость", "span": [0, 7], "evidence": [quote(url) for url in urls]}])
            self.assertEqual(self.cards()[0].values("caption"), notes)

    def test_reason_matches_what_was_found(self):
        card = {"kind": "fact", "status": "completed", "verdict": "insufficient_data", "gap": "missing_direct_evidence"}
        self.open_report([card, card | {"evidence": [
            {"stance": "supports", "direct": False, "covers_conditions": True, "quote": "ц", "url": "https://ria.ru/1"}]}])
        empty, retold = self.cards()
        self.assertEqual(empty.values("text"), ["Агент не нашёл цитат"])
        self.assertIn("Условия совпали, но это пересказ. Прямого сообщения агент не нашёл.", retold.values("text"))

    def test_conflict_shows_what_sources_say(self):
        self.open_report([{"kind": "fact", "verdict": "insufficient_data", "gap": "conflicting_evidence", "evidence": [
            {"stance": "supports", "quote": "за", "covers_conditions": True},
            {"stance": "refutes", "quote": "против", "covers_conditions": True, "rationale": "ТАСС называет 5 млн"}]}])
        self.assertTrue(any("Агент: ТАСС называет 5 млн" in h for h in self.cards()[0].values("html")))

    def test_unchecked_only_and_unhighlighted_cards(self):
        source = "новость"
        card = {"kind": "unverifiable", "text": "догадка", "quote": source, "span": [0, 7]}
        self.open_report([card, card | {"quote": "нов", "span": [0, 3]}, card | {"gap": "claim_quote_mismatch", "span": None}])
        self.assertTrue(self.app.info)
        cards = self.cards()
        self.assertTrue(all(card.details is None for card in cards))
        self.assertIn("Здесь нечего сверить с источниками.", cards[0].values("text"))
        self.assertEqual(cards[1].values("caption"), ["Фраза не подсвечена в тексте: пересекается с фразой 1"])
        self.assertEqual(cards[2].values("caption"), ["Фраза не найдена в тексте новости"])
        self.open_report([card | {"kind": "fact", "quote": "нет"}])
        self.assertEqual(self.cards()[0].values("caption")[0], "Фраза не найдена в тексте новости")

    def test_unexpected_report_status_and_completed_with_interrupted_card(self):
        for status, card, label in [
            ("unknown_status", {"verdict": "supports"}, adapter.NO_RESULT),
            ("no_response", {"verdict": "supports"}, adapter.NO_RESULT),
            ("invalid_input", {}, "Агент не принял текст новости"),
            ("completed", {"status": "incomplete"}, "Часть фактов проверить не удалось"),
        ]:
            self.open_report([card | {"kind": "fact"}], status=status)
            self.assertEqual(self.app.warning[0].value, label)
            self.assertIn("Повторить (платно)", [b.label for b in self.app.button])

    def test_search_notes_stay_out_of_the_card(self):
        evidence = [{"stance": "context", "covers_conditions": True, "quote": "Цитата", "url": "https://rbc.ru/1"}]
        self.open_report([{"kind": "fact", "status": "completed", "verdict": "insufficient_data",
                           "gap": "missing_direct_evidence", "evidence": evidence}])
        card, = self.cards()
        note = "Для контекстной цитаты отмечено полное покрытие условий."
        self.assertNotIn(note, card.values("text") + card.values("caption"))
        self.assertIn(note, [c.value for c in card.details.caption])

    def test_source_caption_and_agent_comment(self):
        path = "cbr.ru/2025/10/24/" + "x" * 60
        rationale = "Документ D1 указывает, что в D2 сказано иначе. ".ljust(300, "а")
        item = {"url": "https://www." + path + "?query=ignored", "published_at": "2025-10-23T22:30:00Z",
                "rationale": rationale}
        self.open_report([{"kind": "fact", "evidence": [item, dict(item)]}])
        comment = "Агент: Документ 1 указывает, что в D2 сказано иначе.…"
        card, = self.cards()
        self.assertTrue(any(comment in h for h in card.values("html")))
        links = [node.proto for node in self.app.get("link_button")]
        self.assertEqual({link.label for link in links}, {"cbr.ru, 24.10.2025 ↗"})
        self.assertEqual({link.url for link in links}, {item["url"]})

    def test_card_error_is_local_and_logged(self):
        self.open_example("Ключевая ставка")
        self.app.session_state.report = {"status": "completed", "cards": [{"kind": "fact"}, {"kind": "fact"}]}
        with patch.object(adapter, "card_label", side_effect=[RuntimeError("private"), "Вторая карточка"]):
            self.app.run()
        self.assertEqual(self.app.error[0].value, "1. Карточку не удалось показать")
        self.assertTrue(any("Вторая карточка" in h.proto.body for h in self.app.get("html")))
        self.assertTrue(self.app.get("download_button"))
        event = json.loads((Path(os.environ["SVERKA_LOG_DIR"]) / "app.jsonl").read_text().splitlines()[0])
        self.assertEqual(event["error_code"], "RuntimeError")
        self.assertIsNone(event["run_id"])

    def test_pending_future_past_screen_deadline(self):
        self.login()
        pending = Future()
        self.app.session_state.running = runtime.RunningCheck(
            pending, "Новость", None, datetime.now(adapter.MOSCOW), time.monotonic() - adapter.TIMEOUT - 61)
        self.app.run()
        self.assertFalse(self.app.exception)
        self.assertEqual(self.app.subheader[0].value, adapter.NO_RESULT)
        self.assertFalse(pending.done())

    def test_lockout_applies_to_another_session(self):
        for _ in range(5):
            self.app.text_input(key="password").set_value("ошибка")
            self.click("Войти")
        self.app = AppTest.from_file(str(APP)).run()
        self.login()
        self.assertFalse(self.app.text_area)
        self.assertEqual(self.app.error[0].value, runtime.LOGIN_BLOCKED)

    def test_interrupted_card_does_not_claim_agent_judged_counterevidence(self):
        card = {"kind": "fact", "status": "incomplete", "gap": "pages_unavailable", "quote": "новость",
                "evidence": [{"stance": "refutes", "quote": "против", "direct": True, "covers_conditions": True}]}
        self.open_report([card], status="partial")
        self.assertFalse(any("не счёл" in w.value for w in [*self.app.warning, *self.app.text]))

    def test_conflicting_supports_quote_keeps_its_coverage_warning(self):
        card = {"kind": "fact", "verdict": "insufficient_data", "gap": "conflicting_evidence",
                "evidence": [{"stance": "supports", "quote": "за, но частично", "covers_conditions": False},
                             {"stance": "refutes", "quote": "против", "covers_conditions": True}]}
        self.open_report([card], status="completed")
        self.assertIn("Цитата совпадает с фразой не во всём", self.cards()[0].values("caption"))

    def test_paid_retry_not_offered_when_ui_says_retry_cannot_help(self):
        def interrupted(code):
            return {"kind": "fact", "status": "incomplete", "gap": "incomplete_search",
                    "trace": [{"steps": [{"operation": "search", "status": code}]}]}

        cards = [interrupted("http_401"), interrupted("http_403"), {"kind": "fact", "verdict": "supports"}]
        with patch.dict(os.environ, NEURALDEEP_API_KEY="test", YANDEX_API_KEY="test"):
            self.open_report(cards, status="partial")
            self.assertIn(adapter.card_reason(cards[0])[1:], self.cards()[0].values("warning")[0])
            self.assertFalse(any(b.label.startswith("Повторить") for b in self.app.button))

            limited = interrupted("http_429")
            self.app.session_state.report = {"status": "partial", "cards": cards + [limited]}
            self.app.run()
            self.assertIn(adapter.card_reason(limited)[1:], self.cards()[-1].values("warning")[0])
            self.assertFalse(next(b for b in self.app.button if b.label == "Повторить (платно)").disabled)

            self.app.session_state.example = "saved"
            self.app.run()
            self.assertFalse(any(b.label.startswith("Повторить") for b in self.app.button))

    def test_source_caption_is_plain_escaped_html(self):
        self.open_report([{"kind": "fact", "evidence": [
            {"url": "https://www.example.test/(www.evil.test)"},
            {"source_id": 'www.fallback.test <a href="https://evil.test">link</a>'}
        ]}])
        sources = [element.proto.body for element in self.app.get("html") if "<small>" in element.proto.body]
        self.assertFalse(any('<a href="https://evil.test"' in body for body in sources))
        self.assertEqual(len(self.app.get("link_button")), 1)
        self.assertEqual(self.app.get("link_button")[0].proto.url, "https://www.example.test/(www.evil.test)")


class SharedCheckTests(ScreenCase):
    def setUp(self):
        super().setUp()
        self.enterContext(patch.dict(os.environ, NEURALDEEP_API_KEY="test", YANDEX_API_KEY="test"))
        self.report = {"status": "incomplete", "cards": [{"kind": "fact", "status": "incomplete"}]}

    def finish_check(self):
        job = Future()
        job.set_result((self.report, {"run_id": "test-run"}))
        run = runtime.RunningCheck(job, "Новость", "2026-01-16", datetime.now(adapter.MOSCOW), time.monotonic())
        runtime.last = runtime.FinishedCheck(run, self.report, {"run_id": "test-run"}, datetime.now(adapter.MOSCOW))

    def last_check_label(self):
        return next(b.label for b in self.app.button if b.label.startswith("Открыть последнюю"))

    def test_follow_check_started_in_another_session(self):
        started, release = Event(), Event()
        calls = []

        async def live(text, published_at):
            calls.append((text, published_at))
            started.set()
            if not release.wait(5):
                raise AssertionError("Экран не подключился к рабочему потоку")
            return self.report, {"run_id": "test-run"}

        with patch.object(runtime, "live_check", live):
            run = runtime.start_check("Новость", "2026-01-16")
            try:
                self.assertTrue(started.wait(2))
                self.login()
                self.app.text_area[0].set_value("Мой черновик").run()
                self.assertTrue(self.app.info)
                self.assertTrue(next(b for b in self.app.button if b.label == "Проверить").disabled)
                self.assertIsNone(runtime.start_check("Другая новость", None))
                done = run.job.done

                def on_poll():
                    ready = done()
                    release.set()
                    return ready

                with (patch.object(run.job, "done", side_effect=on_poll) as polled,
                      patch.object(st, "spinner", wraps=st.spinner) as spinner):
                    self.click("Следить за проверкой")
                    self.assertGreaterEqual(polled.call_count, 2)
                    spinner.assert_called_once()
            finally:
                release.set()
                runtime.executor.submit(lambda: None).result(timeout=5)
        self.assertEqual(self.summary(), "Проверка прервалась: 1")
        self.assertEqual(self.app.warning[0].value, "Проверка прервалась")
        self.assertEqual(self.cards()[0].details.label, "Ход поиска")
        self.assertEqual(calls, [("Новость", "2026-01-16")])
        self.assertIs(self.app.session_state.shown_job, run.job)
        self.click("Проверить другой текст")
        self.assertEqual(self.app.text_area[0].value, "Мой черновик")
        self.assertFalse(self.app.info)

    def test_last_check_opens_in_new_session_and_keeps_draft(self):
        self.finish_check()
        self.assertFalse(any(b.label.startswith("Открыть последнюю") for b in self.app.button))
        self.login()
        self.app.text_area[0].set_value("Ещё один черновик")
        self.app.date_input[0].set_value(date(2025, 1, 1))
        label = self.last_check_label()
        self.click(label)
        self.assertEqual(self.app.session_state.report, self.report)
        self.assertEqual(self.app.session_state.params, {"run_id": "test-run"})
        self.click("Проверить другой текст")
        self.assertEqual((self.app.text_area[0].value, self.app.date_input[0].value),
                         ("Ещё один черновик", date(2025, 1, 1)))
        self.click(label)
        self.assertEqual(self.app.session_state.report_number, 1)

    def test_paid_retry_reuses_report_text_and_respects_daily_limit(self):
        self.finish_check()
        live = AsyncMock(return_value=(self.report, {"run_id": "retry"}))
        with patch.object(runtime, "live_check", live), patch.dict(os.environ, SVERKA_MAX_RUNS_PER_DAY="1"):
            self.login()
            self.app.text_area[0].set_value("Черновик")
            self.click(self.last_check_label())
            self.click("Повторить (платно)")
            live.assert_awaited_once_with("Новость", "2026-01-16")
            self.click("Повторить (платно)")
            self.assertEqual(self.app.error[0].value, runtime.DAILY_LIMIT)
            live.assert_awaited_once()
            self.click("Проверить другой текст")
            self.assertEqual(self.app.text_area[0].value, "Черновик")
