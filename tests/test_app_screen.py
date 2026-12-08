from concurrent.futures import Future
from datetime import date, datetime
import json
import os
from pathlib import Path
import tempfile
from threading import Event
import time
import unittest
from unittest.mock import patch

import streamlit as st
from streamlit.testing.v1 import AppTest

from app import adapter, runtime


APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


class ScreenCase(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("dotenv.load_dotenv", return_value=False))
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, {
            "SVERKA_LOG_DIR": directory, "SVERKA_LOGIN": "читатель", "SVERKA_PASSWORD": "ёж",
            "NEURALDEEP_API_KEY": "", "YANDEX_API_KEY": "", "WEB_HOSTS": "example.test",
            "SVERKA_MAX_RUNS_PER_DAY": "100",
        }))
        for key, value in (("current", None), ("last", None), ("run_day", None), ("runs_today", 0),
                           ("failed_logins", []), ("blocked_until", 0)):
            self.enterContext(patch.object(runtime, key, value))
        self.app = AppTest.from_file(str(APP)).run()

    def click(self, label):
        next(b for b in self.app.button if b.label == label).click().run()
        self.assertFalse(self.app.exception)

    def login(self):
        self.app.text_input(key="login").set_value("читатель")
        self.app.text_input(key="password").set_value("ёж")
        self.click("Войти")


class ScreenTests(ScreenCase):
    def setUp(self):
        super().setUp()
        self.submit = self.enterContext(patch.object(runtime, "start_check"))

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

    def test_examples_without_keys_and_draft_preserved(self):
        self.login()
        self.app.text_area[0].set_value("Черновик").run()
        self.assertEqual(self.app.text_area[0].proto.placeholder,
                         "Например: Банк России 24 октября 2025 года снизил ключевую ставку до 16,5%.")
        examples = [
            ("Инфляция в 2024 и 2025", "H09", "1 с цитатой против · 1 подтверждается"),
            ("Рост цен за месяц", "H02", "1 с цитатой против"),
            ("Прогноз ЦБ и мнение автора", "D09", "1 подтверждается · 1 не проверялось"),
        ]
        for title, name, summary in examples:
            self.click(title)
            self.assertEqual(self.app.session_state.example, name)
            self.assertRegex(self.app.info[0].value, r"^Сохранённый пример: настоящая проверка от \d\d\.\d\d\.\d{4} "
                             r"\d\d:\d\d МСК\. Повторный запуск может дать другой результат\.$")
            self.assertEqual(self.app.subheader[0].value, "Итог: " + summary)
            guide, params = self.app.expander[-2:]
            self.assertEqual((guide.label, params.label), ("Как читать результат", "Для разработчиков"))
            self.assertFalse(guide.proto.expanded)
            self.assertTrue(any(m.value.startswith("Где искал: ") for m in guide.markdown))
            self.assertEqual([b.label for b in self.app.button].count("Проверить другой текст"), 1)
            self.assertNotIn("Повторить (платно)", [b.label for b in self.app.button])
            self.assertTrue(params.get("download_button"))
            self.assertIn("Параметры запуска", [c.value for c in params.caption])
            self.assertTrue(self.app.subheader[0].proto.hide_anchor)
            if name == "H09":
                self.assertTrue(self.app.expander[1].label.startswith("2. Не хватило данных, но есть цитата против · "))
                self.assertTrue(self.app.expander[1].proto.expanded)
                news = [e.proto.body for e in self.app.get("html") if "<mark " in e.proto.body]
                self.assertEqual(len(news), 1)
                self.assertIn("Годом ранее этот показатель был ниже 6%.<sup>[2]</sup></mark>", news[0])
                self.assertFalse(any(t.value.startswith("Агент понял так") for t in self.app.tabs[0].text))
                self.assertIn("Уверенность агента: средняя — его стандартная оценка, когда найдена прямая цитата. "
                              "Это не вероятность.", [c.value for c in self.app.tabs[0].caption])
                for i, label in ((0, "Источник подтверждает"), (3, "Цитата против")):
                    self.assertIn(label, [c.value for c in self.app.tabs[i].caption])
                    self.assertIn(f"**{label}**", [m.value for m in self.app.tabs[i + 1].markdown])
            elif name == "H02":
                self.assertIn("Не хватило данных, но есть цитата против", self.app.expander[0].label)
                main, quotes, _ = self.app.tabs
                self.assertEqual([w.value for w in main.warning],
                                 ["Есть цитаты против тезиса, но они покрывают не все его условия — проверьте вручную"])
                self.assertIn("Почему: ни одна цитата не совпадает с тезисом во всех деталях (кто, что, когда, сколько)", [t.value for t in main.text])
                self.assertTrue(any(t.value.startswith("Агент понял так:") for t in main.text))
                self.assertIn("Цитата против", [c.value for c in main.caption])
                self.assertFalse(any(c.value.startswith("Уверенность") for c in main.caption))
                self.assertNotIn("Прямое сообщение (оценка агента)", [c.value for c in main.caption])
                self.assertEqual(quotes.label, "Все цитаты (2)")
                self.assertEqual([m.value for m in quotes.markdown], ["**Цитата против**", "**Контекст**"])
                self.assertEqual([c.value for c in quotes.caption].count("Прямое сообщение (оценка агента)"), 1)
                self.assertEqual([w.value for w in quotes.warning], ["Цитата покрывает не все условия тезиса"] * 2)
            else:
                self.assertEqual([tab.label for tab in self.app.tabs], ["Главное", "Все цитаты (3)", "Ход поиска"])
                self.assertEqual([t.value for t in self.app.expander[1].text], [
                    "Агент понял так: Автор считает прогноз инфляции 7,1–7,6% на 2026 год чересчур смелым.",
                    "Агент отнёс фразу к мнениям и не проверял её"])
            self.app.button(key="edit_top").click().run()
            self.assertEqual(self.app.text_area[0].value, "Черновик")
        self.submit.assert_not_called()

    def test_missing_keys_and_empty_input(self):
        self.login()
        for missing in ("YANDEX_API_KEY", "NEURALDEEP_API_KEY"):
            with patch.dict(os.environ, NEURALDEEP_API_KEY="test", YANDEX_API_KEY="test"):
                os.environ[missing] = ""
                self.app.run()
                self.assertTrue(next(b for b in self.app.button if b.label == "Проверить").disabled)
                self.assertTrue(any(missing in t.value for t in self.app.text))
        with patch.dict(os.environ, NEURALDEEP_API_KEY="test", YANDEX_API_KEY="test"):
            self.app.run()
            self.click("Проверить")
            self.assertEqual("Введите текст новости", self.app.error[0].value)
            self.app.text_area[0].set_value("я" * 16001).run()
            self.assertFalse(self.app.error)
            self.assertEqual("Проверка может занять больше 10 минут", self.app.warning[0].value)
            self.click("Проверить")
            self.assertEqual("Текст длиннее 16 000 символов: сейчас 16001", self.app.error[0].value)
            self.assertFalse(self.app.warning)
            self.assertEqual(len(self.app.text_area[0].value), 16001)
        self.submit.assert_not_called()

    def test_empty_host_registry_disables_paid_check(self):
        with patch.dict(os.environ, NEURALDEEP_API_KEY="test", YANDEX_API_KEY="test", WEB_HOSTS=" , , "):
            self.login()
            self.assertTrue(next(b for b in self.app.button if b.label == "Проверить").disabled)
            self.assertTrue(any("WEB_HOSTS" in t.value for t in self.app.text))
            self.click("Инфляция в 2024 и 2025")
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
            self.assertEqual(self.app.subheader[0].value, "Итог: 1 с цитатой против · 1 не проверялось · из них прервано: 1")
            self.assertEqual(self.app.warning[0].value, "Проверено частично: готово 0 из 1 факта")
            self.assertIn("Проверка прервалась, но есть цитата против", self.app.expander[1].label)
            main, quotes, trace = self.app.tabs
            self.assertEqual([w.value for w in main.warning],
                             ["Проверка оборвалась — агент не сделал вывод. Цитаты ниже собраны до сбоя."])
            self.assertIn("Цитата против", [c.value for c in main.caption])
            self.assertIn("**Цитата против**", [m.value for m in quotes.markdown])
            self.assertFalse(any("Цитаты, найденные до сбоя" == c.value for c in self.app.caption))
            self.assertTrue(any("пунктир и ⚠ — проверка прервалась" in c.value for c in self.app.caption))
            self.assertFalse(self.app.tabs[1].warning)
            self.assertIn("<b>Цитата</b>", [item.value for item in self.app.text])
            self.assertFalse(self.app.get("link_button"))
            self.assertIn("Почему: техническая ошибка", [t.value for t in main.text])
            self.assertFalse(any("future_error" in t.value for t in main.text))
            self.assertIn("Причина остановки: future_error", [t.value for t in trace.text])
            self.assertTrue(any(m.value == "Где искал: example.test" for m in self.app.markdown))
            self.assertNotIn("Прямое сообщение (оценка агента)", [c.value for c in self.app.caption])

    def test_rerun_waits_same_future_and_retry_reuses_submission(self):
        jobs = []

        class InterruptedJob(Future):
            def done(job):
                # Force a script rerun on its first poll, then deliver the worker failure.
                if not super().done():
                    self.assertIs(st.session_state.running.job, job)
                    self.assertEqual(st.session_state.phase, "running")
                    job.set_exception(RuntimeError("private"))
                    st.rerun()
                return True

        def start(text, published_at):
            job = Future() if jobs else InterruptedJob()
            jobs.append(job)
            if len(jobs) == 2:
                job.set_result(({"status": "completed", "cards": []}, {}))
            return runtime.RunningCheck(job, text, published_at, datetime.now(adapter.MOSCOW), time.monotonic())

        self.submit.side_effect = start
        with patch.dict(os.environ, NEURALDEEP_API_KEY="test", YANDEX_API_KEY="test"):
            self.login()
            self.app.text_area[0].set_value("Новость")
            self.app.date_input[0].set_value(date(2026, 1, 16))
            self.click("Проверить")
            self.assertEqual(self.app.subheader[0].value, "Не удалось получить результат")
            self.app.run()
            self.assertEqual(len(jobs), 1)
            self.click("Повторить (платно)")
            self.assertEqual(self.app.subheader[0].value, "В тексте не найдено проверяемых тезисов")
            self.assertEqual([call.args[:2] for call in self.submit.call_args_list], [("Новость", "2026-01-16")] * 2)
            self.click("Проверить другой текст")
            self.assertEqual(self.app.date_input[0].value, date(2026, 1, 16))
            self.assertEqual(self.app.text_area[0].value, "Новость")

    def test_malformed_and_duplicate_cards_render(self):
        self.login()
        self.click("Инфляция в 2024 и 2025")
        fact = {"kind": "fact", "text": "новость", "quote": None, "evidence": [None, "bad"],
                "trace": [None, {"plan": None, "steps": None}, {"plan": {"yandex": None},
                          "steps": [{"status": 401}]}]}
        for report in ({"status": "incomplete", "reason": 5, "cards": None},
                       {"status": "partial", "cards": [None, fact, fact], "search_branches": None}):
            self.app.session_state.report = report
            self.app.run()
            self.assertFalse(self.app.exception)
            self.assertFalse(self.app.error)
        self.assertEqual([t.value for t in self.app.text].count("Поиск — 401"), 2)

    def open_report(self, cards, *, status="completed", text="новость", hosts=()):
        if self.app.text_input:
            self.login()
            self.click("Инфляция в 2024 и 2025")
        state = self.app.session_state
        state.report = {"status": status, "cards": cards}
        state.example, state.report_text, state.params = None, text, {"hosts": list(hosts)}
        self.app.run()
        self.assertFalse(self.app.exception)
        self.assertFalse(self.app.error)

    def test_conflicting_quotes_are_ranked_per_side_and_warning_is_truthful(self):
        def quote(side, value, covers):
            return {"stance": side, "quote": value, "direct": True, "covers_conditions": covers}

        evidence = [quote("refutes", "слабая против", False), quote("supports", "слабая за", False),
                    quote("refutes", "полная против", True), quote("supports", "полная за", True)]
        card = {"kind": "fact", "verdict": "insufficient_data", "gap": "conflicting_evidence", "evidence": evidence}
        for coverage in (True, None):
            evidence[2]["covers_conditions"] = coverage
            self.open_report([card])
            main = self.app.tabs[0]
            self.assertEqual([w.value for w in main.warning], [
                "Есть цитаты против тезиса, но агент не счёл их достаточными для вердикта — проверьте вручную"])
            self.assertEqual([c.value for c in main.caption if c.value.startswith("Цитата ")],
                             ["Цитата за", "Цитата против"])
            shown = [t.value for t in main.text]
            self.assertIn("полная за", shown)
            self.assertIn("полная против" if coverage else "слабая против", shown)
            self.assertNotIn("слабая за", shown)
            self.assertIn("Оранжевый — есть цитата против. Число в скобках — номер карточки.",
                          [c.value for c in self.app.caption])

    def test_missing_unknown_and_context_stances(self):
        card = {"kind": "fact", "evidence": [{"quote": "первая"}, {"stance": "future", "quote": "вторая"},
                                              {"stance": "context", "quote": "третья"}]}
        self.open_report([card])
        main, quotes, _ = self.app.tabs
        self.assertIn("Сторона не указана", [c.value for c in main.caption])
        self.assertNotIn("Контекст", [c.value for c in main.caption])
        self.assertEqual(quotes.label, "Все цитаты (3)")
        self.assertEqual([t.value for t in quotes.text], ["третья", "первая", "вторая"])
        self.assertEqual([m.value for m in quotes.markdown], ["**Контекст**", "**Сторона не указана**"])

    def test_confidence_slots_and_actual_search_domains(self):
        for level, label, slots, expected in [
            ("high", "высокая", ["Время: декабрь 2025 года", "Сумма: 100"], "Время: декабрь 2025 года · Сумма: 100"),
            ("medium", "средняя", "Время: вчера", ""),
            ("low", "низкая", [None, 42], ""),
            ("иной", "иной", None, ""),
        ]:
            card = {"kind": "fact", "confidence": level, "confidence_reason": ("other" if level == "medium" else "direct_quote_covers_conditions"),
                    "slots": slots}
            self.open_report([card], hosts=["www.example.test", "example.test", "second.test"])
            main = self.app.tabs[0]
            self.assertEqual([c.value for c in main.caption if c.value.startswith("Уверенность")],
                             ["Уверенность агента: " + label])
            self.assertEqual([t.value for t in main.text if t.value.startswith("Что проверял агент")],
                             ["Что проверял агент: " + expected] if expected else [])
            guide = self.app.expander[-2]
            self.assertEqual([m.value for m in guide.markdown if m.value.startswith("Где искал")],
                             ["Где искал: example.test, second.test"])
            self.assertTrue(any("кто, что, когда, сколько" in m.value for m in guide.markdown))

    def test_unchecked_only_and_unhighlighted_cards(self):
        source = "новость"
        card = {"kind": "unverifiable", "text": "догадка", "quote": source, "span": [0, 7]}
        self.open_report([card, card | {"quote": "нов", "span": [0, 3]}, card | {"gap": "claim_quote_mismatch"}])
        self.assertFalse(self.app.tabs)
        self.assertIn("Проверяемых фактов агент не нашёл — ничего не проверено. Прочитайте текст сами.",
                      [item.value for item in self.app.info])
        self.assertIn("Агент понял так: догадка", [item.value for item in self.app.expander[0].text])
        self.assertIn("Агент счёл фразу непроверяемой и не проверял её", [item.value for item in self.app.expander[0].text])
        self.assertNotIn("не найдена", self.app.expander[1].label)
        self.assertEqual(self.app.expander[1].caption[0].value, "Фраза не подсвечена в тексте: пересекается с фразой 1")
        self.assertTrue(self.app.expander[2].label.endswith("новость (не найдена в тексте)"))
        self.open_report([card | {"kind": "fact", "quote": "нет"}])
        self.assertEqual(self.app.tabs[0].caption[0].value, "Фраза не найдена в тексте новости")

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

    def test_source_caption_and_comment_at_length_boundary(self):
        path = "cbr.ru/2025/10/24/" + "x" * 60
        for size in (299, 300, 301):
            rationale = "Документ D1 указывает, в D2 и документе D23 / xD3 D4x ".ljust(size, "а")
            item = {"url": "https://www." + path + "?query=ignored", "published_at": "2025-10-23T22:30:00Z", "rationale": rationale}
            self.open_report([{"kind": "fact", "evidence": [item]}])
            for tab in self.app.tabs[:2]:
                source = tab.get("html")[0].proto.body
                self.assertIn(path[:59] + "… · опубликовано 24.10.2025", source)
                self.assertNotIn("www.", source)
                self.assertIn(rationale.replace(" D1", " 1").replace("в D2 ", "в документ 2 ").replace(" D23", " 23")
                              + ("…" if size >= 300 else ""), [t.value for t in tab.text])
                self.assertTrue(tab.get("link_button"))

    def test_card_error_is_local_and_logged(self):
        self.login()
        with patch.object(adapter, "card_label", side_effect=[RuntimeError("private"), "Вторая карточка"]):
            self.click("Инфляция в 2024 и 2025")
        self.assertEqual(self.app.error[0].value, "1. Карточку не удалось показать")
        self.assertTrue(any("Вторая карточка" in e.label for e in self.app.expander))
        self.assertTrue(self.app.get("download_button"))
        event = json.loads((Path(os.environ["SVERKA_LOG_DIR"]) / "app.jsonl").read_text())
        self.assertEqual(event["error_code"], "RuntimeError")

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


class SharedCheckTests(ScreenCase):
    def test_follow_running_worker_reopen_after_disconnect_and_retry(self):
        started, release = Event(), Event()
        calls = []
        report = {"status": "incomplete", "cards": [{"kind": "fact", "status": "incomplete"}]}

        async def live(text, published_at):
            calls.append((text, published_at))
            started.set()
            if not release.wait(5):
                raise AssertionError("Экран не подключился к рабочему потоку")
            return report, {"run_id": "test-run"}

        with patch.object(runtime, "live_check", live), patch.dict(
            os.environ, NEURALDEEP_API_KEY="test", YANDEX_API_KEY="test", SVERKA_MAX_RUNS_PER_DAY="2"
        ):
            run = runtime.start_check("Новость", "2026-01-16")
            try:
                self.assertTrue(started.wait(2))
                self.login()
                self.app.text_area[0].set_value("Мой черновик").run()
                self.assertEqual(self.app.info[0].value, f"Идёт проверка (запущена в {run.started_at:%H:%M})")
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
                    spinner.assert_called_once_with(
                        f"Идёт проверка, запущена в {run.started_at:%H:%M}. Около 30 с на каждую проверяемую "
                        "фразу. Можно закрыть вкладку: результат откроется кнопкой „Открыть последнюю проверку“")
                self.assertTrue(any('[data-testid="stStatusWidget"]{display:none}' in e.proto.body
                                    for e in self.app.get("html")))
            finally:
                release.set()
                runtime.executor.submit(lambda: None).result(timeout=5)
            self.assertEqual(self.app.subheader[0].value, "Итог: 1 проверка прервалась")
            self.assertEqual(self.app.warning[0].value, "Проверка не завершена")
            self.assertEqual(self.app.tabs[1].label, "Все цитаты (0)")
            for tab in self.app.tabs[:2]:
                self.assertIn("Цитат нет: поиск не завершился", [t.value for t in tab.text])
            self.assertFalse(self.app.tabs[1].markdown)
            self.assertEqual(calls, [("Новость", "2026-01-16")])
            self.assertIs(self.app.session_state.shown_job, run.job)
            self.click("Проверить другой текст")
            self.assertEqual(self.app.text_area[0].value, "Мой черновик")
            self.assertFalse(self.app.info)
            last_label = next(b.label for b in self.app.button if b.label.startswith("Открыть последнюю"))
            self.click(last_label)
            self.assertEqual(self.app.session_state.report_number, 1)
            self.app = AppTest.from_file(str(APP)).run()
            self.assertFalse(any(b.label.startswith("Открыть последнюю") for b in self.app.button))
            self.login()
            self.app.text_area[0].set_value("Ещё один черновик")
            self.app.date_input[0].set_value(date(2025, 1, 1))
            self.click(last_label)
            self.assertEqual(self.app.session_state.report, report)
            self.assertEqual(self.app.session_state.params, {"run_id": "test-run"})
            self.click("Проверить другой текст")
            self.assertEqual((self.app.text_area[0].value, self.app.date_input[0].value),
                             ("Ещё один черновик", date(2025, 1, 1)))
            self.click(last_label)
            self.click("Повторить (платно)")
            self.assertEqual(calls, [("Новость", "2026-01-16")] * 2)
            self.click("Повторить (платно)")
            self.assertEqual(self.app.error[0].value, runtime.DAILY_LIMIT)
            self.assertEqual(len(calls), 2)
            self.click("Проверить другой текст")
            self.assertEqual((self.app.text_area[0].value, self.app.date_input[0].value),
                             ("Ещё один черновик", date(2025, 1, 1)))
