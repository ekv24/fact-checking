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
        self.assertFalse(self.app.selectbox)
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
        for i, name in enumerate(("H09", "H02", "D09")):
            self.app.selectbox[0].set_value(name)
            self.click("Открыть пример")
            self.assertIn("фиксированный корпус", self.app.info[0].value)
            self.assertEqual(self.app.expander[0].proto.expanded, i == 0)
            if name == "H09":
                self.assertTrue(any("Опровергается" in e.label and e.proto.expanded for e in self.app.expander))
                self.assertTrue(any("<mark>Годом ранее этот показатель был ниже 6%.</mark>" in e.proto.body
                                    for e in self.app.get("html")))
            elif name == "H02":
                self.assertEqual([w.value for w in self.app.warning], [
                    "Есть цитаты против тезиса, но они покрывают не все его условия — проверьте вручную",
                    *(["Цитата не покрывает все условия тезиса"] * 2)])
                self.assertIn("Не оценивалась: вердикт не вынесен", [t.value for t in self.app.text])
                self.assertTrue(any("Смотрите цитаты „Опровергает“" in t.value for t in self.app.text))
            else:
                self.assertEqual([tab.label for tab in self.app.tabs], ["Цитаты", "В тексте", "Ход поиска"])
                self.assertIn("Агент такие фразы не проверяет", [t.value for t in self.app.text])
                self.assertIn("Не оценивалась: фраза не проверяется", [t.value for t in self.app.text])
            self.assertIn("Хостов в этом запуске: 3", [t.value for t in self.app.text])
            self.click("Изменить текст")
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
            self.click("Открыть пример")
            self.submit.assert_not_called()

    def test_partial_report_keeps_evidence(self):
        report = {"status": "partial", "cards": [
            {"kind": "opinion", "status": "completed"},
            {"kind": "fact", "status": "incomplete", "gap": "future_error", "evidence": [
                {"stance": "context", "quote": "<b>Цитата</b>", "url": "javascript:void(1)"}
            ]},
        ]}

        def finish(text, published_at):
            job = Future()
            job.set_result((report, {}))
            return runtime.RunningCheck(job, text, published_at, datetime.now(adapter.MOSCOW), time.monotonic())

        with patch.dict(os.environ, NEURALDEEP_API_KEY="test", YANDEX_API_KEY="test"):
            self.login()
            self.submit.side_effect = finish
            self.app.text_area[0].set_value("Новость")
            self.click("Проверить")
            self.assertEqual(self.app.subheader[0].value, "Проверено частично: готово 0 из 1 факта")
            self.assertEqual(self.app.warning[0].value, "Получено до сбоя")
            self.assertIn("<b>Цитата</b>", [item.value for item in self.app.text])
            self.assertFalse(self.app.get("link_button"))
            self.assertTrue(any("future_error" in item.value for item in self.app.text))
            self.assertFalse(any("Хостов в этом запуске" in t.value for t in self.app.text))
            self.assertIn("Не оценивалась: проверка не завершена", [t.value for t in self.app.text])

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
            self.click("Повторить")
            self.assertEqual(self.app.subheader[0].value, "В тексте не найдено проверяемых тезисов")
            self.assertEqual([call.args[:2] for call in self.submit.call_args_list], [("Новость", "2026-01-16")] * 2)
            self.click("Изменить текст")
            self.assertEqual(self.app.date_input[0].value, date(2026, 1, 16))
            self.assertEqual(self.app.text_area[0].value, "Новость")

    def test_malformed_and_duplicate_cards_render(self):
        self.login()
        self.click("Открыть пример")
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

    def test_card_error_is_local_and_logged(self):
        self.login()
        with patch.object(adapter, "card_label", side_effect=[RuntimeError("private"), "Вторая карточка"]):
            self.click("Открыть пример")
        self.assertEqual(self.app.error[0].value, "Карточку не удалось показать")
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
            self.assertEqual(self.app.subheader[0].value, "Проверка не завершена")
            self.assertEqual(calls, [("Новость", "2026-01-16")])
            self.assertIs(self.app.session_state.shown_job, run.job)
            self.click("Изменить текст")
            self.assertEqual(self.app.text_area[0].value, "Новость")
            self.assertFalse(self.app.info)
            last_label = next(b.label for b in self.app.button if b.label.startswith("Открыть последнюю"))
            self.click(last_label)
            self.assertEqual(self.app.session_state.report_number, 1)
            self.app = AppTest.from_file(str(APP)).run()
            self.assertFalse(any(b.label.startswith("Открыть последнюю") for b in self.app.button))
            self.login()
            self.click(last_label)
            self.assertEqual(self.app.session_state.report, report)
            self.assertEqual(self.app.session_state.params, {"run_id": "test-run"})
            self.click("Повторить")
            self.assertEqual(calls, [("Новость", "2026-01-16")] * 2)
            self.click("Повторить")
            self.assertEqual(self.app.error[0].value, runtime.DAILY_LIMIT)
            self.assertEqual(len(calls), 2)
            self.click("Изменить текст")
            self.assertEqual((self.app.text_area[0].value, self.app.date_input[0].value),
                             ("Новость", date(2026, 1, 16)))
