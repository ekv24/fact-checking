import asyncio
from datetime import timedelta
import json
import os
import stat
from pathlib import Path
import subprocess
import sys
import tempfile
from threading import Event
import unittest
from unittest.mock import AsyncMock, patch

from app import runtime
from fact_agent.contracts import Extraction
from fact_agent.llm import StageError
from test_agent import Model, NEWS, branch


def reset_runtime(case):
    for key, value in (("current", None), ("last", None), ("runs_today", 0), ("run_day", None),
                       ("failed_logins", []), ("blocked_until", 0)):
        case.enterContext(patch.object(runtime, key, value))


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        reset_runtime(self)
        self.enterContext(patch.dict(os.environ, SVERKA_MAX_RUNS_PER_DAY="100"))

    def test_login_and_saved_examples_do_not_import_live_clients(self):
        # Other tests import the agent eagerly, so check the UI in a fresh interpreter.
        check = """
import sys
from app import adapter, runtime
runtime.web_hosts()
adapter.summary_line([{"kind": "opinion"}])
heavy = {"fact_agent.__main__", "fact_agent.pipeline", "fact_agent.llm", "fact_agent.yandex",
         "telethon", "tokenizers", "pypdf", "huggingface_hub", "httpx"}
print(sorted(heavy.intersection(sys.modules)))
"""
        output = subprocess.check_output(
            [sys.executable, "-c", check], cwd=Path(__file__).resolve().parents[1], text=True,
        )
        self.assertEqual(output.strip(), "[]")

    def test_web_hosts_match_cli(self):
        from fact_agent.__main__ import registry
        from fact_agent.settings import DEFAULT_WEB_HOSTS

        for value in (None, "", " CBR.ru, , cbr.ru, WWW.CBR.RU, ria.ru "):
            with self.subTest(value=value), patch.dict(os.environ):
                if value is None:
                    os.environ.pop("WEB_HOSTS", None)
                else:
                    os.environ["WEB_HOSTS"] = value
                self.assertEqual(runtime.web_hosts(), registry("WEB_HOSTS", ",".join(DEFAULT_WEB_HOSTS)))

    def test_logs_and_saved_output(self):
        with tempfile.TemporaryDirectory() as temp, patch.dict("os.environ", {"SVERKA_LOG_DIR": temp}):
            for model, error in [(Model(), None), (AsyncMock(), "neuraldeep_connection_error")]:
                if error:
                    model.ask.side_effect = StageError(error)
                with patch("fact_agent.llm.NeuralDeep", return_value=model), patch("fact_agent.yandex.Yandex", return_value=branch()):
                    report, params = asyncio.run(runtime.live_check(NEWS, "2026-10-23"))
                run_id = params["run_id"]
                saved = json.loads((Path(temp) / "runs" / f"{run_id}.json").read_text())
                self.assertEqual(saved, report)
                if os.name == "posix":
                    for path, mode in [(Path(temp), 0o700), (Path(temp, "runs"), 0o700),
                                       (Path(temp, "app.jsonl"), 0o600), (Path(temp, "runs", f"{run_id}.json"), 0o600)]:
                        self.assertEqual(stat.S_IMODE(path.stat().st_mode), mode)
                lines = (Path(temp) / "app.jsonl").read_text()
                self.assertNotIn(NEWS, lines)
                events = [row for line in lines.splitlines() if (row := json.loads(line))["run_id"] == run_id]
                for event in events[:-1]:
                    self.assertEqual(set(event), {"ts", "run_id", "stage", "duration_ms", "outcome"})
                    self.assertEqual(event["outcome"], error or "ok")
                self.assertEqual(events[0]["stage"], Extraction.__name__)
                self.assertEqual(params["model_calls"], len(events) - 1)
                self.assertIsNone(report["usage"]["rub"])
                self.assertEqual("claim_1" in report["usage"]["claims"], error is None)
                self.assertEqual(events[-1]["error_code"], error)
                self.assertEqual(events[-1]["text_length"], len(NEWS))
                self.assertEqual(events[-1]["cards"], len(report["cards"]))

    def test_usage_is_counted_per_claim(self):
        def row(name, seconds, kind="tool", **fields):
            return {"name": name, "kind": kind, "seconds": seconds, **fields}

        rows = [row("sverka", 30, "agent"),
                row("Extraction", 3, "generation", usage_details={"input": 1_000_000, "output": 0}),
                row("claim_1", 20, "span"), row("yandex_query", 1, output={"cache": "miss"}),
                row("yandex_query", 1, output={"cache": "hit"}), row("read_page", 2),
                row("Critique", 5, "generation", usage_details={"input": 0, "output": 1_000_000})]
        usage = runtime.usage_summary(rows, (10, 20))
        self.assertEqual(usage["seconds"], 30)
        self.assertAlmostEqual(usage["rub"], 30 + runtime.SEARCH_RUB)
        self.assertAlmostEqual(usage["claims"]["claim_1"].pop("rub"), 20 + runtime.SEARCH_RUB)
        self.assertEqual(usage["claims"], {"claim_1": {"model": 5, "search": 2, "read": 2}})
        self.assertIsNone(runtime.usage_summary(rows, None)["rub"])

    def test_worker_admits_one_job_and_releases_lock_after_error(self):
        started, finish = Event(), Event()

        async def failing(text, published_at):
            started.set()
            finish.wait(3)
            raise RuntimeError()

        with patch.object(runtime, "live_check", failing):
            run = runtime.start_check(NEWS, None)
            try:
                self.assertTrue(started.wait(2))
                self.assertFalse(runtime.start_check(NEWS, None))
            finally:
                finish.set()
            with self.assertRaises(RuntimeError):
                run.job.result(timeout=3)
            runtime.executor.submit(lambda: None).result(timeout=3)
        self.assertIsNone(runtime.checks()[0])
        self.assertFalse(runtime.lock.locked())

    def test_cancelled_worker_resolves_future(self):
        with patch.object(runtime, "live_check", AsyncMock(side_effect=asyncio.CancelledError)):
            run = runtime.start_check(NEWS, None)
            with self.assertRaises(asyncio.CancelledError):
                run.job.result(timeout=3)
        self.assertTrue(run.job.done())
        self.assertIsNone(runtime.checks()[0])

    def test_daily_quota_counts_runs_and_resets_next_day(self):
        result = ({"status": "completed", "cards": []}, {})
        with patch.dict(os.environ, SVERKA_MAX_RUNS_PER_DAY="1"), patch.object(
            runtime, "live_check", AsyncMock(return_value=result)
        ) as runner:
            run = runtime.start_check(NEWS, None)
            self.assertEqual(run.job.result(timeout=3), result)
            self.assertIs(runtime.checks()[1].run, run)
            with self.assertRaisesRegex(ValueError, runtime.DAILY_LIMIT):
                runtime.start_check(NEWS, None)
            runtime.run_day -= timedelta(days=1)
            runtime.start_check(NEWS, None).job.result(timeout=3)
            self.assertEqual(runner.await_count, 2)

    def test_login_window_and_cooldown(self):
        with patch.dict(os.environ, SVERKA_LOGIN="user", SVERKA_PASSWORD="pass"), patch.object(runtime, "monotonic") as clock:
            clock.return_value = 10
            runtime.authenticate("user", "bad")
            clock.return_value = 610
            for _ in range(4):
                self.assertEqual(runtime.authenticate("user", "bad"), "Неверный логин или пароль")
            clock.return_value = 900
            self.assertEqual(runtime.authenticate("user", "bad"), runtime.LOGIN_BLOCKED)
            clock.return_value = 1499
            self.assertEqual(runtime.authenticate("user", "pass"), runtime.LOGIN_BLOCKED)
            clock.return_value = 1500
            self.assertIsNone(runtime.authenticate("user", "pass"))

    def test_credentials(self):
        with patch.dict(os.environ, SVERKA_LOGIN="Егор", SVERKA_PASSWORD="ёж"):
            self.assertTrue(runtime.credentials_match("Егор", "ёж"))
            self.assertFalse(runtime.credentials_match("Егор", "еж"))
        with patch.dict(os.environ, SVERKA_LOGIN="", SVERKA_PASSWORD=""):
            self.assertFalse(runtime.credentials_match("", ""))
