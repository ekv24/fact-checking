import asyncio
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
import hmac
import json
import os
from pathlib import Path
import sys
from threading import Lock
from time import monotonic
from uuid import uuid4

import httpx

from app import adapter
from fact_agent.__main__ import registry
from fact_agent.llm import NeuralDeep, StageError
from fact_agent.settings import DEFAULT_WEB_HOSTS
from fact_agent.yandex import Yandex


executor = ThreadPoolExecutor(max_workers=1)
lock = Lock()


@dataclass(frozen=True)
class RunningCheck:
    job: Future
    text: str
    published_at: str | None
    started_at: datetime
    started_clock: float


@dataclass(frozen=True)
class FinishedCheck:
    run: RunningCheck
    report: dict
    params: dict
    finished_at: datetime


current = None
last = None
run_day = None
runs_today = 0
failed_logins = []
blocked_until = 0.0
LOGIN_BLOCKED = "Слишком много попыток, попробуйте позже"
DAILY_LIMIT = "Дневной лимит проверок исчерпан"


def credentials_match(login, password, expected_login, expected_password):
    if not expected_login or not expected_password:
        return False
    login_ok = hmac.compare_digest(login.encode(), expected_login.encode())
    password_ok = hmac.compare_digest(password.encode(), expected_password.encode())
    return login_ok and password_ok


def authenticate(login, password):
    global blocked_until
    with lock:
        now = monotonic()
        if now < blocked_until:
            return LOGIN_BLOCKED
        failed_logins[:] = [t for t in failed_logins if now - t < 600]
        if credentials_match(login, password, os.getenv("SVERKA_LOGIN"), os.getenv("SVERKA_PASSWORD")):
            return None
        failed_logins.append(now)
        if len(failed_logins) >= 5:
            blocked_until = now + 600
            return LOGIN_BLOCKED
        return "Неверный логин или пароль"


def web_hosts():
    return registry("WEB_HOSTS", ",".join(DEFAULT_WEB_HOSTS))


def log_directory():
    default = "Library/Logs/sverka" if sys.platform == "darwin" else ".sverka/logs"
    path = Path(os.getenv("SVERKA_LOG_DIR") or Path.home() / default)
    prepare_logs(path)
    return path


@lru_cache(maxsize=1)
def prepare_logs(path):
    runs = path / "runs"
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    runs.mkdir(mode=0o700, exist_ok=True)
    path.chmod(0o700)
    runs.chmod(0o700)
    for existing in runs.glob("*.json"):
        existing.chmod(0o600)
    if (path / "app.jsonl").exists():
        (path / "app.jsonl").chmod(0o600)


def private_opener(path, flags):
    return os.open(path, flags, 0o600)


def log_event(directory, run_id, **fields):
    event = {"ts": datetime.now(timezone.utc).isoformat(), "run_id": run_id, **fields}
    with open(directory / "app.jsonl", "a", encoding="utf-8", opener=private_opener) as file:
        file.write(json.dumps(event, ensure_ascii=False) + "\n")


def elapsed_ms(start):
    return round((monotonic() - start) * 1000)


class LoggedModel:
    def __init__(self, model, directory, run_id):
        self.model = model
        self.directory = directory
        self.run_id = run_id
        self.calls = 0

    async def ask(self, schema, instruction, data):
        start = monotonic()
        self.calls += 1
        outcome = "unexpected_error"
        try:
            result = await self.model.ask(schema, instruction, data)
            outcome = "ok"
            return result
        except StageError as exc:
            outcome = str(exc)
            raise
        except asyncio.CancelledError:
            outcome = "cancelled"
            raise
        finally:
            log_event(self.directory, self.run_id, stage=schema.__name__,
                      duration_ms=elapsed_ms(start), outcome=outcome)


async def live_check(text, published_at):
    start = monotonic()
    run_id = uuid4().hex
    directory = log_directory()
    hosts = web_hosts()
    model = None
    try:
        async with httpx.AsyncClient(timeout=20, follow_redirects=False) as http:
            model = LoggedModel(NeuralDeep(http, os.getenv("NEURALDEEP_API_KEY")), directory, run_id)
            web = Yandex(http, os.getenv("YANDEX_API_KEY"), os.getenv("YANDEX_FOLDER_ID"), set(hosts))
            report = await adapter.run_check(text, published_at, llm=model, web=web)
    except Exception:
        report = {"status": "no_response", "reason": "unexpected_error", "cards": []}
    cards = adapter.normalize_report(report)["cards"]
    error_code = report.get("reason") or next(
        (card.get("gap") for card in cards if card.get("status") == "incomplete"), None
    )
    with open(directory / "runs" / f"{run_id}.json", "x", encoding="utf-8", opener=private_opener) as file:
        json.dump(report, file, ensure_ascii=False, indent=2)
    calls = model.calls if model else 0
    log_event(directory, run_id, status=report.get("status"), text_length=len(text), cards=len(cards),
              duration_ms=elapsed_ms(start), error_code=error_code, model_calls=calls)
    return report, {"run_id": run_id, "hosts": hosts, "model_calls": calls}


def checks():
    with lock:
        return current, last


def _work(run):
    global current, last
    try:
        report, params = asyncio.run(live_check(run.text, run.published_at))
    except BaseException as exc:
        with lock:
            current = None
        run.job.set_exception(exc)
        return
    with lock:
        last = FinishedCheck(run, report, params, datetime.now(adapter.MOSCOW))
        current = None
    run.job.set_result((report, params))


def start_check(text, published_at):
    global current, run_day, runs_today
    with lock:
        if current is not None:
            return None
        now = datetime.now(adapter.MOSCOW)
        if run_day != now.date():
            run_day, runs_today = now.date(), 0
        try:
            limit = int(os.getenv("SVERKA_MAX_RUNS_PER_DAY", "100"))
        except ValueError:
            raise ValueError("Укажите целое число в SVERKA_MAX_RUNS_PER_DAY") from None
        if runs_today >= limit:
            raise ValueError(DAILY_LIMIT)
        run = RunningCheck(Future(), text, published_at, now, monotonic())
        executor.submit(_work, run)
        current = run
        runs_today += 1
    return run
