"""One Golden v2 split, shared rate limiter, hard request cap and prepaid token estimates.

Use a single process per run. Check the provider's /v1/models rates before starting.
"""
import argparse
import asyncio
from contextvars import ContextVar
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import time

from dotenv import load_dotenv
import httpx

from evals.stage_coverage import DATA, read_file
from evals.stage_run import save, select_tasks, send_scores
from evals.stage_score import score
from fact_agent.langfuse_client import flush
from fact_agent.llm import CHAT_URL, MODEL, NeuralDeep, StageError
from fact_agent.pipeline import run
from fact_agent.settings import DEFAULT_WEB_HOSTS, MAX_ROUNDS, registry
from fact_agent.yandex import SEARCH_URL, Yandex

CURRENT_TASK = ContextVar("task_id", default=None)


def now():
    return datetime.now(timezone.utc).isoformat()


class Meter(httpx.AsyncClient):
    """Reserve synchronously after pacing and before dispatch. Uncertain charges stay reserved."""
    def __init__(self, path, max_searches, max_llm_rub, rates, **kwargs):
        super().__init__(timeout=20, follow_redirects=False, **kwargs)
        self.path = path
        self.max_searches = max_searches
        self.max_llm_rub = max_llm_rub
        self.rates = rates
        self.halt = None
        self.resume_at = {SEARCH_URL: 0., CHAT_URL: 0.}
        self.calls = json.loads(path.read_text()) if path.exists() else []

    def price(self, inputs, outputs):
        return (inputs * self.rates[0] + outputs * self.rates[1]) / 1e6

    async def post(self, url, **kwargs):
        # Multiple workers can wake together after a 429, after they have
        # already left the search adapter's rate lock. Recheck before dispatch.
        while not self.halt and (delay := self.resume_at.get(url, 0) - time.monotonic()) > 0:
            await asyncio.sleep(delay)
        if self.halt:
            raise StageError(self.halt)
        row = dict(task_id=CURRENT_TASK.get(), started=now(), status="pending")
        if url == SEARCH_URL:
            self.resume_at[url] = time.monotonic() + 1.1
            row.update(api="yandex")
            if sum(c["api"] == "yandex" for c in self.calls) >= self.max_searches:
                self.halt = "search_cap"
        elif url == CHAT_URL:
            payload = kwargs["json"]
            # Reserve one token per byte plus template overhead, ignore cache discounts.
            reserve = self.price(1024 + len(json.dumps(payload, ensure_ascii=False).encode()), payload["max_tokens"])
            row.update(api="llm", stage=payload["response_format"]["json_schema"]["name"], rub=reserve)
            if reserve + sum(c.get("rub", 0) for c in self.calls) > self.max_llm_rub:
                self.halt = "llm_cap"
        else:
            raise ValueError("unmetered endpoint")
        if self.halt:
            raise StageError(self.halt)
        self.calls.append(row)
        save(self.path, self.calls)
        start = time.monotonic()
        try:
            response = await super().post(url, **kwargs)
            row.update(status=response.status_code)
            if response.status_code in (401, 402, 403):
                self.halt = "provider_rejected"
            if response.status_code == 429:
                retry = response.headers.get("Retry-After", "")
                seconds = max(30, int(retry)) if retry.isdecimal() and len(retry) <= 6 else 30
                self.resume_at[url] = time.monotonic() + seconds
                if sum(c["status"] == 429 and c["api"] == row["api"] for c in self.calls[-20:]) >= 3:
                    self.halt = "rate_limit"
            if url == CHAT_URL and response.is_success:
                try:
                    usage = response.json()["usage"]
                    n, m = usage["prompt_tokens"], usage["completion_tokens"]
                    if type(n) is int and type(m) is int and min(n, m) >= 0:
                        row.update(inputs=n, outputs=m, rub=self.price(n, m))
                except (KeyError, ValueError, TypeError):
                    pass
            return response
        except httpx.RequestError as exc:
            row["status"] = type(exc).__name__
            raise
        finally:
            row["ms"] = round(1000 * (time.monotonic() - start))
            save(self.path, self.calls)


async def batch(args):
    raw = read_file(DATA / "live.jsonl", args.ref)
    tasks = select_tasks(raw, args.split, None)
    hosts = registry("WEB_HOSTS", ",".join(DEFAULT_WEB_HOSTS))
    if not hosts or not all(os.getenv(k) for k in ("NEURALDEEP_API_KEY", "YANDEX_API_KEY")):
        raise ValueError("Missing Web hosts or API keys")
    out = Path(".scratch/golden-runs") / args.name
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    async with httpx.AsyncClient(timeout=15) as check:
        r = await check.get("https://api.neuraldeep.ru/v1/models",
                            headers={"Authorization": "Bearer " + os.environ["NEURALDEEP_API_KEY"]})
        r.raise_for_status()
        price = next(e["pricing"] for e in r.json()["data"] if e["id"] == MODEL)
        rates = [price["input_per_1m"], price["output_per_1m"]]
        if price["currency"] != "RUB" or price["unit"] != "token" or not all(v > 0 for v in rates):
            raise ValueError("Check pricing")
    manifest = dict(live_sha256=sha256(raw.encode()).hexdigest(), model=MODEL, hosts=hosts,
                    max_rounds=MAX_ROUNDS, ids=[t["id"] for t in tasks], rates=rates,
                    code={p.name:sha256(p.read_bytes()).hexdigest() for p in Path("fact_agent").glob("*.py")},
                    **vars(args))
    path = out / "manifest.json"
    if (path.exists() and json.loads(path.read_text()) != manifest or not path.exists() and any(out.iterdir())):
        raise ValueError("Run configuration changed")
    save(path, manifest)
    pending = iter(t for t in tasks if not (out / (t["id"]+".json")).exists())
    async with Meter(out/"calls.json", args.max_searches, args.max_llm_rub, rates) as http:
        llm = NeuralDeep(http, os.environ["NEURALDEEP_API_KEY"])
        web = Yandex(http, os.environ["YANDEX_API_KEY"], os.getenv("YANDEX_FOLDER_ID"), set(hosts))

        async def worker():
            while not http.halt and (task := next(pending, None)):
                CURRENT_TASK.set(task["id"])
                start = time.monotonic()
                try:
                    result = await run(task["text"], llm, web, published_at=task.get("published_at"),
                                       task_id=task["id"], capture_excerpts=True)
                except Exception as exc:
                    result = dict(status="incomplete", reason=type(exc).__name__, cards=[])
                result["elapsed_ms"] = round(1000 * (time.monotonic() - start))
                save(out / (task["id"] + ".json"), result)
                send_scores(result.get("langfuse_trace_id"), score([task], out))
                print(now(), task["id"], result["status"], len(http.calls), flush=True)
        await asyncio.gather(*(worker() for _ in range(args.jobs)))
        print(now(), http.halt or "finished")
    metrics = score(tasks, out)
    save(out / "metrics.json", metrics)
    return 2 if http.halt or metrics["tasks"]["missing_ids"] else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("ref", "name"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument("--split", choices=("dev", "test"), required=True)
    parser.add_argument("--max-searches", type=int, required=True)
    parser.add_argument("--max-llm-rub", type=float, required=True)
    parser.add_argument("--jobs", type=int, choices=range(1, 9), default=3)
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", args.name) or not (args.max_searches > 0 and 0 < args.max_llm_rub < float("inf")):
        parser.error("Use a simple run name and positive limits")
    load_dotenv(Path(".env"))
    try:
        return asyncio.run(batch(args))
    finally:
        flush()


if __name__ == "__main__":
    raise SystemExit(main())
