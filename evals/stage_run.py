"""Run selected Golden v2 texts through the live web pipeline and score saved reports.

python -m evals.stage_run --ref origin/review/golden-eval-v2-artifacts \
    --split dev --ids pv2_066 pv2_079 web_01e27d69f130b9 --name dev-smoke
"""
import argparse
import asyncio
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sys
import time

import httpx
from dotenv import load_dotenv

from evals.stage_coverage import DATA, read_file
from evals.stage_score import score
from fact_agent.langfuse_client import client, flush
from fact_agent.llm import MODEL, NeuralDeep
from fact_agent.pipeline import run
from fact_agent.settings import DEFAULT_WEB_HOSTS, MAX_ROUNDS, registry
from fact_agent.yandex import Yandex


def select_tasks(raw, split, ids):
    tasks = [json.loads(line) for line in raw.splitlines() if line.strip()]
    candidates = [t for t in tasks if t["split"] == split and t["annotation"]["status"] in ("labeled", "checked")]
    by_id = {t["id"]: t for t in candidates}
    if not by_id or len(by_id) != len(candidates) or any(not re.fullmatch(r"[a-z0-9_]+", k) for k in by_id):
        raise ValueError("Нет заданий или неверные идентификаторы")
    if ids and (set(ids) - by_id.keys() or len(set(ids)) != len(ids)):
        raise ValueError("Повтор ID или нет такого задания в выбранной части набора")
    return [by_id[key] for key in ids] if ids else candidates


def save(path, data):
    tmp = path.with_suffix(".pending")
    with os.fdopen(os.open(tmp, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600), "w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)
    tmp.replace(path)


def send_scores(trace_id, result):
    if not trace_id:
        return
    signals = {
        "exact-span-recall": result["extraction"]["exact_span"]["recall"],
        "kind-accuracy": result["kind"]["accuracy"],
        "known-url-top5": result["known_sources"]["raw_top5"],
        "known-quote-in-window": result["known_sources"]["gold_quote_in_saved_window"],
        "html-anchor-given-snippet": result["web"]["html_anchor_given_snippet"],
        "verdict-accuracy": result["fact_verdict"]["accuracy"],
    }
    try:
        sdk = client()
        if sdk:
            for name, r in signals.items():
                if r["total"]:
                    sdk.create_score(trace_id=trace_id, name=name, value=float(r["rate"]),
                                     comment=f'{r["n"]}/{r["total"]} · Golden v2')
    except Exception as exc:
        print(f"Langfuse scores unavailable ({type(exc).__name__})", file=sys.stderr)


async def evaluate(tasks, out, hosts):
    async with httpx.AsyncClient(timeout=20, follow_redirects=False) as http:
        llm = NeuralDeep(http, os.environ["NEURALDEEP_API_KEY"])
        web = Yandex(http, os.environ["YANDEX_API_KEY"], os.getenv("YANDEX_FOLDER_ID"), set(hosts))
        for task in tasks:
            path = out / (task["id"] + ".json")
            if path.exists():
                continue
            start = time.monotonic()
            # Neither gold claims nor evidence are passed to the agent.
            report = await run(task["text"], llm, web, published_at=task.get("published_at"),
                               task_id=task["id"], capture_excerpts=True)
            report["elapsed_ms"] = round((time.monotonic() - start) * 1000)
            save(path, report)
            trace_id = report.get("langfuse_trace_id")
            send_scores(trace_id, score([task], out))
            print(task["id"], report["status"], trace_id or "no-trace", file=sys.stderr, flush=True)
            # Do not keep spending the rest of the batch on rejected credentials.
            if (report.get("reason") or "").startswith("neuraldeep_") or any(
                (c.get("gap") or "").startswith("neuraldeep_http_") or
                any(s.get("operation") == "search" and s["status"] in ("http_401", "http_403", "http_429")
                    for b in c["trace"] for s in b["steps"]) for c in report["cards"]
            ):
                print("Серия остановлена после ошибки API", file=sys.stderr)
                break


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ref", help="Git ref с Golden v2. Без него читается рабочее дерево.")
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--name", required=True, help="Имя нового прогона или продолжение того же прогона")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--ids", nargs="+", help="Только перечисленные задания")
    group.add_argument("--all", action="store_true", help="Запустить весь выбранный split через платные API")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", args.name):
        parser.error("В имени прогона разрешены буквы a-z, цифры, дефис и подчёркивание")
    load_dotenv(Path(".env"))
    hosts = registry("WEB_HOSTS", ",".join(DEFAULT_WEB_HOSTS))
    if not (os.getenv("NEURALDEEP_API_KEY") and os.getenv("YANDEX_API_KEY") and hosts):
        parser.error("Нужны ключи NeuralDeep и Yandex, а также непустой список сайтов")
    try:
        raw = read_file(DATA / "live.jsonl", args.ref)
        tasks = select_tasks(raw, args.split, args.ids)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    out = Path(".scratch/golden-runs") / args.name
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    manifest = {"live_sha256": sha256(raw.encode()).hexdigest(), "split": args.split, "model": MODEL,
                "hosts": hosts, "max_rounds": MAX_ROUNDS, "ids": [task["id"] for task in tasks]}
    config = out / "manifest.json"
    if (config.exists() and json.loads(config.read_text(encoding="utf-8")) != manifest
            or not config.exists() and any(out.iterdir())):
        parser.error("Для других настроек или данных задайте новое имя прогона")
    save(config, manifest)
    try:
        asyncio.run(evaluate(tasks, out, hosts))
    finally:
        flush()
    results = score(tasks, out)
    save(out / "metrics.json", results)
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return 2 if results["tasks"]["missing_ids"] or results["tasks"]["status"]["completed"] < len(tasks) else 0


if __name__ == "__main__":
    sys.exit(main())
