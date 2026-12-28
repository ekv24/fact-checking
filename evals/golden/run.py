"""Прогон агента на голден-сете и подсчёт метрик.

    python -m evals.golden.run data/golden/v1/pilot_v2.jsonl --name v0 --split dev --limit 20
    python -m evals.golden.run data/golden/v1/pilot_v2.jsonl --name v0 --score-only

Ответы агента сохраняются в .scratch/golden-runs/<name>/, повторный запуск пропускает готовые задания.
Метрики пишутся в reports/golden-eval/<name>/.
"""
import argparse
import asyncio
import csv
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from golden.io import load_tasks
from .score import score_task, summarize

RUNS = Path(".scratch/golden-runs")
REPORTS = Path("reports/golden-eval")


async def run_agent(tasks, out_dir, with_telegram):
    import httpx
    from fact_agent.__main__ import registry
    from fact_agent.llm import NeuralDeep
    from fact_agent.pipeline import run
    from fact_agent.settings import DEFAULT_WEB_HOSTS
    from fact_agent.yandex import Yandex
    telegram = None
    if with_telegram:
        from fact_agent.telegram import Telegram
        telegram = Telegram(os.getenv("TELEGRAM_API_ID"), os.getenv("TELEGRAM_API_HASH"),
                            [v.removeprefix("@") for v in registry("TELEGRAM_CHANNELS")],
                            set(registry("TELEGRAM_APPROVED_IDS")))
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        async with httpx.AsyncClient(timeout=20, follow_redirects=False) as http:
            llm = NeuralDeep(http, os.getenv("NEURALDEEP_API_KEY"))
            web = Yandex(http, os.getenv("YANDEX_API_KEY"), os.getenv("YANDEX_FOLDER_ID"),
                         set(registry("WEB_HOSTS", ",".join(DEFAULT_WEB_HOSTS))))
            for number, task in enumerate(tasks, 1):
                path = out_dir / f"{task.id}.json"
                if path.exists():
                    continue
                report = await run(task.text, llm, web, telegram, task.published_at)
                path.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
                print(f"[{number}/{len(tasks)}] {task.id}: {report['status']}")
    finally:
        if telegram is not None:
            await telegram.close()


def score(tasks, out_dir, report_dir):
    rows, extra, missing_ids = [], 0, []
    saved_rows = []
    for task in tasks:
        path = out_dir / f"{task.id}.json"
        if path.is_file():
            output = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(output, dict) or not isinstance(output.get("cards"), list):
                raise ValueError(f"Некорректный отчёт агента: {path}")
            task_rows, task_extra = score_task(task, output)
            saved_rows.extend(task_rows)
        else:
            # Count every reference claim, even when the whole response is absent.
            missing_ids.append(task.id)
            task_rows, task_extra = score_task(task, {"cards": []})
        rows += task_rows
        extra += task_extra
    metrics = dict(summarize(rows, extra), tasks_selected=len(tasks),
                   tasks_scored=len(tasks) - len(missing_ids), tasks_without_run=len(missing_ids),
                   missing_ids=missing_ids, coverage="partial" if missing_ids else "complete")
    if missing_ids and saved_rows:
        metrics["saved_only"] = summarize(saved_rows, extra)
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
                                             encoding="utf-8")
    if rows:
        with (report_dir / "claims.csv").open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return metrics


def main():
    load_dotenv(Path(".env"))
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+", help="файлы голден-сета")
    parser.add_argument("--name", required=True, help="имя прогона, например v0-dev")
    parser.add_argument("--split", choices=["dev", "test"])
    parser.add_argument("--limit", type=int)
    parser.add_argument("--with-telegram", action="store_true")
    parser.add_argument("--score-only", action="store_true", help="только пересчитать метрики")
    args = parser.parse_args()
    tasks = [t for path in args.files for t in load_tasks(path) if t.annotation.status in ("labeled", "checked")]
    tasks = [t for t in tasks if not args.split or t.split == args.split][:args.limit]
    out_dir = RUNS / args.name
    if not tasks:
        parser.error("В выборке нет размеченных заданий.")
    if args.score_only and not any((out_dir / f"{t.id}.json").exists() for t in tasks):
        parser.error("Для выбранных заданий нет сохранённых ответов.")
    if not args.score_only:
        required = ("NEURALDEEP_API_KEY", "YANDEX_API_KEY")
        missing = [k for k in required if not os.getenv(k)]
        if missing:
            parser.error("Отсутствуют настройки для живого прогона: " + ", ".join(missing))
        asyncio.run(run_agent(tasks, out_dir, args.with_telegram))
    metrics = score(tasks, out_dir, REPORTS / args.name)
    if metrics["tasks_without_run"]:
        print(f"Неполный прогон. Получено {metrics['tasks_scored']} из {len(tasks)} ответов. "
              "В основных метриках пропуски учтены как ошибки.", file=sys.stderr)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
