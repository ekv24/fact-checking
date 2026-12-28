"""CLI для подготовки голден-сета. Запуск из корня репозитория: python -m golden <команда>."""
import argparse
import asyncio
import json
import os
from pathlib import Path
import sys

from dotenv import load_dotenv

from .io import load_tasks, read_jsonl, write_jsonl

PILOT = Path("data/pilot_v2/data")
GOLDEN = Path("data/golden")
SOURCES = Path("data/sources")


def load_json(path, default):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def save_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def merge_raw(path, rows):
    """Добавляет новые записи, не перезаписывая уже собранные (id стабилен для URL и поста)."""
    old = read_jsonl(path) if Path(path).exists() else []
    known = {row["id"] for row in old}
    added = []
    for row in rows:
        if row["id"] not in known:
            added.append(row)
            known.add(row["id"])
    write_jsonl(path, old + added)
    return len(added), len(old) + len(added)


def registry_hosts():
    return {row["host"] for row in load_json(SOURCES / "registry.json", {"web": []})["web"]}


def pilot_urls():
    urls = [doc["url"] for doc in read_jsonl(PILOT / "corpus.jsonl")]
    return urls + [item["url"] for item in read_jsonl(PILOT / "news.jsonl")]


async def cmd_links(args):
    from .links import check_all
    urls = pilot_urls()
    for path in args.golden:
        urls += [e.url for t in load_tasks(path) for c in t.claims for e in c.evidence]
    report = await check_all(urls)
    save_json(args.report, report)
    bad = {r["url"]: f"{r['verdict']}: {r['detail']}" for r in report if r["verdict"] in ("dead", "not_a_document")}
    for row in report:
        print(f"{row['verdict']:15} {row['status'] or '-':>4}  {row['url']}")
    print(f"\nВсего {len(report)}, проблемных {len(bad)}. Отчёт: {args.report}")
    if args.update_dead and bad:
        dead = load_json(SOURCES / "known_dead.json", {})
        dead.update({url: reason for url, reason in bad.items() if url not in dead})
        save_json(SOURCES / "known_dead.json", dead)
        print("Добавлено в data/sources/known_dead.json")


def cmd_migrate_pilot(args):
    from .migrate import migrate
    from .stats import summarize
    tasks = migrate(read_jsonl(PILOT / "claims.jsonl"), read_jsonl(PILOT / "corpus.jsonl"),
                    read_jsonl(PILOT / "news.jsonl"), load_json(SOURCES / "known_dead.json", {}))
    write_jsonl(args.out, tasks)
    print(json.dumps(summarize(tasks, registry_hosts()), ensure_ascii=False, indent=2))


async def cmd_collect_web(args):
    from .collect import fetch_web
    registry = load_json(SOURCES / "registry.json", {"web": []})
    outlets = {row["host"]: row["publisher"] for row in registry["web"]}
    urls = [line.split()[0] for line in Path(args.urls).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.startswith("#")]
    rows, errors = await fetch_web(urls, outlets, set(outlets))
    added, total = merge_raw(args.out, rows)
    for error in errors:
        print("ошибка:", error)
    outside = [r["url"] for r in rows if not r["in_registry"]]
    if outside:
        print("Вне реестра источников (проверьте, нужны ли они):", *outside, sep="\n  ")
    print(f"Добавлено {added}, всего {total}: {args.out}")


async def cmd_collect_telegram(args):
    from fact_agent.telegram import Telegram
    from .collect import fetch_telegram
    registry = load_json(SOURCES / "registry.json", {"telegram": []})
    channels = args.channels or [row["channel"] for row in registry["telegram"] if "claims" in row["roles"]]
    telegram = Telegram(os.getenv("TELEGRAM_API_ID"), os.getenv("TELEGRAM_API_HASH"), channels, set())
    client = telegram.make_client()
    await client.connect()
    try:
        if not await client.is_user_authorized():
            sys.exit("Сначала выполните python -m fact_agent telegram-login")
        rows, errors = await fetch_telegram(client, channels, args.per_channel)
    finally:
        await client.disconnect()
    added, total = merge_raw(args.out, rows)
    for error in errors:
        print("ошибка:", error)
    print(f"Добавлено {added}, всего {total}: {args.out}")


async def cmd_draft(args):
    import httpx
    from fact_agent.llm import NeuralDeep
    from .draft import draft_news
    from .sheet import read_sheet, write_sheet
    news = [row for path in args.raw for row in read_jsonl(path)]
    rows = read_sheet(args.sheet) if Path(args.sheet).exists() else []
    done = {row["task_id"] for row in rows}
    todo = [item for item in news if item["id"] not in done][:args.limit]
    async with httpx.AsyncClient() as http:
        llm = NeuralDeep(http, os.getenv("NEURALDEEP_API_KEY"))
        for item in todo:
            new_rows, error = await draft_news(llm, item)
            if error:
                print(f"{item['id']}: {error}")
            rows += new_rows
            write_sheet(args.sheet, rows)  # сохраняем после каждой новости, чтобы не терять оплаченные ответы
    print(f"Черновиков: {len(todo)}, строк в таблице: {len(rows)}: {args.sheet}")


def cmd_build(args):
    from .sheet import build_tasks, read_sheet
    from .stats import summarize
    news = {row["id"]: row for path in args.raw for row in read_jsonl(path)}
    tasks, problems = build_tasks(read_sheet(args.sheet), news)
    write_jsonl(args.out, tasks)
    for problem in problems:
        print("проблема:", problem)
    print(json.dumps(summarize(tasks, registry_hosts()), ensure_ascii=False, indent=2))


def cmd_stats(args):
    from .stats import summarize
    tasks = [task for path in args.files for task in load_tasks(path)]
    print(json.dumps(summarize(tasks, registry_hosts()), ensure_ascii=False, indent=2))


def main():
    load_dotenv(Path(".env"))
    parser = argparse.ArgumentParser(prog="python -m golden", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    links = commands.add_parser("links", help="проверить ссылки pilot_v2 и голден-сета")
    links.add_argument("--golden", nargs="*", default=[], help="файлы голден-сета с доказательствами")
    links.add_argument("--report", default=str(SOURCES / "link_report.json"))
    links.add_argument("--update-dead", action="store_true", help="дописать мёртвые ссылки в known_dead.json")
    migrate = commands.add_parser("migrate-pilot", help="перенести pilot_v2 в формат голден-сета")
    migrate.add_argument("--out", default=str(GOLDEN / "v1" / "pilot_v2.jsonl"))
    web = commands.add_parser("collect-web", help="скачать полные тексты статей по списку URL")
    web.add_argument("--urls", required=True, help="текстовый файл: один URL в строке")
    web.add_argument("--out", default=str(GOLDEN / "raw" / "web.jsonl"))
    tg = commands.add_parser("collect-telegram", help="выгрузить посты каналов из реестра")
    tg.add_argument("--per-channel", type=int, default=50)
    tg.add_argument("--channels", nargs="*", help="по умолчанию каналы с ролью claims")
    tg.add_argument("--out", default=str(GOLDEN / "raw" / "telegram.jsonl"))
    draft = commands.add_parser("draft", help="выделить тезисы LLM и дописать в таблицу разметки")
    draft.add_argument("--raw", nargs="+", required=True)
    draft.add_argument("--sheet", default=str(GOLDEN / "annotation.csv"))
    draft.add_argument("--limit", type=int, default=50)
    build = commands.add_parser("build", help="собрать размеченные задания из таблицы")
    build.add_argument("--sheet", default=str(GOLDEN / "annotation.csv"))
    build.add_argument("--raw", nargs="+", required=True)
    build.add_argument("--out", default=str(GOLDEN / "v1" / "news.jsonl"))
    stats = commands.add_parser("stats", help="сводка и проверка файлов голден-сета")
    stats.add_argument("files", nargs="+")
    args = parser.parse_args()
    handler = globals()["cmd_" + args.command.replace("-", "_")]
    result = handler(args)
    if asyncio.iscoroutine(result):
        asyncio.run(result)


if __name__ == "__main__":
    main()
