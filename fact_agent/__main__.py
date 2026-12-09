import argparse
import asyncio
from datetime import date
import json
import os
from pathlib import Path
import re
import sys

import httpx
from dotenv import load_dotenv
from telethon import errors

from .llm import NeuralDeep
from .pipeline import run
from .settings import DEFAULT_WEB_HOSTS
from .telegram import Telegram
from .yandex import Yandex


def registry(key, default=""):
    values = (v.strip().lower() for v in os.getenv(key, default).split(","))
    return list(dict.fromkeys(v for v in values if v))


async def main():
    parser = argparse.ArgumentParser(description="Проверка тезисов российской новости")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("telegram-login", help="интерактивный вход в локальную сессию")
    check = commands.add_parser("check", help="проверить текст и вывести карточки JSON")
    source = check.add_mutually_exclusive_group(required=True)
    source.add_argument("--text")
    source.add_argument("--file", type=Path, help="текстовый файл UTF-8")
    check.add_argument("--published-at", type=date.fromisoformat, help="дата новости YYYY-MM-DD")
    check.add_argument("--with-telegram", action="store_true", help="включить вторую обязательную ветку поиска")
    args = parser.parse_args()
    load_dotenv(Path(".env"))
    telegram = None
    if args.command == "telegram-login" or args.with_telegram:
        channels = [v.removeprefix("@") for v in registry("TELEGRAM_CHANNELS")]
        if any(not re.fullmatch(r"[a-z][a-z0-9_]{3,31}", v) for v in channels):
            parser.error("В TELEGRAM_CHANNELS ожидаются публичные имена каналов")
        telegram = Telegram(os.getenv("TELEGRAM_API_ID"), os.getenv("TELEGRAM_API_HASH"),
                            channels, set(registry("TELEGRAM_APPROVED_IDS")))
    try:
        if args.command == "telegram-login":
            telegram.client = telegram.make_client()
            await telegram.client.start()
            print("Локальная сессия Telegram авторизована.")
            return 0
        text = args.file.read_text(encoding="utf-8-sig") if args.file else args.text
        async with httpx.AsyncClient(timeout=20, follow_redirects=False) as http:
            llm = NeuralDeep(http, os.getenv("NEURALDEEP_API_KEY"))
            web = Yandex(http, os.getenv("YANDEX_API_KEY"), os.getenv("YANDEX_FOLDER_ID"),
                         set(registry("WEB_HOSTS", ",".join(DEFAULT_WEB_HOSTS))))
            report = await run(text, llm, web, telegram,
                               args.published_at.isoformat() if args.published_at else None)
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return 0 if report["status"] == "completed" else 2
    except (OSError, ValueError, errors.RPCError) as exc:
        parser.exit(2, f"Ошибка запуска: {exc}\n")
    finally:
        if telegram is not None:
            await telegram.close()


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
