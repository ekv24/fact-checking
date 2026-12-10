"""Сбор сырых новостей: полные тексты веб-страниц и посты Telegram-каналов из реестра."""
from datetime import datetime, timezone
from hashlib import sha1
import io
import re
from urllib.parse import urlsplit

from bs4 import BeautifulSoup
import httpx
from pypdf import PdfReader

from fact_agent.excerpts import parse_html

from .links import USER_AGENT

DATE_META = ("article:published_time", "datePublished", "pubdate", "date")


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def published_at(html):
    soup = BeautifulSoup(html, "html.parser")
    for name in DATE_META:
        tag = soup.find("meta", attrs={"property": name}) or soup.find("meta", attrs={"name": name}) \
            or soup.find(attrs={"itemprop": name})
        value = tag and (tag.get("content") or tag.get("datetime"))
        if value and re.match(r"\d{4}-\d{2}-\d{2}", value):
            return value[:10]
    return None


def page_text(blob, content_type):
    if "pdf" in content_type or blob.startswith(b"%PDF"):
        reader = PdfReader(io.BytesIO(blob))
        return "\n".join(page.extract_text() or "" for page in reader.pages[:10]), "pdf_first_10_pages", None
    html = blob.decode("utf-8", errors="replace")
    text, scope = parse_html(html)
    return text, scope, published_at(html)


async def fetch_web(urls, outlets, hosts, timeout=20):
    """urls — список ссылок на статьи. Возвращает (записи, ошибки)."""
    rows, errors = [], []
    async with httpx.AsyncClient(timeout=timeout, follow_redirects=True,
                                 headers={"User-Agent": USER_AGENT}) as http:
        for url in dict.fromkeys(urls):
            host = urlsplit(url).hostname or ""
            try:
                response = await http.get(url)
                response.raise_for_status()
                text, scope, date = page_text(response.content, response.headers.get("content-type", ""))
            except (httpx.HTTPError, ValueError) as exc:
                errors.append({"url": url, "error": type(exc).__name__})
                continue
            if len(text) < 200:
                errors.append({"url": url, "error": "too_short_text"})
                continue
            rows.append({
                "id": "web_" + sha1(url.encode()).hexdigest()[:10], "kind": "web", "url": url,
                "outlet": outlets.get(host, host), "in_registry": host in hosts, "published_at": date,
                "fetched_at": now(), "scope": scope, "text": text[:16000],
            })
    return rows, errors


async def fetch_telegram(client, channels, per_channel, min_chars=120):
    """Последние посты каналов без пересылок. client — авторизованный Telethon-клиент."""
    rows, errors = [], []
    for name in channels:
        try:
            entity = await client.get_entity(name)
            async for message in client.iter_messages(entity, limit=per_channel):
                if message.fwd_from or not message.message or len(message.message) < min_chars:
                    continue
                rows.append({
                    "id": f"tg_{name}_{message.id}", "kind": "telegram", "url": f"https://t.me/{name}/{message.id}",
                    "outlet": f"@{name}", "in_registry": True, "published_at": message.date.date().isoformat(),
                    "fetched_at": now(), "scope": "telegram_post", "text": message.message[:16000],
                })
        except Exception as exc:  # noqa: BLE001 — канал недоступен, продолжаем с остальными
            errors.append({"channel": name, "error": type(exc).__name__})
    return rows, errors
