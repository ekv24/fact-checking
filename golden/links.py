"""Проверка ссылок датасета: страница существует и похожа на документ, а не на заглушку."""
import asyncio
import re
from urllib.parse import urlsplit

import httpx

SOFT_404 = re.compile(
    r"страница не найдена|страницы не существует|ошибка 404|page not found|404 not found", re.IGNORECASE)
USER_AGENT = "Mozilla/5.0 (fact-checking course project; dataset link check)"


def looks_like_document(url):
    """Корень сайта или раздел без пути не подходит как ссылка на доказательство."""
    parts = urlsplit(url)
    return bool(parts.path.strip("/") or parts.query)


async def check_one(http, url):
    row = {"url": url, "status": None, "final_url": None, "verdict": "ok", "detail": None}
    if not looks_like_document(url):
        return dict(row, verdict="not_a_document", detail="ссылка ведёт на главную страницу")
    try:
        response = await http.get(url)
    except httpx.HTTPError as exc:
        return dict(row, verdict="unreachable", detail=type(exc).__name__)
    row.update(status=response.status_code, final_url=str(response.url))
    if response.status_code >= 400 and response.status_code not in (404, 410):
        return dict(row, verdict="unreachable", detail=f"HTTP {response.status_code}")
    if response.status_code in (404, 410):
        return dict(row, verdict="dead", detail=f"HTTP {response.status_code}")
    content_type = response.headers.get("content-type", "")
    if "html" in content_type and SOFT_404.search(response.text[:20000]):
        return dict(row, verdict="dead", detail="страница-заглушка 404")
    if response.history and not looks_like_document(str(response.url)):
        return dict(row, verdict="dead", detail="переадресация на главную")
    return row


async def check_all(urls, concurrency=5, timeout=20):
    limits = asyncio.Semaphore(concurrency)
    async with httpx.AsyncClient(timeout=timeout, follow_redirects=True,
                                 headers={"User-Agent": USER_AGENT}) as http:
        async def guarded(url):
            async with limits:
                return await check_one(http, url)
        return await asyncio.gather(*(guarded(url) for url in dict.fromkeys(urls)))
