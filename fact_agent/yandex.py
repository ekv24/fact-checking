import asyncio
import base64
from dataclasses import dataclass
from io import BytesIO
import json
from time import monotonic
from urllib.parse import urldefrag, urljoin, urlsplit
from xml.etree import ElementTree

import httpx
from pypdf import PdfReader
from pypdf.errors import PyPdfError

from .cache import AsyncLRU
from .contracts import Candidate, SearchResult
from .excerpts import parse_html, select_excerpt


SEARCH_URL = "https://searchapi.api.cloud.yandex.net/v2/web/search"
MAX_BYTES = 4_000_000


def relevant_excerpt(text, queries):
    """Compatibility helper for callers without a search snippet."""
    excerpt, offset, _ = select_excerpt(text, queries=queries)
    return excerpt, offset


@dataclass(frozen=True)
class SearchHit:
    url: str
    title: str
    passages: tuple[str, ...]


def allowed(url, hosts):
    try:
        parts = urlsplit(url)
        return (parts.scheme in {"http", "https"} and parts.hostname in hosts
                and parts.port in {None, 80, 443} and parts.username is None
                and parts.password is None)
    except ValueError:
        return False


def search_hits(payload):
    root = ElementTree.fromstring(base64.b64decode(payload["rawData"], validate=True))
    error = root.find(".//error")
    if error is not None:
        if error.get("code") == "15":  # Яндекс не нашёл документов
            return []
        raise ValueError("yandex_xml_error")
    if root.find(".//response") is None:
        raise ValueError("invalid_xml_response")
    def content(node):
        return ''.join(node.itertext()).strip() if node is not None else ''
    return [SearchHit(doc.findtext("url", ""), content(doc.find('title')),
                      tuple(content(p) for p in doc.findall('./passages/passage') if content(p)))
            for doc in root.findall(".//doc")[:5]]


def search_urls(payload):
    return [hit.url for hit in search_hits(payload)]


class Yandex:
    def __init__(self, http, api_key, folder_id, hosts, *, cache_size=128):
        self.http = http
        self.api_key = api_key
        self.folder_id = folder_id
        self.hosts = hosts
        self.next_query_at = 0.0
        self._search_cache = AsyncLRU(cache_size)
        self._rate_lock = asyncio.Lock()

    async def _fetch_urls(self, payload):
        async with self._rate_lock:
            await asyncio.sleep(max(0, self.next_query_at - monotonic()))
            self.next_query_at = monotonic() + 1.1
        response = await self.http.post(SEARCH_URL, headers={
            "Authorization": f"Api-Key {self.api_key}"}, json=payload)
        response.raise_for_status()
        return tuple(search_hits(response.json()))

    async def read_page(self, url, queries=(), passages=()):
        for _ in range(5):
            if not allowed(url, self.hosts):
                raise ValueError("redirect_outside_registry")
            async with self.http.stream("GET", url, follow_redirects=False) as response:
                if response.is_redirect:
                    url = urljoin(url, response.headers["location"])
                    continue
                response.raise_for_status()
                mime = response.headers.get("content-type", "").lower()
                blob = bytearray()
                async for chunk in response.aiter_bytes(chunk_size=65536):
                    blob.extend(chunk)
                    if len(blob) > MAX_BYTES:
                        raise ValueError("page_too_large")
            if "pdf" in mime or blob.startswith(b"%PDF"):
                scope = 'pdf_first_10_pages'
                reader = PdfReader(BytesIO(blob))
                paragraphs = []
                for page in reader.pages[:10]:
                    paragraphs.append(page.extract_text() or "")
                text = "\n".join(paragraphs)
            elif "html" in mime:
                text, scope = parse_html(bytes(blob), passages, queries)
            else:
                raise ValueError("unsupported_content_type")
            if not text.strip():
                raise ValueError("empty_document")
            url = urldefrag(url).url
            excerpt, offset, info = select_excerpt(text, passages, queries)
            info.update(parser_scope=scope, document_chars=len(text))
            return Candidate(id=url, source_id=urlsplit(url).hostname, url=url, text=excerpt,
                             text_offset=offset, excerpt_info=info)
        raise ValueError("redirect_limit")

    async def search(self, queries, limit, seen):
        result = SearchResult()
        if not (self.api_key and self.hosts):
            result.steps.append({"branch": "yandex", "status": "not_configured"})
            return result
        pending = {}
        for query in queries:
            step = {"branch": "yandex", "query": query, "operation": "search"}
            try:
                payload = {"responseFormat": "FORMAT_XML",
                           "query": {"searchType": "SEARCH_TYPE_RU", "queryText": query}}
                if self.folder_id:
                    payload["folderId"] = self.folder_id
                key = json.dumps(payload, sort_keys=True, ensure_ascii=False)
                hits, step["cache"] = await self._search_cache.get(key, self._fetch_urls, payload)
                matches = []
                for hit in hits:
                    if allowed(hit.url, self.hosts):
                        url = urldefrag(hit.url).url
                        matches.append(url)
                        entry = pending.setdefault(url, {'passages': [], 'queries': []})
                        entry['passages'].extend(p for p in hit.passages if p not in entry['passages'])
                        if query not in entry['queries']:
                            entry['queries'].append(query)
                step.update(status="ok" if matches else ("filtered" if hits else "empty"),
                            returned=len(hits), matched=matches,
                            hits=[dict(url=h.url, title=h.title, passages=list(h.passages)) for h in hits])
            except httpx.HTTPStatusError as exc:
                step.update(status=f"http_{exc.response.status_code}")
            except (httpx.RequestError, ElementTree.ParseError, ValueError, TypeError, KeyError):
                step.update(status="search_error")
            result.steps.append(step)
        picked = [url for url in pending if url not in seen][:limit]
        for url in picked:
            step = {"branch": "yandex", "operation": "read", "url": url}
            try:
                seen.add(url)
                candidate = await self.read_page(url, pending[url]['queries'], pending[url]['passages'])
                seen.add(candidate.id)
                result.candidates.append(candidate)
                step.update(status="ok", candidate_id=candidate.id, excerpt=candidate.excerpt_info)
            except httpx.HTTPStatusError as exc:
                step.update(status=f"http_{exc.response.status_code}")
            except (httpx.RequestError, PyPdfError, ValueError, KeyError, OSError):
                step.update(status="read_error")
            result.steps.append(step)
        return result
