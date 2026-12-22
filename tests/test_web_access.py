import unittest
from unittest.mock import AsyncMock, patch

import httpx

from fact_agent.yandex import MAX_BYTES, SearchHit, Yandex


FIRST = "https://first.example/"
OTHER = "https://other.example/"
THIRD = "https://third.example/"
HOSTS = {"first.example", "www.first.example", "other.example", "third.example"}


def html(text):
    return httpx.Response(200, content=f"<html><meta charset=utf-8><body>{text}</body></html>".encode(),
                          headers={"Content-Type": "text/html"})


class PageAccessTests(unittest.IsolatedAsyncioTestCase):
    async def search(self, urls, pages, limit, seen=None):
        self.reads = []

        def handler(request):
            self.assertEqual(request.method, "GET")
            self.assertNotIn("Authorization", request.headers)
            url = str(request.url)
            self.reads.append(url)
            value = pages[url]
            if isinstance(value, Exception):
                raise value
            return value

        hits = [SearchHit(url, "Title", ("A search snippet is not evidence",)) for url in urls]
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            web = Yandex(client, "unused", None, HOSTS)
            web._fetch_urls = AsyncMock(return_value=hits)
            # Test the parser and scheduler without downloading tokenizer data.
            with patch("fact_agent.yandex.select_excerpt",
                       side_effect=lambda text, *_: (text, 0, {"anchor_span": None})):
                return await web.search(["example"], limit, set() if seen is None else seen)

    async def test_last_attempt_can_read_a_different_host_after_failures(self):
        for limit in (3, 4):
            urls = [FIRST + str(i) for i in range(limit)]
            pages = {url: httpx.Response(403) for url in urls}
            pages[OTHER] = html("<article>Readable article</article>")
            seen = set()
            result = await self.search(urls + [OTHER], pages, limit, seen)
            self.assertEqual(self.reads, urls[:-1] + [OTHER])
            self.assertEqual(result.steps[-1]["selection_reason"], "untried_host_after_read_failures")
            self.assertEqual([doc.url for doc in result.candidates], [OTHER])
            self.assertEqual(seen, set(self.reads))
            self.assertNotIn(urls[-1], seen)
            self.assertTrue(result.only_read_failures)

    async def test_www_variant_is_not_a_different_host(self):
        www = FIRST.replace("https://", "https://www.")
        self.assertNotEqual(www, FIRST)
        for failed, same in ((FIRST, www), (www, FIRST)):
            with self.subTest(failed=failed):
                pages = {failed: httpx.Response(403), same: httpx.Response(403), OTHER: html("article")}
                result = await self.search([failed, same, OTHER], pages, 2)
                self.assertEqual(self.reads, [failed, OTHER])
                self.assertEqual(result.steps[-1]["selection_reason"], "untried_host_after_read_failures")

    async def test_first_success_keeps_original_order(self):
        urls = [FIRST, FIRST + "1", FIRST + "2", OTHER]
        pages = {FIRST: httpx.ReadTimeout("private"), urls[1]: html("article"), urls[2]: html("another")}
        result = await self.search(urls, pages, 3)
        self.assertEqual(self.reads, urls[:3])
        self.assertNotIn("selection_reason", result.steps[-1])
        self.assertEqual([c.text for c in result.candidates], ["article", "another"])

    async def test_retry_slot_respects_registry_duplicate_and_seen_filters(self):
        urls = [FIRST, OTHER, FIRST + "2", "https://external.example/", OTHER, THIRD, THIRD + "new"]
        pages = {FIRST: httpx.Response(403), OTHER: httpx.ConnectTimeout("private"),
                 THIRD + "new": html("article")}
        result = await self.search(urls, pages, 3, {THIRD})
        self.assertEqual(self.reads, [FIRST, OTHER, THIRD + "new"])
        self.assertEqual(result.steps[2]["reason"], "connect_timeout")

    async def test_no_alternative_still_tries_original_url_and_preserves_http_status(self):
        urls = [FIRST, FIRST + "1"]
        result = await self.search(urls, {u: httpx.Response(403) for u in urls}, 2)
        self.assertEqual(self.reads, urls)
        self.assertEqual(result.steps[-1]["status"], "http_403")
        self.assertNotIn("selection_reason", result.steps[-1])

    async def test_block_pages_do_not_become_evidence(self):
        for page, reason in [
            ('<script>captcha()</script><noscript>Enable JavaScript</noscript>', "access_challenge"),
            ('<h1>Подтвердите, что вы не робот</h1><p>Продолжить</p>', "access_challenge"),
            ('<h1>Доступ к сайту first.example запрещён</h1><p>Request ID</p>', "access_denied"),
            ('<h1>Access denied</h1><p>Details</p>', "access_denied"),
            ('<div></div>', "empty_document"),
        ]:
            with self.subTest(reason=reason):
                result = await self.search([FIRST], {FIRST: html(page)}, 1)
                self.assertEqual(result.candidates, [])
                self.assertEqual(result.steps[-1]["status"], "read_error")
                self.assertEqual(result.steps[-1]["reason"], reason)

    async def test_captcha_script_alone_does_not_block_an_article(self):
        page = '<article>В статье упоминается CAPTCHA.</article><script>captcha()</script>'
        result = await self.search([FIRST], {FIRST: html(page)}, 1)
        self.assertEqual(result.candidates[0].text, "В статье упоминается CAPTCHA.")

    async def test_tls_and_read_timeout_details_are_sanitized(self):
        pages = {FIRST: httpx.ConnectError("CERTIFICATE_VERIFY_FAILED: private"),
                 OTHER: httpx.ReadTimeout("private")}
        result = await self.search([FIRST, OTHER], pages, 2)
        self.assertEqual([step["reason"] for step in result.steps[1:]], ["tls_certificate_error", "read_timeout"])
        self.assertNotIn("private", str(result.steps))

    async def test_size_and_redirect_errors_stay_rejected(self):
        pages = {FIRST: httpx.Response(302, headers={"location": "https://external.example/a"}),
                 OTHER: httpx.Response(200, content=b"x" * (MAX_BYTES + 1))}
        result = await self.search([FIRST, OTHER], pages, 2)
        self.assertEqual(self.reads, [FIRST, OTHER])
        self.assertEqual(result.candidates, [])
        self.assertEqual([step["reason"] for step in result.steps[1:]], ["redirect_outside_registry", "page_too_large"])
