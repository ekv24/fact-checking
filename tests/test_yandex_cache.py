import asyncio
import base64
import unittest
from unittest.mock import patch

import httpx

from fact_agent.yandex import SEARCH_URL, Yandex


URL = "https://cbr.ru/decision"


def search_response(url=None):
    doc = f"<doc><url>{url}</url></doc>" if url else ""
    xml = f"<yandexsearch><response>{doc}</response></yandexsearch>"
    return httpx.Response(200, json={"rawData": base64.b64encode(xml.encode()).decode()})


class YandexCacheTests(unittest.IsolatedAsyncioTestCase):
    async def test_same_query_one_post_but_each_claim_reads_page(self):
        requests = []

        def server(request):
            requests.append((request.method, str(request.url)))
            if request.method == "POST":
                return search_response(URL)
            return httpx.Response(200, text=f"<article>Версия {len(requests)}</article>",
                                  headers={"Content-Type": "text/html; charset=utf-8"})

        async with httpx.AsyncClient(transport=httpx.MockTransport(server)) as http:
            web = Yandex(http, "key", None, {"cbr.ru"})
            first = await web.search(["решение ЦБ"], 1, set())
            second = await web.search(["решение ЦБ"], 1, set())
            web.hosts = {"rosstat.gov.ru"}
            filtered = await web.search(["решение ЦБ"], 1, set())
        self.assertEqual(requests, [("POST", SEARCH_URL), ("GET", URL), ("GET", URL)])
        self.assertEqual([r.steps[0]["cache"] for r in (first, second, filtered)], ["miss", "hit", "hit"])
        self.assertNotEqual(first.candidates[0].text, second.candidates[0].text)
        self.assertEqual(filtered.steps[0]["status"], "filtered")

    async def test_parallel_searches_share_one_post_and_cache_empty_results(self):
        started = asyncio.Event()
        release = asyncio.Event()
        requests = []

        async def server(request):
            requests.append(request)
            started.set()
            await release.wait()
            return search_response()

        async with httpx.AsyncClient(transport=httpx.MockTransport(server)) as http:
            web = Yandex(http, "key", None, {"cbr.ru"})
            first = asyncio.create_task(web.search(["ставка"], 1, set()))
            await asyncio.wait_for(started.wait(), 2)
            other = asyncio.create_task(web.search(["ставка"], 1, set()))
            await asyncio.sleep(0)
            release.set()
            results = await asyncio.gather(first, other)
            results.append(await web.search(["ставка"], 1, set()))
        self.assertEqual(len(requests), 1)
        self.assertEqual([r.steps[0]["cache"] for r in results], ["miss", "shared", "hit"])
        self.assertTrue(all(r.steps[0]["status"] == "empty" for r in results))

    async def test_throttled_query_waits_and_repeats(self):
        responses = iter([httpx.Response(429), search_response(URL), httpx.Response(200, text="<p>Решение</p>",
                          headers={"Content-Type": "text/html; charset=utf-8"})])
        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda req: next(responses))) as http:
            web = Yandex(http, "key", None, {"cbr.ru"})
            with (patch("fact_agent.yandex.monotonic", return_value=100.0),
                  patch("fact_agent.yandex.asyncio.sleep") as sleep):
                result = await web.search(["ставка"], 1, set())
        self.assertEqual([s["status"] for s in result.steps], ["ok", "ok"])
        self.assertTrue(result.complete)
        self.assertEqual(sleep.await_args_list[1].args, (2.0,))

    async def test_pause_is_counted_from_the_answer(self):
        clock = [100.0]

        def slow_server(request):
            clock[0] += 0.9
            return search_response()

        async with httpx.AsyncClient(transport=httpx.MockTransport(slow_server)) as http:
            web = Yandex(http, "key", None, {"cbr.ru"})
            with (patch("fact_agent.yandex.monotonic", side_effect=lambda: clock[0]),
                  patch("fact_agent.yandex.asyncio.sleep") as sleep):
                await web.search(["первый", "второй"], 1, set())
        self.assertAlmostEqual(sleep.await_args_list[1].args[0], 1.1)

    async def test_http_and_xml_errors_are_retried_and_successes_evicted_by_lru(self):
        responses = iter([httpx.Response(429), httpx.Response(429), httpx.Response(429),
                          httpx.Response(200, json={"rawData": "!"}),
                          search_response(), search_response(), search_response(), search_response()])
        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda req: next(responses))) as http:
            web = Yandex(http, "key", None, {"cbr.ru"}, cache_size=2)
            with (patch("fact_agent.yandex.monotonic", side_effect=range(0, 100, 2)),
                  patch("fact_agent.yandex.asyncio.sleep")):
                steps = [(await web.search([q], 1, set())).steps[0]
                         for q in ["A", "A", "A", "B", "A", "C", "A", "B"]]
        self.assertEqual([s["status"] for s in steps[:2]], ["http_429", "search_error"])
        self.assertEqual([s["cache"] for s in steps[2:]], ["miss", "miss", "hit", "miss", "hit", "miss"])
