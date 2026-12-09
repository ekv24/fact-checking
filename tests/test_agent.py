import base64
from datetime import datetime, timezone
import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx
from telethon import types

from fact_agent.contracts import Candidate, Critique, EvidenceBatch, Extraction, QueryPlan, SearchResult, WebQueryPlan
from fact_agent.pipeline import assess, run
from fact_agent.telegram import Telegram
from fact_agent.yandex import SEARCH_URL, Yandex, relevant_excerpt


NEWS = "Ставка составила 14%."
URL = "https://cbr.ru/decision"


class Model:
    def __init__(self, quote=NEWS):
        self.quote = quote
        self.rounds = 0

    async def ask(self, schema, instruction, data):
        if schema is Extraction:
            return Extraction(claims=[dict(quote=NEWS, text=NEWS, kind="fact", slots=["ставка"])])
        if schema in {WebQueryPlan, QueryPlan}:
            self.rounds += 1
            query = dict(q=f"ставка {self.rounds}", intent="primary")
            if schema is WebQueryPlan:
                return WebQueryPlan(yandex=[query])
            return QueryPlan(yandex=[query], telegram=[query])
        if schema is Critique:
            return Critique(decisions=[dict(candidate_id=doc["id"], decision="keep", reason="то же решение")
                                       for doc in data["documents"]])
        return EvidenceBatch(passages=[dict(candidate_id=data["documents"][0]["id"], quote=self.quote, stance="supports",
                                             direct=True, covers_conditions=True, rationale="решение банка")])


def branch(candidates=(), status="empty"):
    return SimpleNamespace(hosts={"cbr.ru"}, search=AsyncMock(return_value=SearchResult(
        steps=[{"status": status}], candidates=list(candidates))))


class WorkflowTests(unittest.IsolatedAsyncioTestCase):
    def test_refutation_and_conflict(self):
        against = dict(stance="refutes", covers_conditions=True, direct=True)
        self.assertEqual(assess([against]), ("refutes", None))
        self.assertEqual(assess([against, dict(against, stance="supports")]),
                         ("insufficient_data", "conflicting_evidence"))

    async def test_real_web_adapter_to_card(self):
        xml = f"<yandexsearch><response><doc><url>{URL}</url></doc></response></yandexsearch>"

        def server(request):
            if str(request.url) == SEARCH_URL:
                self.assertEqual(json.loads(request.content)["responseFormat"], "FORMAT_XML")
                self.assertNotIn("folderId", json.loads(request.content))
                self.assertEqual(request.headers["Authorization"], "Api-Key test")
                return httpx.Response(200, json={"rawData": base64.b64encode(xml.encode()).decode()})
            self.assertEqual(str(request.url), URL)
            self.assertNotIn("Authorization", request.headers)
            return httpx.Response(200, text=f"<html><meta charset=utf-8><article>{NEWS}</article></html>",
                                  headers={"Content-Type": "text/html"})

        async with httpx.AsyncClient(transport=httpx.MockTransport(server)) as http:
            web = Yandex(http, "test", None, {"cbr.ru"})
            result = await run(NEWS, Model(), web)
        self.assertEqual(result["search_branches"], ["yandex"])
        card = result["cards"][0]
        self.assertEqual(set(card["trace"][0]["plan"]), {"yandex"})
        self.assertEqual((card["verdict"], len(card["trace"])), ("supports", 1))
        self.assertEqual(card["evidence"][0]["url"], URL)
        self.assertEqual(card["evidence"][0]["span"], [0, len(NEWS)])

    async def test_partial_coverage_blocks_verdict(self):
        doc = Candidate(id=URL, source_id="cbr.ru", url=URL, text=NEWS)
        web = branch([doc], "ok")
        result = await run(NEWS, Model(), web, branch(status="login_required"))
        card = result["cards"][0]
        self.assertEqual((result["status"], card["verdict"], len(card["evidence"])), ("incomplete", None, 1))
        self.assertEqual(web.search.await_count, 1)

    async def test_web_only_replans_unreadable_pages(self):
        web = branch()
        denied = {"operation": "read", "status": "http_403"}
        available = Candidate(id=URL, source_id="cbr.ru", url=URL, text=NEWS)
        web.search.side_effect = [
            SearchResult(steps=[{"operation": "search", "status": "ok"}, denied]),
            SearchResult(steps=[{"operation": "search", "status": "ok"}, denied,
                                {"operation": "read", "status": "ok"}], candidates=[available]),
        ]
        result = await run(NEWS, Model(), web)
        self.assertEqual(result["status"], "completed")
        card = result["cards"][0]
        self.assertEqual(card["verdict"], "supports")
        self.assertEqual(card["trace"][1]["gap"], "pages_unavailable")

    async def test_unavailable_pages_then_empty_results_remain_incomplete(self):
        web = branch()
        web.search.side_effect = [SearchResult(steps=[{"operation": "read", "status": "http_403"}]),
                                  SearchResult(steps=[{"operation": "search", "status": "empty"}])]
        result = await run(NEWS, Model(), web)
        self.assertEqual(result["status"], "incomplete")
        self.assertIsNone(result["cards"][0]["verdict"])

    async def test_later_read_failures_preserve_earlier_context(self):
        news = "В 2025 году инфляция составила 5,2%."
        quote = "В 2024 году инфляция составила 9,52%."

        class InflationModel(Model):
            async def ask(self, schema, instruction, data):
                if schema is Extraction:
                    return Extraction(claims=[dict(quote=news, text=news, kind="fact", slots=["2025 год"])])
                if schema is EvidenceBatch:
                    return EvidenceBatch(passages=[dict(candidate_id="D1", quote=quote, stance="context",
                        direct=True, covers_conditions=False, rationale="Данные за другой год")])
                return await super().ask(schema, instruction, data)

        web = branch()
        doc = Candidate(id=URL, source_id="cbr.ru", url=URL, text=quote)
        denied = SearchResult(steps=[{"operation": "read", "status": "http_403"}])
        web.search.side_effect = [SearchResult(steps=[{"operation": "read", "status": "ok"}],
                                               candidates=[doc]), denied, denied]
        result = await run(news, InflationModel(), web)
        card = result["cards"][0]
        self.assertEqual((result["status"], card["status"], card["verdict"], card["gap"]),
                         ("completed", "completed", "insufficient_data", "missing_direct_evidence"))
        self.assertEqual(card["evidence"][0]["quote"], quote)
        self.assertEqual(card["trace"][-1]["steps"], denied.steps)

    async def test_evidence_first_found_in_third_round(self):
        doc = Candidate(id=URL, source_id="cbr.ru", url=URL, text=NEWS)
        web = branch()
        web.search.side_effect = [SearchResult(steps=[{"status": "empty"}]),
                                 SearchResult(steps=[{"status": "empty"}]),
                                 SearchResult(steps=[{"status": "ok"}], candidates=[doc])]
        result = await run(NEWS, Model(), web)
        self.assertEqual(result["cards"][0]["verdict"], "supports")
        self.assertEqual(len(result["cards"][0]["trace"]), 3)
        self.assertEqual([call.args[1] for call in web.search.call_args_list], [4, 3, 3])

    async def test_quote_retains_source_typography(self):
        source_text = NEWS.replace(" ", "\u00a0")
        doc = Candidate(id=URL, source_id="cbr.ru", url=URL, text=source_text)
        result = await run(NEWS, Model(), branch([doc], "ok"), branch())
        evidence = result["cards"][0]["evidence"][0]
        self.assertEqual(evidence["quote"], source_text)
        self.assertEqual(evidence["span"], [0, len(source_text)])

    async def test_long_web_page_quote_uses_document_coordinates(self):
        body = "Предисловие. " * 1200 + NEWS + " Заключение." * 300
        excerpt, offset = relevant_excerpt(body, ["ставка 14%"])
        self.assertGreater(offset, 0)
        doc = Candidate(id=URL, source_id="cbr.ru", url=URL, text=excerpt, text_offset=offset)
        result = await run(NEWS, Model(), branch([doc], "ok"))
        start, end = result["cards"][0]["evidence"][0]["span"]
        self.assertEqual(body[start:end], NEWS)

    async def test_fabricated_quote_is_rejected_and_retry_bounded(self):
        doc = Candidate(id=URL, source_id="cbr.ru", url=URL, text=NEWS)
        result = await run(NEWS, Model("Ставка 15%."), branch([doc], "ok"), branch())
        card = result["cards"][0]
        self.assertEqual((card["verdict"], len(card["trace"]), card["evidence"]), ("insufficient_data", 3, []))
        self.assertEqual(card["trace"][0]["discarded"][0]["reason"], "quote_mismatch")

    async def test_redirect_filtered_before_fetch(self):
        def server(request):
            self.assertEqual(request.url.host, "cbr.ru")
            return httpx.Response(302, headers={"Location": "https://another.example/page"})

        async with httpx.AsyncClient(transport=httpx.MockTransport(server)) as http:
            with self.assertRaisesRegex(ValueError, "redirect_outside_registry"):
                await Yandex(http, "", "", {"cbr.ru"}).read_page(URL)

    async def test_telegram_channel_search(self):
        client = MagicMock()
        client.is_user_authorized = AsyncMock(return_value=True)
        peer = MagicMock(spec=types.Channel)
        peer.id, peer.broadcast = 42, True
        client.get_entity = AsyncMock(return_value=peer)
        client.get_messages = AsyncMock(return_value=[SimpleNamespace(
            id=3, message=NEWS, date=datetime.now(timezone.utc), edit_date=None, fwd_from=None)])
        telegram = Telegram("1", "hash", ["example"], {"42"})
        telegram.client = client
        result = await telegram.search(["ставка"], 4, set())
        client.get_messages.assert_awaited_once_with(peer, search="ставка", limit=5)
        self.assertEqual(result.candidates[0].url, "https://t.me/example/3")
        self.assertEqual(result.candidates[0].id, "tg:42:3")
        client.get_messages.return_value[0].fwd_from = SimpleNamespace(from_id=types.PeerChannel(123))
        forwarded = await telegram.search(["ставка"], 4, set())
        self.assertFalse(forwarded.candidates)
        self.assertEqual(forwarded.steps[0]["status"], "policy_blocked")
        peer.id = 99
        blocked = await telegram.search(["ставка"], 4, set())
        self.assertEqual(blocked.steps[0]["status"], "policy_blocked")
        self.assertEqual(client.get_messages.await_count, 2)
