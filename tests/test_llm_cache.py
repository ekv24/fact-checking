import asyncio
import json
import unittest
from unittest.mock import AsyncMock

import httpx

from fact_agent.contracts import Critique, Extraction
from fact_agent.llm import CHAT_URL, NeuralDeep, StageError


def response(content, status=200):
    return httpx.Response(status, request=httpx.Request("POST", CHAT_URL),
                          json={"choices": [{"message": {"content": json.dumps(content)}}]})


class LLMCacheTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.http = AsyncMock(spec=httpx.AsyncClient)
        self.http.post.return_value = response({"claims": []})
        self.client = NeuralDeep(self.http, "test-key", cache_size=2)

    async def test_same_input_reuses_result_with_independent_mutable_fields(self):
        first = await self.client.ask(Extraction, "extract", {"nested": {"a": 1, "b": 2}})
        first.claims.append("modified by caller")
        second = await self.client.ask(Extraction, "extract", {"nested": {"b": 2, "a": 1}})
        self.assertEqual(second.claims, [])
        self.http.post.assert_awaited_once()

    async def test_prompt_input_and_schema_are_part_of_key(self):
        data = {"documents": ["one", "two"]}
        await self.client.ask(Extraction, "extract", data)
        await self.client.ask(Extraction, "reword", data)
        await self.client.ask(Extraction, "reword", {"documents": ["two", "one"]})
        self.http.post.return_value = response({"decisions": []})
        result = await self.client.ask(Critique, "reword", {"documents": ["two", "one"]})
        self.assertIsInstance(result, Critique)
        self.assertEqual(self.http.post.await_count, 4)

    async def test_least_recently_used_entry_is_evicted(self):
        for prompt in ["A", "B", "A", "C", "A", "B"]:
            await self.client.ask(Extraction, prompt, {})
        self.assertEqual(self.http.post.await_count, 4)

    async def test_concurrent_calls_share_request_when_first_waiter_is_cancelled(self):
        started = asyncio.Event()
        release = asyncio.Event()

        async def send(*args, **kwargs):
            started.set()
            await release.wait()
            return response({"claims": []})

        self.http.post.side_effect = send
        first = asyncio.create_task(self.client.ask(Extraction, "extract", {}))
        await asyncio.wait_for(started.wait(), timeout=2)
        second = asyncio.create_task(self.client.ask(Extraction, "extract", {}))
        await asyncio.sleep(0)
        first.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await first
        release.set()
        self.assertEqual((await asyncio.wait_for(second, timeout=2)).claims, [])
        await self.client.ask(Extraction, "extract", {})
        self.http.post.assert_awaited_once()

    async def test_failure_and_invalid_structured_output_can_be_retried(self):
        self.http.post.side_effect = [
            response({}, status=503), response({"wrong_field": []}), response({"claims": []}),
        ]
        for code in ["neuraldeep_http_503", "neuraldeep_invalid_output"]:
            with self.assertRaisesRegex(StageError, code):
                await self.client.ask(Extraction, "extract", {})
        await self.client.ask(Extraction, "extract", {})
        await self.client.ask(Extraction, "extract", {})
        self.assertEqual(self.http.post.await_count, 3)
