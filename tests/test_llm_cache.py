import asyncio
import json
import unittest
from unittest.mock import AsyncMock, patch

import httpx

from fact_agent.contracts import Critique, Extraction
from fact_agent.llm import CHAT_URL, NeuralDeep, StageError


def response(content, status=200):
    return httpx.Response(status, request=httpx.Request("POST", CHAT_URL),
                          json={"choices": [{"message": {"content": json.dumps(content)}}]})


class LLMCacheTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        pauses = patch("fact_agent.llm.RETRY_PAUSES", (0, 0))
        pauses.start()
        self.addCleanup(pauses.stop)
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

    async def test_temporary_failures_are_repeated_within_one_call(self):
        self.http.post.side_effect = [
            response({}, status=503), response({"wrong_field": []}), response({"claims": []}),
        ]
        await self.client.ask(Extraction, "extract", {})
        await self.client.ask(Extraction, "extract", {})
        self.assertEqual(self.http.post.await_count, 3)

    async def test_third_failure_is_reported_and_not_cached(self):
        for failure, code in [(response({}, status=429), "neuraldeep_http_429"),
                              (response({"wrong_field": []}), "neuraldeep_invalid_output"),
                              (httpx.ConnectError("down"), "neuraldeep_connection_error")]:
            with self.subTest(code=code):
                self.http.post.reset_mock()
                self.http.post.side_effect = [failure] * 3 + [response({"claims": []})]
                with self.assertRaisesRegex(StageError, code):
                    await self.client.ask(Extraction, code, {})
                self.assertEqual(self.http.post.await_count, 3)
                await self.client.ask(Extraction, code, {})
                self.assertEqual(self.http.post.await_count, 4)

    async def test_rejected_key_and_long_silence_are_not_repeated(self):
        for failure, code in [(response({}, status=403), "neuraldeep_http_403"),
                              (httpx.ReadTimeout("slow"), "neuraldeep_connection_error")]:
            with self.subTest(code=code):
                self.http.post.reset_mock()
                self.http.post.side_effect = [failure]
                with self.assertRaisesRegex(StageError, code):
                    await self.client.ask(Extraction, code, {})
                self.http.post.assert_awaited_once()
