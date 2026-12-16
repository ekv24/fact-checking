import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import httpx

from evals.budget_run import CHAT_URL, SEARCH_URL, Meter, StageError


PAYLOAD = {"max_tokens": 4096, "response_format": {"json_schema": {"name": "Extraction"}}}


class MeterTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "calls.json"

    def meter(self, handler, **kw):
        return Meter(self.path, 1, kw.get("rub", 1), [32, 160], transport=httpx.MockTransport(handler))

    async def test_parallel_cap_and_restart(self):
        async def handler(request):
            await asyncio.sleep(.01)
            return httpx.Response(200, json={"usage": {"prompt_tokens": 150, "completion_tokens": 50}})
        async with self.meter(handler) as http:
            results = await asyncio.gather(*(http.post(CHAT_URL, json=PAYLOAD) for _ in range(2)), return_exceptions=True)
            self.assertEqual(len(http.calls), 1)
            self.assertEqual(sum(isinstance(x, StageError) for x in results), 1)
            self.assertAlmostEqual(http.calls[0]["rub"], .0128)
        async with self.meter(handler) as http:
            await http.post(SEARCH_URL)
        async with self.meter(handler) as http:
            with self.assertRaises(StageError):
                await http.post(SEARCH_URL)
            self.assertEqual(len(json.loads(self.path.read_text())), 2)

    async def test_no_keys_persisted_after_timeout_and_reservation_kept(self):
        def handler(request):
            raise httpx.TimeoutException("secret")
        async with self.meter(handler) as http:
            with self.assertRaises(httpx.TimeoutException):
                await http.post(CHAT_URL, json=PAYLOAD, headers={"Authorization":"secret"})
            self.assertNotIn("secret", self.path.read_text())
            self.assertGreater(http.calls[0]["rub"], .65)
            with self.assertRaises(StageError):
                await http.post(CHAT_URL, json=PAYLOAD)

    async def test_provider_cooldown_does_not_block_the_other_provider(self):
        def handler(req):
            if str(req.url) == SEARCH_URL:
                return httpx.Response(429,headers={"Retry-After": "45"})
            return httpx.Response(200,json={"usage":{"prompt_tokens": 1,"completion_tokens": 1}})
        async with self.meter(handler) as http:
            with patch("evals.budget_run.time") as clock:
                clock.monotonic.return_value = 100
                await http.post(SEARCH_URL)
                self.assertEqual(http.resume_at[SEARCH_URL],145)
                self.assertEqual(http.resume_at[CHAT_URL],0)
                await asyncio.wait_for(http.post(CHAT_URL,json=PAYLOAD), timeout=2)

    async def test_shutdown_on_rejected_credentials(self):
        async with self.meter(lambda request: httpx.Response(403)) as http:
            await http.post(SEARCH_URL)
            with self.assertRaisesRegex(StageError, "provider_rejected"):
                await http.post(CHAT_URL, json=PAYLOAD)
            self.assertEqual(len(http.calls), 1)
