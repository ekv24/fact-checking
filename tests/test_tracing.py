import base64
from contextlib import contextmanager
import json
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import httpx

from fact_agent import langfuse_client as tracing
from fact_agent.contracts import Extraction, Candidate, SearchResult, EvidenceBatch
from fact_agent.llm import NeuralDeep
from fact_agent.pipeline import run
from fact_agent.yandex import SEARCH_URL, Yandex
from test_agent import Model, NEWS, URL, branch


class Recorder:
    def __init__(self):
        self.items = []
        self.stack = []

    @contextmanager
    def start_as_current_observation(self, **fields):
        fields["ancestors"] = self.stack[:]
        self.items.append(fields)
        self.stack.append(fields["name"])
        try:
            yield SimpleNamespace(trace_id="a" * 32, update=fields.update)
        finally:
            self.stack.pop()


class TracingTests(unittest.IsolatedAsyncioTestCase):
    async def test_source_to_verdict_and_secret_redaction(self):
        recorder = Recorder()
        def handler(request):
            if str(request.url) == SEARCH_URL:
                xml = (f"<yandexsearch><response><doc><url>{URL}</url><passages>"
                       f"<passage>{NEWS}</passage></passages></doc><doc><url>https://other.invalid</url>"
                       "<title>embedded-secret</title></doc></response></yandexsearch>")
                return httpx.Response(200, json={"rawData": base64.b64encode(xml.encode()).decode()})
            return httpx.Response(200, text=f"<html><meta charset=utf-8><article>{NEWS}</article></html>",
                                  headers={"Content-Type": "text/html"})
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            with patch.object(tracing, "client", return_value=recorder), patch.dict(
                os.environ, YANDEX_API_KEY="embedded-secret"
            ):
                report = await run(NEWS, Model(), Yandex(http, "never-log-key", None, {"cbr.ru"}),
                                   capture_excerpts=True)
        self.assertEqual(report["langfuse_trace_id"], "a" * 32)
        self.assertEqual(report["cards"][0]["verdict"], "supports")
        self.assertEqual(report["cards"][0]["trace"][0]["steps"][-1]["excerpt_text"], NEWS)
        records = {row["name"]: row for row in recorder.items}
        for name in ("extract_claims", "generate_queries", "search_yandex", "yandex_query", "read_page",
                     "parse_html", "select_excerpt", "review_relevance", "extract_evidence", "verify_quotes",
                     "assess_evidence"):
            self.assertEqual(records[name]["as_type"], "tool")
        self.assertEqual(records["parse_html"]["ancestors"],
                         ["sverka", "claim_1", "round_1", "search_yandex", "read_page"])
        self.assertEqual(records["select_excerpt"]["output"]["matched_text"], NEWS)
        self.assertEqual(len(records["yandex_query"]["output"]["hits"]), 2)
        self.assertEqual(records["yandex_query"]["output"]["matched"], [URL])
        self.assertNotIn("embedded-secret", json.dumps(recorder.items))
        self.assertNotIn("never-log-key", json.dumps(recorder.items))

    async def test_only_real_model_calls_count_as_generations(self):
        recorder = Recorder()
        def handler(request):
            return httpx.Response(200, json={"choices": [{"message": {"content": '{"claims":[]}'}}],
                                             "usage": {"prompt_tokens": 15, "completion_tokens": 7}})
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            with patch.object(tracing, "client", return_value=recorder):
                model = NeuralDeep(http, "realistic-test-secret")
                for _ in range(2):
                    await model.ask(Extraction, "extract", {"input": "text"})
        self.assertEqual(len(recorder.items), 1)
        self.assertEqual(recorder.items[0]["usage_details"], {"input": 15, "output": 7})
        self.assertNotIn("realistic-test-secret", json.dumps(recorder.items))

    async def test_sdk_failure_does_not_change_controller_or_send_windows_to_planner(self):
        class Broken:
            def start_as_current_observation(self, **fields):
                raise OSError("private-error")
        class Empty(Model):
            async def ask(self, schema, instruction, data):
                if "history" in data and "excerpt_text" in json.dumps(data):
                    raise AssertionError("Evidence leaked into the next prompt")
                if schema is EvidenceBatch:
                    return EvidenceBatch(passages=[])
                return await super().ask(schema, instruction, data)
        doc = Candidate(id=URL, source_id="cbr.ru", url=URL, text=NEWS, excerpt_info={"method": "test"})
        web = branch()
        web.search.return_value = SearchResult(steps=[{"branch": "yandex", "operation": "read",
                                                      "status": "ok", "candidate_id": URL}], candidates=[doc])
        with patch.object(tracing, "client", return_value=Broken()), self.assertLogs(tracing.log) as logs:
            report = await run(NEWS, Empty(), web, capture_excerpts=True)
        self.assertNotIn("private-error", str(logs.output))
        self.assertNotIn("langfuse_trace_id", report)
        self.assertEqual(report["status"], "completed")
        self.assertEqual(len(report["cards"][0]["trace"]), 3)

    async def test_steps_are_recorded_without_langfuse(self):
        with patch.object(tracing, "client", return_value=None):
            with tracing.record() as rows:
                await run(NEWS, Model(), branch())
            count = len(rows)
            await run(NEWS, Model(), branch())
        self.assertEqual(len(rows), count)
        self.assertEqual(rows[0]["name"], "sverka")
        self.assertIn("claim_1", [row["name"] for row in rows])
        self.assertTrue(all(row["seconds"] >= 0 for row in rows))
        self.assertNotIn(NEWS, str(rows))

    def test_local_only_and_sensitive_values(self):
        with patch.dict(os.environ, LANGFUSE_TRACING_ENABLED="true", LANGFUSE_PUBLIC_KEY="pk-demo",
                        LANGFUSE_SECRET_KEY="sk-demo", LANGFUSE_BASE_URL="https://not-local.example"):
            with self.assertLogs(tracing.log):
                self.assertIsNone(tracing.client())
            data = tracing.redact({"url": "https://local/?token=hidden", "password": "no", "msg": "sk-demo"})
            self.assertEqual(data, {"url": "https://local/?token=[redacted]", "password": "[redacted]",
                                    "msg": "[redacted]"})
