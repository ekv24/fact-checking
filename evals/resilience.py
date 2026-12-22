"""Fault injection through the real web adapter, controller and UI runtime, with no paid calls."""
import asyncio
import base64
from collections import Counter
import json
from time import perf_counter
from unittest.mock import patch

import httpx

from app import adapter
from fact_agent import langfuse_client
from fact_agent.contracts import Critique, EvidenceBatch, Extraction, WebQueryPlan
from fact_agent.llm import NeuralDeep, CHAT_URL
from fact_agent.yandex import SEARCH_URL, Yandex


TEXT = "В городе сдали 14 домов."
OTHER = "Здание открыли 1 мая."
URL = "https://example.test/record"
# Every test checks that a failure can't turn into a confident refutation.
CASES = {
    "empty": ("completed", "insufficient_data", 3),
    # A repeated URL is not fetched again. After an inaccessible first round
    # a round with no fresh candidates returns early (tests/test_agent.py).
    "forbidden_pages": ("incomplete", None, 2),
    "fresh_forbidden": ("incomplete", None, 3),
    "filtered": ("completed", "insufficient_data", 3),
    "off_registry_redirect": ("incomplete", None, 2),
    "timeout": ("incomplete", None, 1),
    "malformed_xml": ("incomplete", None, 1),
    "search_429": ("incomplete", None, 1),
    "bad_quote": ("completed", "insufficient_data", 3),
    "bad_critic_id": ("incomplete", None, 1),
    "llm_503": ("incomplete", None, 0),
    "llm_invalid": ("incomplete", None, 0),
    "opinion": ("completed", None, 0),
    "llm_timeout": ("incomplete", None, 0),
    "third_round": ("completed", "supports", 3),
    "conflict": ("completed", "insufficient_data", 3),
    "duplicate_url": ("completed", "supports", 1),
    "partial": ("partial", "supports", 1),
    "trace_down": ("completed", "supports", 1),
}


async def scenario(mode):
    calls = Counter()
    unexpected = []

    def respond(req):
        url = str(req.url)
        if url == CHAT_URL:
            payload = json.loads(req.content)
            schema = payload["response_format"]["json_schema"]["name"]
            calls[schema] += 1
            if mode == "llm_timeout":
                raise httpx.TimeoutException("simulated")
            if mode == "llm_503":
                return httpx.Response(503)
            if mode == "llm_invalid":
                return httpx.Response(200, json={"choices": []})
            if schema == Extraction.__name__:
                claims = [dict(quote=TEXT, text=TEXT, kind="opinion" if mode == "opinion" else "fact", slots=[])]
                if mode == "partial":
                    claims.append(dict(quote=OTHER, text=OTHER, kind="fact", slots=[]))
                obj = {"claims": claims}
            elif schema == WebQueryPlan.__name__:
                obj = {"yandex": [{"q": f"город {calls[schema]}", "intent": "source"}]}
            elif schema == Critique.__name__:
                obj = {"decisions": [{"candidate_id": "D3" if mode == "bad_critic_id" else "D1",
                                      "decision": "keep", "reason": "город"}]}
            elif schema == EvidenceBatch.__name__:
                obj = {"passages": [{"candidate_id": "D1", "quote": "Придумано" if mode == "bad_quote" else TEXT,
                                     "stance": position, "direct": True, "covers_conditions": True, "rationale": "город"}
                                    for position in (["supports", "refutes"] if mode == "conflict" else ["supports"])]}
            else:
                raise AssertionError(schema)
            return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(obj)}}]})
        if url == SEARCH_URL:
            calls["search"] += 1
            if mode == "timeout" or (mode == "partial" and calls["search"] > 1):
                raise httpx.TimeoutException("simulated")
            if mode == "search_429":
                return httpx.Response(429)
            target = URL if mode != "filtered" else "https://other.invalid/doc"
            if mode == "fresh_forbidden":
                target += str(calls["search"])
            docs = f"<doc><url>{target}</url><passages><passage>{TEXT}</passage></passages></doc>"
            if mode == "empty" or (mode == "third_round" and calls["search"] < 3):
                docs = ""
            if mode == "duplicate_url":
                docs += docs
            xml = "<malformed" if mode == "malformed_xml" else f"<yandexsearch><response>{docs}</response></yandexsearch>"
            return httpx.Response(200, json={"rawData": base64.b64encode(xml.encode()).decode()})
        expected = URL + (str(calls["search"]) if mode == "fresh_forbidden" else "")
        if url != expected or req.headers.get("Authorization"):
            unexpected.append(url)
            raise AssertionError("Unexpected destination or credential forwarding")
        calls["get"] += 1
        if mode in ("forbidden_pages", "fresh_forbidden"):
            return httpx.Response(403)
        if mode == "off_registry_redirect":
            return httpx.Response(302, headers={"Location": "https://other.invalid/"})
        return httpx.Response(200, html=f'<html><meta charset="utf-8"><article>{TEXT}</article></html>')

    class Unavailable:
        def start_as_current_observation(self, **kw):
            raise OSError("fault injection")

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        llm = NeuralDeep(http, "fake")
        web = Yandex(http, "fake", None, {"example.test"})
        from itertools import count
        with patch.object(langfuse_client, "client", return_value=Unavailable() if mode == "trace_down" else None), \
                patch("fact_agent.yandex.monotonic", side_effect=count(0, 3)), \
                patch.object(langfuse_client.log, "warning"):
            start = perf_counter()
            report = await adapter.run_check(TEXT + (" " + OTHER if mode == "partial" else ""),
                                             None, llm=llm, web=web)
            elapsed = (perf_counter() - start) * 1000
    cards = report["cards"]
    verdict = cards[0].get("verdict") if cards else None
    rounds = len(cards[0]["trace"]) if cards else 0
    actual = (report["status"], verdict, rounds)
    ok = not unexpected and actual == CASES[mode]
    if mode == "partial":
        ok = ok and len(cards) == 2 and cards[1]["status"] == "incomplete" and cards[1]["verdict"] is None
    if mode in ("duplicate_url", "forbidden_pages", "off_registry_redirect"):
        ok = ok and calls["get"] == 1
    if mode == "conflict":
        ok = ok and cards[0].get("gap") == "conflicting_evidence"
    return {"case": mode, "ok": ok, "expected": CASES[mode], "actual": actual, "calls": calls,
            "elapsed_ms": round(elapsed, 2), "unexpected_requests": len(unexpected)}


async def check():
    cases = [await scenario(mode) for mode in CASES]
    return {"scope": "Simulated API responses through adapter.run_check and real HTTP adapters",
            "passed": sum(int(row["ok"]) for row in cases), "total": len(cases), "cases": cases}


if __name__ == "__main__":
    result = asyncio.run(check())
    print(json.dumps(result, indent=2))
    raise SystemExit(int(result["passed"] != result["total"]))
