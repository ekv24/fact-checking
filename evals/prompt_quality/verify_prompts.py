"""Replay recorded responses only if the production prompt, schema and input match exactly."""
import asyncio
import json
from urllib.parse import urlsplit

import httpx

from fact_agent.llm import NeuralDeep, StageError
from fact_agent.pipeline import run
from fact_agent.yandex import Yandex
from .benchmark import CASES, ROOT, sources
from .fixture_search import FixtureSearch
from .run import OUT


class Replay(NeuralDeep):
    async def _request(self, schema, payload):
        event = next(self.events)
        expected = dict(event["request"])
        for key in ["model", "seed", "chat_template_kwargs"]:
            expected.pop(key)
        actual = dict(payload)
        actual.pop("model")
        if expected != actual:
            raise AssertionError(f"Different production request for {schema.__name__}")
        if "error" in event:
            raise StageError("local_invalid_output" if event["error"]=="invalid_structured_output" else "local_inference_error")
        return schema.model_validate_json(event["content"])


async def verify(version):
    count = 0
    for split in ["dev", "holdout"]:
        cases = [c for c in CASES if c["split"]==split]
        pool = {docid for case in cases for docid in case["relevant"]}
        docs = {k:v for k,v in sources().items() if k in pool}
        hosts = {urlsplit(d["url"]).hostname for d in docs.values()}
        async with httpx.AsyncClient(transport=httpx.MockTransport(FixtureSearch(docs))) as mock:
            web = Yandex(mock,"fixture",None,hosts)
            model = Replay(mock,"fixture",cache_size=0)
            for case in cases:
                record = json.loads((OUT/"runs"/version/split/f'{case["id"]}.json').read_bytes())
                model.events = iter(record["calls"])
                report = await run(case["text"],model,web,published_at=case.get("published_at"))
                report.pop("as_of")
                # The archive predates post-run UI hints and tracing.
                report.pop("langfuse_trace_id", None)
                for card in report["cards"]:
                    card.pop("diagnostics", None)
                record["output"].pop("as_of")
                if next(model.events,None) is not None or report != record["output"]:
                    raise AssertionError(f'Different production output on {case["id"]}')
                count += len(record["calls"])
    print(f"Matched {count} production requests and all 18 output reports.")


if __name__=="__main__":
    decision = json.loads((ROOT/"reports/prompt-eval/selection.json").read_bytes())
    asyncio.run(verify(decision["selected"]))
