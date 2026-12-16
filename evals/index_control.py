"""A controlled counterexample to 'empty named-source search implies false'.

Both trials serve exactly the same synthetic publisher page. Only the search index
differs. The LLM is a fixture so that the effect cannot be attributed to generation.
"""
import asyncio
import base64
import json
from itertools import count
from unittest.mock import patch

import httpx

from evals.source_empty import predict
from fact_agent.contracts import Critique, EvidenceBatch, Extraction, WebQueryPlan
from fact_agent.pipeline import run
from fact_agent.yandex import SEARCH_URL, Yandex

URL = "https://bulletin.test/notice"
QUOTE = "В мае город сдал 14 новых домов."
NEWS = "По сообщению bulletin.test, в мае город сдал 14 новых домов."


class Fixture:
    async def ask(self, schema, instruction, data):
        if schema is Extraction:
            return schema(claims=[dict(quote=NEWS, text=NEWS, kind="fact", slots=["май", "14 домов"])])
        if schema is WebQueryPlan:
            phrase = ("май город 14 домов", "новые дома май", "ввод жилья май")[data["round"]-1]
            return schema(yandex=[dict(q="site:bulletin.test " + phrase,intent="primary")])
        if schema is Critique:
            return schema(decisions=[dict(candidate_id="D1", decision="keep", reason="Совпадает событие")])
        if schema is EvidenceBatch:
            return schema(passages=[dict(candidate_id="D1", quote=QUOTE, stance="supports", direct=True,
                                         covers_conditions=True, rationale="Число и период совпадают")])
        raise AssertionError(schema)


async def trial(indexed):
    def respond(request):
        if str(request.url) == URL:
            return httpx.Response(200,html=f'<html><meta charset="utf-8"><article>{QUOTE}</article></html>')
        if str(request.url) != SEARCH_URL:
            raise AssertionError("Unexpected endpoint")
        doc = f"<doc><url>{URL}</url></doc>" if indexed else ""
        xml = f"<yandexsearch><response>{doc}</response></yandexsearch>"
        return httpx.Response(200,json={"rawData":base64.b64encode(xml.encode()).decode()})
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        search = Yandex(http,"fixture",None,{"bulletin.test"})
        control = await search.read_page(URL)
        if QUOTE not in control.text:
            raise AssertionError("Missing publisher statement")
        with patch("fact_agent.langfuse_client.client",return_value=None), \
                patch("fact_agent.yandex.monotonic",side_effect=count(0,2)):
            report = await run(NEWS,Fixture(),search)
    row = predict(report["cards"][0])
    return dict(indexed=indexed,label="supports",page_at_direct_url=control.text,searches=len(row["attempts"]) -
                sum(s["operation"]=="read" for s in row["attempts"]),baseline=row["baseline"],
                counterfactual=row["counterfactual"],signal=row["signal"])


async def compare():
    return dict(synthetic=True,news=NEWS,visible=await trial(True),invisible=await trial(False))


if __name__=="__main__":
    print(json.dumps(asyncio.run(compare()),ensure_ascii=False,indent=2))
