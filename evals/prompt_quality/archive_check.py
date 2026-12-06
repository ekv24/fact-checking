"""Replay a real recorded SERP and page snapshots; query selection deliberately held fixed."""
import asyncio
import json
import sys
import httpx
from fact_agent.contracts import WebQueryPlan
from fact_agent.pipeline import run
from fact_agent.settings import DEFAULT_WEB_HOSTS
from fact_agent.yandex import SEARCH_URL, Yandex
from .benchmark import ROOT
from .run import RecordedModel, OUT, save


async def check(version):
    dest=OUT/"archive"/f"{version}.json"
    if dest.exists():
        return
    log=json.loads((ROOT/"reports/key-rate-search.json").read_text(encoding="utf-8"))
    folder=ROOT/".scratch/data-eval/snippet-check"
    pages={p["url"]:(i,p) for i,p in enumerate(json.loads((folder/"comparison.json").read_bytes()),1)}
    events=[e for e in log["events"] if e["stage"]=="search"]
    serps={e["request"]["query"]["queryText"]:e["api_response"] for e in events}
    original=list(serps)
    class FrozenPlan(RecordedModel):
        async def ask(self,schema,instruction,data):
            if schema is WebQueryPlan:
                qs=original[:3] if data["round"]==1 else original[3:]
                return WebQueryPlan(yandex=[dict(q=q,intent="архивный поисковый запрос") for q in qs])
            return await super().ask(schema,instruction,data)
    def replay(request):
        if str(request.url)==SEARCH_URL:
            return httpx.Response(200,json=serps[json.loads(request.content)["query"]["queryText"]])
        i,p=pages[str(request.url)]
        if p["status"]!="ok":
            return httpx.Response(int(p["status"].split("_")[-1]))
        return httpx.Response(200,headers={"content-type":"text/html"},content=(folder/f"page-{i}.html").read_bytes())
    async with httpx.AsyncClient(transport=httpx.MockTransport(replay)) as archive, httpx.AsyncClient(trust_env=False) as http:
        model=FrozenPlan(http,version)
        report=await run(log["input_text"],model,Yandex(archive,"fixture",None,set(DEFAULT_WEB_HOSTS)),
                         published_at=log["published_at"])
    save(dest,dict(version=version,expected="supports",frozen_queries=original,
                   output=report,calls=model.calls))

if __name__=="__main__":
    asyncio.run(check(sys.argv[1]))
