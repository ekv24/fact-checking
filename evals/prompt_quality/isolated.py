"""Compare evidence extraction on exactly the same claim and publisher texts."""
import asyncio
import sys
from urllib.parse import urlsplit

import httpx

from fact_agent.contracts import Claim, EvidenceBatch
from .benchmark import CASES, sources
from .run import RecordedModel, OUT, save
from .score import gold_quote


async def evaluate(version):
    docs=sources()
    async with httpx.AsyncClient(trust_env=False) as http:
        model=RecordedModel(http,version)
        for case in CASES:
            if case["id"] not in {"D02","D05","D06","H03","H05","H07"}:
                continue
            file=OUT/"isolated"/version/f'{case["id"]}.json'
            if file.exists():
                continue
            packet=[]
            for i,key in enumerate(case["relevant"],1):
                source=docs[key]
                packet.append(dict(id=f"D{i}",source_id=urlsplit(source["url"]).hostname,
                                   text=source["title"]+"\n"+"\n".join(source["sentences"])))
            claim=Claim(text=case["text"],quote=case["text"],kind="fact",slots=[])
            data=dict(claim=claim.model_dump(),documents=packet,news_published_at=None)
            model.calls=[]
            answer=await model.ask(EvidenceBatch,"",data)
            accepted=[]
            invalid=0
            for p in answer.passages:
                ids=[d["id"] for d in packet]
                if p.candidate_id not in ids:
                    invalid+=1
                    continue
                i=ids.index(p.candidate_id)
                if " ".join(p.quote.split()) not in " ".join(packet[i]["text"].split()):
                    invalid+=1
                    continue
                accepted.append(dict(p.model_dump(),url=docs[case["relevant"][i]]["url"]))
            decisive=[p for p in accepted if p["direct"] and p["covers_conditions"] and p["stance"]!="context"]
            ok=(any(gold_quote(case,p) for p in decisive) and all(p["stance"]==case["label"] for p in decisive)
                if case["anchors"] else not decisive)
            save(file,dict(case=case["id"],version=version,ok=ok,invalid=invalid,calls=model.calls,
                           expected=case["label"],accepted=accepted))
            print(case["id"],ok,flush=True)

if __name__=="__main__":
    asyncio.run(evaluate(sys.argv[1]))
