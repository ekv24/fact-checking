"""Compare evidence instructions with fixed inputs. Live mode pays for NeuralDeep only."""
import argparse
import asyncio
from collections import defaultdict
import importlib
import json
import os
import re
from pathlib import Path
import sys
from urllib.parse import urlsplit

from dotenv import load_dotenv
import httpx

from evals.budget_run import CURRENT_TASK, Meter
from evals.stage_run import save
from evals.stage_score import score
from fact_agent import contracts, pipeline
from fact_agent.heuristics import diagnose
from fact_agent.llm import MODEL, NeuralDeep, StageError


class FrozenCritic:
    """Map the recorded URL decisions back to the same document IDs as review()."""
    def __init__(self, model, docs, decisions):
        self.model = model
        positions = {doc.id: f"D{i}" for i, doc in enumerate(docs, 1)}
        self.decisions = [dict(d, candidate_id=positions[d["candidate_id"]]) for d in decisions]

    async def ask(self, schema, instruction, data):
        if schema is contracts.Critique:
            return schema(decisions=self.decisions)
        return await self.model.ask(schema, instruction, data)


async def replay_card(card, published_at, model):
    if card["status"] != "completed" or card["kind"] != "fact":
        return
    claim = contracts.Claim(**{k:card[k] for k in contracts.Claim.model_fields})
    card["evidence"] = []
    card.update(confidence=None, confidence_reason=None, verdict="insufficient_data")
    for idx, block in enumerate(card["trace"]):
        if not block.get("critic"):
            continue
        docs = {}
        for step in block["steps"]:
            if step.get("operation") == "read" and step["status"] == "ok":
                url = step["candidate_id"]
                docs[url] = contracts.Candidate(id=url, source_id=urlsplit(url).hostname, url=url,
                    text=step["excerpt_text"], text_offset=step["excerpt"]["excerpt_span"][0])
        critic = FrozenCritic(model, docs.values(), block["critic"])
        block.pop("discarded", None)
        try:
            accepted = await pipeline.review(critic, claim, docs.values(), block, published_at)
        except StageError as exc:
            card.update(status="incomplete", verdict=None, gap=str(exc))
            del card["trace"][idx+1:]
            break
        card["evidence"].extend(accepted)
        verdict, gap = pipeline.assess(card["evidence"])
        card.update(verdict=verdict, gap=gap)
        if not gap:
            card.update(confidence="medium", confidence_reason="direct_quote_covers_conditions")
            del card["trace"][idx+1:]
            break
    card["diagnostics"] = diagnose(card)


async def replay(report, model, published_at):
    # This file is a replay, not an actual repeat of the web search.
    report["mode"] = "fixed_web_windows"
    report.pop("elapsed_ms", None)
    if "langfuse_trace_id" in report:
        report["original_trace_id"] = report.pop("langfuse_trace_id")
    for card in report["cards"]:
        await replay_card(card, published_at, model)
    states = {c["status"] for c in report["cards"]}
    if "incomplete" in states:
        report["status"] = "partial" if "completed" in states else "incomplete"
    return report


class Corpus:
    """Deliver all documents for a story once per claim, without judgments."""
    def __init__(self, sources):
        self.hosts = {urlsplit(s["url"]).hostname for s in sources}
        self.docs = [contracts.Candidate(id=s["url"], url=s["url"], source_id=urlsplit(s["url"]).hostname,
                     text=s["text"], published_at=s.get("published_at")) for s in sources]

    async def search(self, queries, limit, seen):
        docs = [doc for doc in self.docs if doc.id not in seen]
        seen.update(d.id for d in docs)
        return contracts.SearchResult(candidates=docs, steps=[dict(branch="corpus",status="ok")])


class FixedModel:
    def __init__(self, shared, evidence):
        self.shared, self.evidence = shared, evidence

    async def ask(self, schema, instruction, data):
        if schema.__name__ == "WebQueryPlan":
            return schema(yandex=[dict(q="corpus",intent="fixed")])
        if schema.__name__ == "EvidenceBatch":
            return await self.evidence.ask(schema, instruction, data)
        return await self.shared.ask(getattr(contracts, schema.__name__), instruction, data)


async def jobs(items, worker, count):
    pending = iter(items)
    async def consume():
        for item in pending:
            CURRENT_TASK.set(item)
            await worker(item)
    await asyncio.gather(*(consume() for _ in range(count)))


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def load_tasks(path):
    tasks = rows(path)
    ids = {t["id"] for t in tasks}
    if not tasks or len(ids) != len(tasks) or any(not re.fullmatch(r"[a-z0-9_]+", k) for k in ids):
        raise ValueError("Expected distinct Golden task IDs")
    return tasks


async def compare(args):
    out = args.run_dir
    out.mkdir(mode=0o700,parents=True,exist_ok=True)
    key = os.environ["NEURALDEEP_API_KEY"]
    async with httpx.AsyncClient(timeout=15) as check:
        r = await check.get("https://api.neuraldeep.ru/v1/models",headers={"Authorization":"Bearer "+key})
        r.raise_for_status()
        price = next(e["pricing"] for e in r.json()["data"] if e["id"] == MODEL)
        rates = [price["input_per_1m"],price["output_per_1m"]]
        if price["currency"] != "RUB" or price["unit"] != "token" or min(rates) <= 0:
            raise ValueError("Check pricing")
    async with Meter(out/"calls.json",0,args.max_rub,rates) as http:
        shared = NeuralDeep(http,key,cache_size=512)
        if args.saved:
            folder = out/"replay"
            folder.mkdir(exist_ok=True)
            async def process(name):
                if http.halt or (folder/name).exists():
                    return
                raw = json.loads((args.saved/name).read_text())
                result = await replay(raw,shared,dates[name])
                save(folder/name,result)
                print("web",result["status"],len(http.calls),flush=True)
            tasks = load_tasks(args.tasks)
            dates = {t["id"]+".json":t.get("published_at") for t in tasks}
            if set(dates) != {i+".json" for i in json.loads((args.saved/"manifest.json").read_text())["ids"]}:
                raise ValueError("Wrong task set")
            await jobs(dates,process,args.jobs)
            save(out/"replay-metrics.json",score(tasks,folder))
        if args.baseline:
            sys.path.insert(0,str(args.baseline.resolve().parent))
            old = importlib.import_module(args.baseline.name+".pipeline")
            old_model = importlib.import_module(args.baseline.name+".llm").NeuralDeep(http,key)
            tasks = {t["id"]: t for t in load_tasks(args.corpus/"tasks.jsonl")}
            sources = defaultdict(list)
            for s in rows(args.corpus/"sources.jsonl"):
                sources[s["task_id"]].append(s)
            for variant in ["before","after"]:
                (out/variant).mkdir(exist_ok=True)
            async def paired(tid):
                t = tasks[tid]
                if not sources[tid]:
                    raise ValueError("Missing source documents")
                for name, impl, evidence in [("before",old,old_model),("after",pipeline,shared)]:
                    path = out/name/(tid+".json")
                    if path.exists() or http.halt:
                        continue
                    report = await impl.run(t["text"],FixedModel(shared,evidence),Corpus(sources[tid]),
                                            published_at=t.get("published_at"))
                    save(path,dict(report,mode="fixed_corpus"))
                    print(name,report["status"],len(http.calls),flush=True)
            await jobs(tasks,paired,args.jobs)
        if http.halt:
            raise RuntimeError(http.halt)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live",action="store_true",required=True)
    parser.add_argument("--run-dir",required=True,type=Path)
    parser.add_argument("--baseline",type=Path,help="Local pre-change Python package for the corpus comparison")
    parser.add_argument("--corpus",type=Path,default=Path("data/golden/v2/contrast"))
    parser.add_argument("--saved",type=Path)
    parser.add_argument("--tasks",type=Path)
    parser.add_argument("--max-rub",type=float,required=True)
    parser.add_argument("--jobs",type=int,choices=range(1,7),default=5)
    args=parser.parse_args()
    if not (0 < args.max_rub < float("inf")) or bool(args.saved)!=bool(args.tasks) or not (args.saved or args.baseline):
        parser.error("Provide a positive limit with --saved and --tasks or --baseline")
    load_dotenv(Path(".env"))
    asyncio.run(compare(args))
