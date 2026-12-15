"""Run from repo root: python -m evals.prompt_quality.run baseline dev."""
import argparse
import asyncio
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from urllib.parse import urlsplit

import httpx

from fact_agent.contracts import Critique, EvidenceBatch
from fact_agent.llm import NeuralDeep, StageError
from fact_agent.pipeline import run
from fact_agent.yandex import Yandex
from .benchmark import CASES, ROOT, sources
from .fixture_search import FixtureSearch
from .score import score

HERE = Path(__file__).parent
OUT = ROOT / ".scratch/data-eval/prompt-lab"
BASE = json.loads((HERE/"baseline.json").read_text(encoding="utf-8"))
LOCAL_URL = "http://127.0.0.1:18197/v1/chat/completions"


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


class RecordedModel(NeuralDeep):
    def __init__(self, http, version):
        super().__init__(http, "local-only", cache_size=0)
        self.additions = {} if version=="baseline" else json.loads((HERE/f"{version}.json").read_text(encoding="utf-8"))
        self.calls = []

    async def ask(self, schema, instruction, data):
        instruction = BASE[schema.__name__]
        if schema.__name__ in self.additions:
            instruction += "\n" + self.additions[schema.__name__]
        return await super().ask(schema,instruction,data)

    async def _request(self, schema, payload):
        # Production client builds messages and JSON schema; inference runs on loopback.
        payload = dict(payload, model="qwen3.8-eval", seed=7, chat_template_kwargs={"enable_thinking":False})
        key = sha256(json.dumps(payload, ensure_ascii=False,sort_keys=True).encode()).hexdigest()
        path = OUT/"local-q3-b13023-cache"/f"{key}.json"
        event = {"schema":schema.__name__, "request":payload, "cache_hit":path.exists(),
                 "at":datetime.now(timezone.utc).isoformat()}
        self.calls.append(event)
        if path.exists():
            result = json.loads(path.read_text(encoding="utf-8"))
        else:
            try:
                response = await self.http.post(LOCAL_URL,json=payload,timeout=240)
                response.raise_for_status()
                body = response.json()
                result = dict(content=body["choices"][0]["message"]["content"], usage=body["usage"])
            except (httpx.HTTPError,ValueError,KeyError) as exc:
                event["error"] = str(exc)
                raise StageError("local_inference_error") from exc
        event.update(result)
        try:
            validated=schema.model_validate_json(result["content"])
        except ValueError as exc:
            event["error"]="invalid_structured_output"
            raise StageError("local_invalid_output") from exc
        if not path.exists():
            save(path,result)
        return validated


async def evaluate(version, split):
    docs = sources()
    pool = {docid for case in CASES if case["split"]==split for docid in case["relevant"]}
    docs = {k:v for k,v in docs.items() if k in pool}
    hosts = {urlsplit(d["url"]).hostname for d in docs.values()}
    snapshot = sha256(json.dumps([CASES,sources()],ensure_ascii=False,sort_keys=True).encode()).hexdigest()
    async with httpx.AsyncClient(transport=httpx.MockTransport(FixtureSearch(docs))) as mock, httpx.AsyncClient(trust_env=False) as http:
        # Refuse to run against any different local alias.
        models = (await http.get("http://127.0.0.1:18197/v1/models")).raise_for_status().json()
        assert any(m["id"]=="qwen3.8-eval" for m in models["data"])
        web = Yandex(mock,"fixture",None,hosts)
        model = RecordedModel(http,version)
        folder = OUT/"runs"/version/split
        prompt_hash = sha256(json.dumps([BASE,model.additions],sort_keys=True).encode()).hexdigest()
        manifest=folder/"manifest.json"
        if not manifest.exists():
            save(manifest,dict(version=version,split=split,backend="local llama.cpp b13023",
                               model="unsloth/Qwen3.8-27B-GGUF",quantization="UD-Q3_K_XL",
                               model_revision="4af51b3542f775b0a8e4b310bfb3f17e01c306c9",
                               reasoning=False,seed=7,production_temperature=0,
                               started=datetime.now(timezone.utc).isoformat(),dataset_hash=snapshot,
                               prompts={k:"\n".join(filter(None,[text,model.additions.get(k)])) for k,text in BASE.items()},
                               search="static labeled corpus, lexical ranking; real XML parsing, HTML reads and snippet windows",
                               files={str(f.relative_to(ROOT)):sha256(f.read_bytes()).hexdigest()
                                      for f in [*(ROOT/"fact_agent").glob("*.py"),*HERE.glob("*.py")]},
                               paid_calls={"neuraldeep":0,"yandex":0}))
        for case in (c for c in CASES if c["split"]==split):
            file = folder/f'{case["id"]}.json'
            if file.exists():
                previous = json.loads(file.read_text(encoding="utf-8"))
                if previous["dataset_hash"]!=snapshot or previous["prompt_hash"]!=prompt_hash:
                    raise ValueError(f"Existing version has different data or prompts: {file}")
                continue
            model.calls = []
            report = await run(case["text"],model,web,published_at=case.get("published_at"))
            metrics = score(case,report)
            save(file,dict(case=case["id"],version=version,dataset_hash=snapshot,prompt_hash=prompt_hash,
                           input_text=case["text"],calls=model.calls,output=report,metrics=metrics))
            print(case["id"],[(u["expected"],u["predicted"]) for u in metrics["units"]],metrics["status"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("version",choices=["baseline","sgr1","sgr2"])
    parser.add_argument("split",choices=["dev","holdout"])
    args=parser.parse_args()
    asyncio.run(evaluate(args.version,args.split))
