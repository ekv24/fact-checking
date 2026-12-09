"""Paired live retrieval check, using one previously generated site query per case and variant."""
import argparse
import asyncio
import json
import os
from datetime import datetime, timezone
from urllib.parse import urlsplit

import httpx
from dotenv import load_dotenv

from fact_agent.settings import DEFAULT_WEB_HOSTS
from fact_agent.yandex import Yandex
from .benchmark import CASES, ROOT, sources
from .run import OUT, save


def canonical(url):
    p = urlsplit(url)
    return p.netloc.removeprefix("www."), p.path.rstrip("/"), p.query


async def check(challenger):
    load_dotenv(ROOT/".env")
    key = os.getenv("YANDEX_API_KEY")
    if not key:
        raise ValueError("YANDEX_API_KEY is required for the separate live check")
    folder = OUT/"live"
    folder.mkdir(exist_ok=True, parents=True)
    async with httpx.AsyncClient(timeout=10) as http:
        web = Yandex(http, key, os.getenv("YANDEX_FOLDER_ID"), set(DEFAULT_WEB_HOSTS))
        for case in (c for c in CASES if c["id"] in {"H01", "H02"}):
            target = sources()[case["relevant"][0]]["url"]
            for role, version in [("original", "baseline"), ("challenger", challenger)]:
                # Four fixed reservation slots; a rerun or interrupted attempt cannot spend again.
                path = folder/f'{case["id"]}-{role}.json'
                if path.exists():
                    continue
                log = json.loads((OUT/"runs"/version/"holdout"/f'{case["id"]}.json').read_bytes())
                plan = log["output"]["cards"][0]["trace"][0]["plan"]["yandex"]
                query = next((q["q"] for q in plan if "site:" in q["q"]), plan[0]["q"])
                started = datetime.now(timezone.utc).isoformat()
                with path.open("x", encoding="utf-8") as f:
                    json.dump(dict(case=case["id"], version=version, query=query, started=started, status="reserved"), f, ensure_ascii=False)
                result = await web.search([query], 2, set())
                found = [h["url"] for s in result.steps for h in s.get("hits", [])]
                save(path, dict(case=case["id"], version=version, query=query, target=target, started=started,
                                status=result.steps[0]["status"], cache=result.steps[0].get("cache"),
                                target_in_top5=canonical(target) in {canonical(u) for u in found},
                                target_read=canonical(target) in {canonical(d.url) for d in result.candidates},
                                steps=result.steps, candidates=[d.model_dump() for d in result.candidates]))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("challenger", choices=["sgr1", "sgr2"])
    parser.add_argument("--live", action="store_true", required=True, help="Allow up to four Yandex searches")
    asyncio.run(check(parser.parse_args().challenger))
