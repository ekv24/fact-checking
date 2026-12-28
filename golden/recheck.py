"""Re-read the public URLs and compare the frozen excerpts against the current pages."""
import argparse
import asyncio
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

from bs4 import BeautifulSoup
import httpx

from .io import read_jsonl, write_jsonl
from .release import DATA


def normalize(text):
    return " ".join(text.split())


async def recheck(client, row):
    url = row["url"]
    tg = urlsplit(url).hostname == "t.me"
    params = {"embed": 1, "mode": "tme"} if tg else None
    result = {"url": url, "checked_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    try:
        response = await client.get(url, params=params)
    except httpx.HTTPError as error:
        return dict(result, outcome="unreachable", error=type(error).__name__)
    result.update(http_status=response.status_code, final_url=str(response.url))
    if response.status_code != 200:
        return dict(result, outcome="gone" if response.status_code in (404, 410) else "unreachable")
    soup = BeautifulSoup(response.content, "html.parser")
    if tg:
        post = soup.find(attrs={"data-post": urlsplit(url).path.strip("/")})
        body = post.select_one(".tgme_widget_message_text") if post else None
        if not body:
            return dict(result, outcome="post_missing")
        for br in body.select("br"):
            br.replace_with(" ")
        texts = [normalize(body.get_text())]
    else:
        texts = [normalize(" ".join(soup.stripped_strings)),
                 normalize(" ".join(p.get_text() for p in soup.select("p,li,h1")))]
    missing = [i for i, quote in enumerate(row["excerpts"]) if not any(quote in text for text in texts)]
    return dict(result, outcome="text_mismatch" if missing else "matched", missing_excerpt_indices=missing)


async def main(path):
    semaphore = asyncio.Semaphore(6)
    async with httpx.AsyncClient(follow_redirects=True, timeout=15) as http:
        async def limited(row):
            async with semaphore:
                return await recheck(http, row)
        results = await asyncio.gather(*(limited(row) for row in read_jsonl(DATA / "sources.jsonl")))
    write_jsonl(path, results)
    print(dict(Counter(row["outcome"] for row in results)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(".scratch/golden-runs/link-recheck.jsonl"))
    asyncio.run(main(parser.parse_args().out))
