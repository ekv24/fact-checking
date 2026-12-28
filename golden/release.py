"""Build and validate the frozen evaluation set without network access."""
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict, deque
from pathlib import Path
from urllib.parse import urlsplit

from .io import read_jsonl, write_jsonl
from .schema import Task
from .sheet import split_for
from .stats import summarize

DATA = Path("data/golden/v2")


def text_key(text):
    return "".join(re.findall(r"\w+", text.casefold().replace("ё", "е")))


def build():
    rows = read_jsonl(DATA / "annotations.jsonl")
    sources = {row["url"]: row for row in read_jsonl(DATA / "sources.jsonl")}
    bad_urls = json.loads(Path("data/sources/known_dead.json").read_text(encoding="utf-8"))
    seen_text = set()
    seen_ids = set()
    tasks = []
    review = defaultdict(list)
    for row in rows:
        meta = row.pop("provenance")
        ident = row["id"]
        key = text_key(row["text"])
        if ident in seen_ids or key in seen_text or not row["claims"]:
            raise ValueError(f"{ident}: duplicate task or empty claims")
        seen_ids.add(ident)
        seen_text.add(key)
        row["split"] = split_for(row["event_group"])
        start = 0
        src = row["source"]["url"]
        if src and row["text"] not in sources[src]["excerpts"]:
            raise ValueError(f"{ident}: unknown source text")
        for claim in row["claims"]:
            quote = claim["quote"]
            start = row["text"].index(quote, start)
            claim["span"] = [start, start + len(quote)]
            start += len(quote)
            for ev in claim["evidence"]:
                url = ev["url"]
                if (urlsplit(url).scheme != "https" or not urlsplit(url).hostname or url in bad_urls
                        or ev["quote"] not in sources[url]["excerpts"]):
                    raise ValueError(f"{ident}: invalid evidence reference")
            if claim["kind"] != "fact" and claim["evidence"]:
                raise ValueError(f"{ident}: decisive evidence on a non-fact")
            label = claim["label"] or claim["kind"]
            review[(row["split"], meta["scope"], label)].append({
                "id": ident, "span_start": claim["span"][0], "split": row["split"], "scope": meta["scope"],
                "text": row["text"], "quote": quote, "source_url": src, "kind": claim["kind"], "label": claim["label"],
                "evidence": json.dumps(claim["evidence"], ensure_ascii=False), "context": meta["context"],
                "reviewer": "", "reviewed_on": "", "decision": "", "correct_label": "", "comment": ""})
        tasks.append(Task.model_validate(row))
    by_id = {t.id: t for t in tasks}
    for pair in read_jsonl(DATA / "similar_pairs.jsonl"):
        if by_id[pair["left"]].split != by_id[pair["right"]].split:
            raise ValueError(f"Similar pair crosses splits: {pair}")
    write_jsonl(DATA / "tasks.jsonl", tasks)
    queues = deque(sorted(review))
    chosen = []
    for bucket in review.values():
        bucket.sort(key=lambda r: hashlib.sha256(f"{r['id']}/{r['span_start']}".encode()).digest())
    while queues and len(chosen) < 60:
        bucket = queues.popleft()
        chosen.append(review[bucket].pop())
        if review[bucket]:
            queues.append(bucket)
    with (DATA / "review_60.template.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=chosen[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(chosen)
    registry = json.loads(Path("data/sources/registry.json").read_text(encoding="utf-8"))
    hosts = {r["host"] for r in registry["web"] if "evidence" in r["roles"]}
    def available(task):
        return all(urlsplit(e.url).hostname in hosts and sources[e.url]["retrieval"] == "direct"
                   for c in task.claims for e in c.evidence)

    live = [task for task in tasks if available(task)]
    write_jsonl(DATA / "live.jsonl", live)
    stats = summarize(tasks, hosts)
    stats["live_tasks"] = len(live)
    stats["live_test_tasks"] = sum(t.split == "test" for t in live)
    stats["tasks_sha256"] = hashlib.sha256((DATA / "tasks.jsonl").read_bytes()).hexdigest()
    stats["event_groups"] = len({t.event_group for t in tasks})
    stats["label_by_split"] = {s: dict(Counter(c.label or c.kind for t in tasks if t.split == s for c in t.claims))
                               for s in ("dev", "test")}
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return stats


if __name__ == "__main__":
    build()
