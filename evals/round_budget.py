"""Offline prefixes of the recorded three-round, web-only run. No remote calls.

python3 -m evals.round_budget --runs .scratch/golden-runs/dec16-test \
    --tasks .scratch/stage-eval/dec16/test.jsonl --out .scratch/stage-eval/next/rounds.json
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

from evals.stage_analysis import Bootstrap
from evals.stage_score import SEARCH_OK, known_sources, match
from fact_agent.pipeline import assess

CAPS = (1, 2, 3)


def evidence_round(card, evidence):
    """Fail closed if a retained quote can belong to distinct rounds."""
    left, right = evidence["span"]
    matches = set()
    for block in card["trace"]:
        cid = evidence["candidate_id"]
        if not any(d["candidate_id"] == cid and d["decision"] == "keep" for d in block.get("critic", [])):
            continue
        for step in block["steps"]:
            if (step.get("operation") != "read" or step.get("candidate_id") != cid
                    or step["status"] != "ok" or "excerpt_text" not in step):
                continue
            start = step["excerpt"]["excerpt_span"][0]
            text = step["excerpt_text"]
            if start <= left < right <= start + len(text) and text[left-start:right-start] == evidence["quote"]:
                matches.add(block["round"])
    if len(matches) != 1:
        raise ValueError(f"Quote matched {len(matches)} rounds. Cannot assign a unique prefix.")
    return matches.pop()


def replay(card):
    """Return one verdict per cap. None means technical interruption for a fact."""
    saved = card["verdict"]
    if card["kind"] != "fact":
        return [None] * 3
    if not card["trace"]:
        raise ValueError("Fact without a recorded round")
    assigned = [(evidence_round(card, e), e) for e in card["evidence"]]
    result, seen_read, blocked = [], False, False
    current = "insufficient_data"
    for block in card["trace"]:
        n, steps = block["round"], block["steps"]
        if n != len(result) + 1 or n > 3 or any(s["branch"] != "yandex" for s in steps):
            raise ValueError("Expected consecutive web-only rounds")
        reads = [s for s in steps if s["operation"] == "read"]
        read_ok = any(s["status"] == "ok" for s in reads)
        # Match check_fact: later access failures preserve earlier usable context.
        if any(s["status"] not in SEARCH_OK and s["operation"] != "read" for s in steps):
            current = None
        elif read_ok and not block.get("critic"):
            current = None
        elif reads and not read_ok and not seen_read:
            blocked, current = True, None
        elif read_ok or not blocked:
            seen_read |= read_ok
            blocked = False
            current = assess([e for r, e in assigned if r <= n])[0]
        result.append(current)
    if current != saved or (current is None) != (card["status"] == "incomplete"):
        raise ValueError("Full replay did not reproduce the saved fact status and verdict")
    return result + [current] * (3 - len(result))


def schedule(cards, counts, query_counts):
    """Actual HTTP dispatch order in one task. Extraction belongs to every budget."""
    yield 1, "Extraction"
    for card in cards:
        i = 0
        for block in card["trace"]:
            n = block["round"]
            counts[n]["plans"] += 1
            yield n, "WebQueryPlan"
            has_page = False
            for s in block["steps"]:
                if s["operation"] == "search":
                    i += 1
                    query_counts[i]["queries"] += 1
                    counts[n]["queries"] += 1
                    if s.get("cache") not in {"hit", "shared"}:
                        query_counts[i]["posts"] += 1
                        yield n, "yandex"
                if s["operation"] == "read":
                    counts[n]["read_attempts"] += 1
                    has_page |= s["status"] == "ok"
                    counts[n]["read_success"] += s["status"] == "ok"
            if has_page:
                yield n, "Critique"
            if any(d["decision"] == "keep" for d in block.get("critic", [])):
                yield n, "EvidenceBatch"


def analyze(tasks, runs, search_rub=.488):
    manifest = json.loads((runs / "manifest.json").read_text())
    ids = {t["id"] for t in tasks}
    if not ids or len(ids) != len(tasks) or ids != set(manifest["ids"]) or manifest["max_rounds"] != 3:
        raise ValueError("Tasks do not match the recorded run")
    calls = defaultdict(list)
    for c in json.loads((runs / "calls.json").read_text()):
        calls[c["task_id"]].append(c)
    if set(calls) != ids:
        raise ValueError("Billing log and input IDs differ")
    pairs, facts, cards = [], [], []
    by_round, by_query = defaultdict(Counter), defaultdict(Counter)
    for task in tasks:
        key = task["id"]
        if not re.fullmatch(r"[a-z0-9_]+", key):
            raise ValueError("Invalid task ID")
        report = json.loads((runs / f"{key}.json").read_text())
        roster = report["cards"]
        if any(c.get("span") and task["text"][slice(*c["span"])] != c["quote"] for c in roster):
            raise ValueError("Saved claims do not match the selected input")
        cards.extend(roster)
        for (n, stage), call in zip(schedule(roster, by_round, by_query), calls[key], strict=True):
            if stage != call.get("stage", call["api"]):
                raise ValueError("HTTP log does not align with recorded stages. Check caches and interruptions.")
            if stage == "yandex":
                by_round[n]["posts"] += 1
            else:
                by_round[n]["llm_calls"] += 1
                by_round[n]["llm_rub"] += call["rub"]
        for index, (gold, card) in enumerate(match(task["claims"], roster)):
            prefix = replay(card) if card else [None] * 3
            if gold and gold["kind"] == "fact":
                pairs.append((gold, card))
                facts.append(dict(task=key, index=index + 1, event=task["event_group"], gold=gold["label"],
                                  direct=card["verdict"] if card else None,
                                  **{f"r{i}": prefix[i-1] for i in CAPS}))
    if not facts:
        raise ValueError("No labeled facts")
    cluster = Bootstrap(t["event_group"] for t in tasks)
    scores = cluster.rules(facts, ["direct", "r1", "r2", "r3"])
    links = known_sources(pairs)
    rounds, totals = [], Counter()
    for i in CAPS:
        totals.update(by_round[i])
        changes = [r for r in facts if i > 1 and r[f"r{i-1}"] != r[f"r{i}"]]
        quality = scores[f"r{i}"]
        quality["changed_vs_three"] = quality.pop("changed")
        rounds.append(dict(
            cap=i, **quality, changes_vs_previous=changes,
            verdict_counts=Counter(r[f"r{i}"] or "no_verdict" for r in facts),
            gained=sum(r["gold"] == r[f"r{i}"] for r in changes),
            lost=sum(r["gold"] == r[f"r{i-1}"] for r in changes),
            new_gold_hits=sum(v["new"] for v in links["raw_by_round"] if v["index"] == i),
            new_gold_reads=sum(v["new"] for v in links["read_by_round"] if v["index"] == i),
            incremental=dict(by_round[i], llm_rub=round(by_round[i]["llm_rub"], 4)),
            cumulative=dict(totals, llm_rub=round(totals["llm_rub"], 4),
                            yandex_rub=round(totals["posts"] * search_rub, 4),
                            total_rub=round(totals["llm_rub"] + totals["posts"] * search_rub, 4)),
        ))
    queries, charged = [], 0
    for i, counter in sorted(by_query.items()):
        charged += counter["posts"]
        queries.append(dict(index=i, **counter, cumulative_posts=charged,
                            yandex_rub=round(charged * search_rub, 4),
                            new_gold_hits=sum(v["new"] for v in links["raw_by_query"] if v["index"] == i)))
    return dict(tasks=len(tasks), facts=len(facts), groups=len(cluster.events),
                replayed_fact_cards=sum(c["kind"] == "fact" for c in cards),
                evidence_checked=sum(len(c["evidence"]) for c in cards),
                known_urls=links["claim_url_pairs"], rounds=rounds, queries=queries, rub_per_post=search_rub,
                notes=[
                    "Префиксы сохранённого запуска. Планы, выданные документы, кэш и ранние остановки заморожены.",
                    "Дельты качества относительно исходных трёх раундов. Интервалы 95% по группам событий.",
                    "Учитываются все расходы на карточки, включая лишние. Цена Яндекса оценена за каждый POST.",
                    "Для номера запроса внутри тезиса доступен прирост по известным URL. Смена состава пакета "
                    "требует нового прогона для оценки вердиктов.",
                ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--search-rub", type=float, default=.488)
    args = parser.parse_args()
    tasks = [json.loads(line) for line in args.tasks.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    result = analyze(tasks, args.runs, args.search_rub)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
