"""Score paired runs by event. Gold document judgments are read only here."""
import argparse
from collections import Counter, defaultdict
import json
import re
from pathlib import Path

from evals.round_budget import replay
from evals.source_weights import Observation, collect_votes, fit, graph
from evals.stage_analysis import Bootstrap
from evals.stage_score import LABELS, classification, match, metrics


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def decisions(cards):
    return {d["candidate_id"]: d["decision"] for block in cards.get("trace", [])
            for d in block.get("critic", [])}


def compare(tasks, old, new, sources=None):
    rows, votes = [], []
    labels, documents = defaultdict(Counter), defaultdict(Counter)
    details = []
    for task in tasks:
        tid, event = task["id"], task["event_group"]
        if not re.fullmatch(r"[a-z0-9_]+", tid):
            raise ValueError("Invalid task ID")
        outputs = [json.loads((folder / f"{tid}.json").read_text()) for folder in (old, new)]
        pairs = [list(match(task["claims"], report["cards"])) for report in outputs]
        if len(pairs[0]) != len(pairs[1]):
            raise ValueError(f"Different extractions in {tid}")
        for i, ((gold, a), (_, b)) in enumerate(zip(*pairs)):
            if (a or {}).get("span") != (b or {}).get("span") or (a or {}).get("kind") != (b or {}).get("kind"):
                raise ValueError(f"Different extractions in {tid}")
            if not gold or gold["kind"] != "fact":
                continue
            row = dict(task=tid, index=i, event=event, gold=gold["label"])
            for name, card in (("direct", a or {}), ("candidate", b or {})):
                pred = card.get("verdict") if card.get("status") == "completed" else None
                row[name] = pred
                labels[name][row["gold"], pred or "missing"] += 1
                if sources is None:
                    continue
                ds, urls = decisions(card), sources[tid]
                for url, doc in urls.items():
                    target = next(j for j in doc["judgments"] if j["claim_index"] == i)
                    keep = ds.get(url) == "keep"
                    positive = target["decision"] == "keep"
                    decisive = target["direct"] and target["covers_conditions"] and target["stance"] in LABELS[:2]
                    found = {e["stance"] for e in card.get("evidence", []) if e["url"] == url
                             and e["direct"] and e["covers_conditions"] and e["stance"] in LABELS[:2]}
                    documents[name].update(pairs=1, kept=int(keep), relevant=int(positive),
                        relevant_kept=int(keep and positive), gold_vote=int(decisive),
                        predicted_votes=len(found), correct_vote=int(decisive and target["stance"] in found))
            if sources is not None:
                # The origin labels measure overlap, never influence either verdict.
                if decisions(a or {}) != decisions(b or {}):
                    raise ValueError(f"Different critics in {tid}")
                refs = [dict(e, origin_group=sources[tid][e["url"]]["origin_group"])
                        for e in (b or {}).get("evidence", [])]
                votes.append(Observation(task["split"], event, collect_votes(refs)))
            elif b and b.get("kind") == "fact":
                row.update({f"cap{n}":v for n,v in enumerate(replay(b),1)})
            else:
                row.update(cap1=None,cap2=None,cap3=None)
            rows.append(row)
            if row["direct"] != row["candidate"]:
                details.append(row)
    methods = ["direct", "candidate"] + (["cap1","cap2","cap3"] if sources is None else [])
    result = Bootstrap(t["event_group"] for t in tasks).rules(rows, methods)
    for name in ("direct","candidate"):
        result[name]["confusion"] = classification(labels[name],LABELS)["confusion"]
        if sources is not None:
            c = documents[name]
            result[name]["document_pairs"] = c["pairs"]
            result[name]["critic"] = metrics(c["relevant_kept"], c["kept"], c["relevant"])
            result[name]["direct_vote"] = metrics(c["correct_vote"], c["predicted_votes"], c["gold_vote"])
    result["changes"] = details
    return result, votes


def fixed_corpora(root, out):
    tasks, sources, result = [], defaultdict(dict), {}
    for folder in ("contrast", "public_claims"):
        tasks.extend(read_rows(root/folder/"tasks.jsonl"))
        for doc in read_rows(root/folder/"sources.jsonl"):
            sources[doc["task_id"]][doc["url"]] = doc
    all_votes = []
    for split in ("dev","test"):
        subset = [t for t in tasks if t["split"] == split]
        result[split], votes = compare(subset,out/"before",out/"after",sources)
        all_votes.extend(votes)
        result[split]["sources_per_claim"] = graph(votes)["sources_per_claim"]
    result["all"], _ = compare(tasks,out/"before",out/"after",sources)
    result["weights"] = fit(r for r in all_votes if r.split == "dev")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir",type=Path,required=True)
    parser.add_argument("--root",type=Path,default=Path("data/golden/v2"))
    parser.add_argument("--saved",type=Path)
    parser.add_argument("--tasks",type=Path)
    args = parser.parse_args()
    out = args.run_dir
    result = {}
    if (out/"before").exists():
        result["corpus"] = fixed_corpora(args.root, out)
    if args.saved and args.tasks:
        result["web"], _ = compare(read_rows(args.tasks),args.saved,out/"replay")
    if not result:
        parser.error("Provide corpus reports or both --tasks and --saved")
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
