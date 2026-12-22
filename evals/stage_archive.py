"""Recount retrieval on the frozen prompt experiment and HTML reads in saved UI examples."""
from collections import Counter
import json
from zipfile import ZipFile

from evals.stage_coverage import ROOT
from evals.stage_score import match, rate, web_stats, web_steps


def archived_retrieval(gold, archive, version):
    """Count first discovery of each labeled (claim, document) pair, not just one per claim."""
    first = Counter()
    facts = pairs = 0
    for case in gold["cases"]:
        if case["split"] != "holdout":
            continue
        record = json.loads(archive.read(f'runs/{version}/holdout/{case["id"]}.json'))
        # The repository normalized long dashes after the archived experiment.
        text = record["input_text"].replace("—", "-")
        if text != case["text"]:
            raise ValueError(f'Unexpected archived task {case["id"]}')
        units = []
        for unit in case.get("units", [case]):
            offset = text.index(unit["text"])
            units.append(dict(unit, span=[offset, offset + len(unit["text"])]))
        for unit, card in match(units, record["output"]["cards"]):
            if not unit or unit["kind"] != "fact":
                continue
            facts += 1
            targets = {gold["sources"][name]["url"] for name in unit["relevant"]}
            pairs += len(targets)
            for i, (_, step) in enumerate(web_steps(card or {}, "search"), 1):
                found = targets.intersection(step.get("matched", []))
                first[i] += len(found)
                targets -= found
    return {"facts": facts, "first_query": rate(first[1], pairs),
            "all_queries": rate(first.total(), pairs), "additional_pairs": first.total() - first[1]}


def archive_report():
    report_dir = ROOT / "reports/prompt-eval"
    gold = json.loads((report_dir / "ground-truth.json").read_text(encoding="utf-8"))
    with ZipFile(report_dir / "experiments.zip") as archive:
        frozen = {version: archived_retrieval(gold, archive, version) for version in ("baseline", "sgr1")}
    demos = {p.stem: json.loads(p.read_text(encoding="utf-8"))["output"]["cards"]
             for p in sorted((ROOT / "app/examples").glob("*.json"))}
    return {"fixed_corpus_holdout": frozen, "demo_ids": list(demos),
            "saved_web_runs": web_stats([c for cards in demos.values() for c in cards])}


if __name__ == "__main__":
    print(json.dumps(archive_report(), ensure_ascii=False, indent=2))
