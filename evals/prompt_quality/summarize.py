"""Generate comparable aggregates from completed case records. Missing rows stay visible."""
import json
from pathlib import Path
from .benchmark import CASES, ROOT
from .run import OUT, save
from collections import Counter


def fraction(num,den):
    return {"n":num,"d":den,"value":round(num/den,4) if den else None}


def aggregate(records):
    units=[u for r in records for u in r["metrics"]["units"]]
    def field(name):
        x=[u[name] for u in units if u[name] is not None]
        return fraction(sum(x),len(x))
    tp,fp,fn=(sum(u[key] for u in units) for key in ["critic_tp","critic_fp","critic_fn"])
    def cases(name):
        return fraction(sum(r["metrics"][name] for r in records),len(records))
    calls=[c for r in records for c in r["calls"]]
    confusion={}
    for label in sorted({u["expected"] for u in units}):
        confusion[label]=dict(Counter(u["predicted"] or "missing" for u in units if u["expected"]==label))
    return dict(cases=len(records),units=len(units),task_accuracy=cases("exact_card"),
                grounded_task_accuracy=cases("grounded_card"),routing=field("route"),
                verdict_with_routing=field("exact_card"),plan_hit_r1=field("plan_r1"),
                site_formulated=field("site_valid"),retrieval_hit=field("retrieved"),read_hit=field("read"),
                critic_precision=fraction(tp,tp+fp),critic_recall=fraction(tp,tp+fn),
                critic_f1=fraction(2*tp,2*tp+fp+fn),gold_quote_recall=field("gold_quote"),
                evidence_precision=fraction(sum(u["good_decisive"] for u in units),sum(u["decisive"] for u in units)),
                false_decisive=sum(u["dangerous"] for u in units),extra_cards=sum(r["metrics"]["extra_cards"] for r in records),
                incomplete=sum(r["output"]["status"]!="completed" for r in records),
                confusion=confusion, llm_calls=len(calls),cached=sum(c["cache_hit"] for c in calls),
                prompt_tokens=sum(c.get("usage",{}).get("prompt_tokens",0) for c in calls),
                completion_tokens=sum(c.get("usage",{}).get("completion_tokens",0) for c in calls))


def collect():
    summary={}
    for folder in sorted((OUT/"runs").glob("*/*")):
        rows=[json.loads(f.read_text(encoding="utf-8")) for f in sorted(folder.glob("[DH]*.json"))]
        ids={r["case"] for r in rows}
        summary.setdefault(folder.parent.name,{})[folder.name]=dict(
            missing=[c["id"] for c in CASES if c["split"]==folder.name and c["id"] not in ids],
            summary=aggregate(rows), cases=[r["metrics"] for r in rows])
    return summary


if __name__=="__main__":
    save(ROOT/"reports/prompt-eval/metrics.json",collect())
