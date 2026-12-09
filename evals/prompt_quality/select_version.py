"""Freeze the protocol's decision before evaluating holdout."""
from fractions import Fraction
import json

from .benchmark import ROOT
from .summarize import collect
from .run import save


def choose():
    rows = {v: splits["dev"] for v, splits in collect().items() if "dev" in splits}
    if "baseline" not in rows or len(rows) < 2 or any(r["missing"] for r in rows.values()):
        raise ValueError("Complete all registered dev versions before selection.")

    def ratio(value):
        return Fraction(value["n"], value["d"]) if value["d"] else Fraction(0)

    def rank(version):
        metrics = rows[version]["summary"]
        return (ratio(metrics["grounded_task_accuracy"]), -metrics["false_decisive"],
                ratio(metrics["evidence_precision"]), ratio(metrics["critic_f1"]), version=="baseline")

    order = sorted(rows, key=rank, reverse=True)
    path = ROOT/"reports/prompt-eval/selection.json"
    result = dict(selected=order[0], challenger=next(v for v in order if v!="baseline"),
                  dev_order=order, dev_scores={v:[str(x) for x in rank(v)] for v in order})
    if path.exists() and json.loads(path.read_bytes()) != result:
        raise ValueError("A different dev decision has already been frozen.")
    save(path,result)
    print(result)


if __name__=="__main__":
    choose()
