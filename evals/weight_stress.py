"""Negative control on one saved synthetic experiment, without fitting or querying any model.

python3 -m evals.weight_stress --synthetic synthetic.json --output weight-stress.json
"""
import argparse
from collections import Counter
import json
from pathlib import Path

from evals.source_weights import BINARY, NO, UNKNOWN, YES, equal_rule, predict
from evals.stage_score import LABELS, classification, rate


def majority(votes):
    counts = Counter(votes.values())
    if counts[YES] == counts[NO]:
        return UNKNOWN
    return YES if counts[YES] > counts[NO] else NO


def copy_first(votes):
    # Keep absent publishers absent and preserve publisher IDs so that the copying is hidden.
    return dict.fromkeys(votes, next(iter(votes.values()), None))


def tail_stats(samples):
    """Compare empirical errors to the mean error implied by the uncalibrated posterior."""
    n = len(samples)
    errors = sum((YES if p >= 0.99 else NO) != label for p, label in samples)
    expected = sum(min(p, 1 - p) for p, _ in samples)
    return dict(n=n, error=rate(errors, n),
                mean_implied_error=round(expected / n, 7) if n else None,
                overconfidence_pp=round(100 * (errors - expected) / n, 4) if n else None)


def evaluate(rows, model, *, copied):
    confusion = {name: Counter() for name in ("ds_with_equal_fallback", "majority", "equal_gt80")}
    usage = Counter()
    upper, lower = [], []
    changed_votes = changed_cases = 0
    for row in rows:
        original, gold = row["votes"], row["label"]
        votes = copy_first(original) if copied else original
        changed_cases += votes != original
        changed_votes += sum(stance != original[s] for s, stance in votes.items())
        ds = predict(model, votes)
        if not copied and (ds["verdict"] != row["ds_with_equal_fallback"]
                           or equal_rule(votes) != row["equal_gt80"]):
            raise ValueError("The frozen model did not reproduce the saved predictions")
        usage[ds["method"]] += 1
        confusion["ds_with_equal_fallback"][gold, ds["verdict"]] += 1
        confusion["majority"][gold, majority(votes)] += 1
        confusion["equal_gt80"][gold, equal_rule(votes)] += 1
        if ds["method"] == "dawid_skene":
            p = ds["uncalibrated_support"]
            if p >= 0.99:
                upper.append((p, gold))
            elif p <= 0.01:
                lower.append((p, gold))
    rules = {}
    for name, pairs in confusion.items():
        decisions = sum(n for (_, label), n in pairs.items() if label in BINARY)
        correct = sum(pairs[k, k] for k in BINARY)
        rules[name] = dict(classification(pairs, LABELS), decisive=rate(decisions, len(rows)),
                           false_decisive=decisions - correct, precision_decisive=rate(correct, decisions))
    tails = {"combined": tail_stats(upper + lower), "p_ge_099": tail_stats(upper), "p_le_001": tail_stats(lower)}
    return dict(rules=rules, ds_usage=usage, em_extremes=tails,
                changed_cases=changed_cases, changed_votes=changed_votes)


def stress(data):
    if data.get("synthetic") is not True or not data["model"]["usable"]:
        raise ValueError("Expected saved synthetic control with an enabled dev model")
    train, holdout = data["dev"]["predictions"], data["test"]["predictions"]
    if not train or not holdout or {r["event_group"] for r in train} & {r["event_group"] for r in holdout}:
        raise ValueError("Expected non-empty and disjoint synthetic event groups")
    return {
        "synthetic": True, "dev_n": len(train), "test_n": len(holdout),
        "original": evaluate(holdout, data["model"], copied=False),
        "hidden_copying": evaluate(holdout, data["model"], copied=True),
        "interpretation": [
            "Одна замороженная модель dev и одни и те же искусственные контрольные события.",
            "Во втором сценарии все доступные издатели повторяют первый доступный голос в порядке JSON. "
            "Идентификаторы сохранены. Отсутствующие голоса не добавляются.",
            "При равенстве голосов простое большинство воздерживается. Порог равных голосов строго выше 80%.",
            "Хвосты включают только расчёты EM с p ≥ 0,99 или p ≤ 0,01. "
            "overconfidence_pp — наблюдаемая доля ошибок минус средняя min(p,1−p) в процентных пунктах. "
            "p не калибрована. Результаты иллюстрируют риск скрытых зависимостей на синтетике.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--synthetic", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = stress(json.loads(args.synthetic.read_text(encoding="utf-8")))
    text = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)


if __name__ == "__main__":
    main()
