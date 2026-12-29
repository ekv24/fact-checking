"""Парное сравнение двух веб-прогонов Golden v2 без выдачи и текстов страниц."""
import argparse
from collections import Counter
import json
from pathlib import Path

from evals.golden.score import LABELS, score_task
from evals.stage_analysis import Bootstrap
from golden.io import load_tasks, read_jsonl, write_jsonl
from golden.release import DATA


def compact(task, folder):
    report = json.loads((folder / f"{task.id}.json").read_text(encoding="utf-8"))
    cards = []
    for card in report["cards"]:
        if card["span"] is not None:
            start, end = card["span"]
            if not 0 <= start < end <= len(task.text) or task.text[start:end] != card["quote"]:
                raise ValueError(f"{task.id}: вход не совпал с цитатой")
        elif card["status"] != "incomplete":
            raise ValueError(f"{task.id}: у завершённой карточки нет границ")
        cards.append({k: card[k] for k in ("span", "kind", "status", "verdict")})
    return cards


def compare(tasks, predictions):
    by_id = {row["id"]: row for row in predictions}
    if len(predictions) != len(by_id) or set(by_id) != {t.id for t in tasks}:
        raise ValueError("Нужна ровно одна пара ответов на каждое задание веб-теста")
    facts, transitions = [], Counter()
    for task in tasks:
        pair = by_id[task.id]
        for card in pair["before"] + pair["after"]:
            fact = card["kind"] == "fact" and card["status"] == "completed"
            allowed = LABELS if fact else (None,)
            if card["verdict"] not in allowed:
                raise ValueError(f"{task.id}: вердикт не соответствует типу или статусу карточки")
        old, _ = score_task(task, {"cards": pair["before"]})
        new, _ = score_task(task, {"cards": pair["after"]})
        for left, right in zip(old, new, strict=True):
            if left["kind"] != "fact":
                continue
            gold = left["label"]
            facts.append(dict(event=task.event_group, gold=gold,
                              direct=left["pred"], current=right["pred"]))
            transitions[left["pred"] == gold, right["pred"] == gold] += 1
    bootstrap = Bootstrap(t.event_group for t in tasks)
    rules = bootstrap.rules(facts, ["direct", "current"])
    return dict(tasks=len(tasks), groups=len(bootstrap.events),
                before=rules["direct"], after=rules["current"],
                corrected=transitions[False, True], regressed=transitions[True, False])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs", type=Path, help="Сокращённые ответы обоих прогонов в JSONL")
    parser.add_argument("--collect", type=Path, nargs=2, metavar=("BEFORE", "AFTER"),
                        help="Сначала собрать ответы из двух каталогов с полными результатами")
    args = parser.parse_args()
    tasks = [t for t in load_tasks(DATA / "live.jsonl") if t.split == "test"]
    if args.collect:
        before, after = args.collect
        rows = [dict(id=t.id, before=compact(t, before), after=compact(t, after)) for t in tasks]
        write_jsonl(args.pairs, rows)
    print(json.dumps(compare(tasks, read_jsonl(args.pairs)), indent=2))


if __name__ == "__main__":
    main()
