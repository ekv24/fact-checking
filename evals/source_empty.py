"""Контрфактическая проверка правила «пустой поиск по названному источнику → refutes».

python -m evals.source_empty dev --tasks .scratch/stage-eval/dec16/dev.jsonl \
    --runs .scratch/golden-runs/dev-smoke --out .scratch/stage-eval/dec16/empty-dev.json

Читает только сохранённые результаты. Исходные карточки и вердикты не меняются.
Единица сравнения — эталонный факт в задании с сохранённым отчётом.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

from evals.stage_score import LABELS, classification, match, rate
from fact_agent.heuristics import SITE, diagnose


def attempts(card):
    """Keep the chronology and status of every step, without storing page bodies."""
    for block in card.get("trace", []):
        for step in block.get("steps", []):
            branch, op = step.get("branch"), step.get("operation")
            query = step.get("query") or ""
            target = None
            if branch == "telegram":
                op = "search" if query else "channel"
                if step.get("channel"):
                    target = "@" + step["channel"].lstrip("@").casefold()
            elif branch == "yandex" and op == "search":
                domains = {h.removeprefix("www.") for h in SITE.findall(query.casefold())}
                if len(domains) == 1:
                    target = domains.pop()
            fields = {k: step[k] for k in ("query", "returned", "cache", "skipped_forwards", "retry_after")
                      if k in step}
            yield dict(round=block.get("round"), branch=branch, operation=op or "unknown",
                       status=step.get("status", "unknown"), target=target,
                       matched=len(step["matched"]) if "matched" in step else None,
                       hits=len(step["hits"]) if "hits" in step else None, **fields)


def _empty(step):
    return step["status"] == "empty" and not any(
        step.get(k) for k in ("hits", "matched", "returned", "skipped_forwards")
    )


def predict(card):
    """No gold labels are used to detect sources or to change predictions."""
    status = card.get("status", "unknown") if card is not None else "missing"
    card = card or {}
    baseline = status if status in {"missing", "incomplete"} else card.get("verdict") or "no_verdict"
    steps = list(attempts(card))
    sources = diagnose(card)["sources"]
    empty = []
    for source in sources:
        # diagnose also checks generic hits, reads and evidence for this source across all rounds.
        ids = [i for i, step in enumerate(steps) if step["target"] == source["source"]]
        source["attempt_indices"] = ids
        if source["status"] == "empty" and ids and all(_empty(steps[i]) for i in ids):
            empty.append(source["source"])
    eligible = status == "completed" and card.get("kind") == "fact" and baseline in LABELS
    signal = eligible and bool(empty)
    alternative = "refutes" if signal else baseline
    return dict(claim_id=card.get("claim_id"), kind=card.get("kind"), status=status, gap=card.get("gap"),
                baseline=baseline, counterfactual=alternative, eligible=eligible, signal=signal,
                changed=baseline != alternative, empty_sources=empty, sources=sources, attempts=steps)


def _rows(task, output):
    cards = output["cards"]
    index = {id(card): i for i, card in enumerate(cards)}
    for card in cards:
        if card.get("span") and "quote" in card:
            a, b = card["span"]
            if not 0 <= a < b <= len(task["text"]) or task["text"][a:b] != card["quote"]:
                raise ValueError(f"Цитата тезиса не совпадает с заданием {task['id']}")
    # match emits one row per gold claim in order, then unmatched cards.
    for i, (gold, card) in enumerate(match(task["claims"], cards)):
        yield dict(task_id=task["id"], event_group=task.get("event_group"), split=task["split"],
                   run_status=output.get("status", "unknown"), gold_index=i if gold else None,
                   card_index=index.get(id(card)), gold_kind=gold["kind"] if gold else "extra",
                   gold=gold.get("label") if gold else None, **predict(card))


def summarize(rows):
    facts = [r for r in rows if r["gold_kind"] == "fact"]
    cards = [r for r in rows if r["card_index"] is not None]
    eligible = [r for r in cards if r["eligible"]]
    named = [r for r in eligible if r["sources"]]
    triggered = [r for r in facts if r["signal"]]
    changed = [r for r in triggered if r["changed"]]
    attempts_by_status = defaultdict(Counter)
    targeted = Counter()
    for row in cards:
        for step in row["attempts"]:
            attempts_by_status[f"{step['branch']}.{step['operation']}"][step["status"]] += 1
        for source in row["sources"]:
            targeted.update(row["attempts"][i]["status"] for i in source["attempt_indices"])

    def signal_rate(group):
        return rate(sum(r["signal"] for r in group), len(group))

    return {
        "baseline": classification(Counter((r["gold"], r["baseline"]) for r in facts), LABELS),
        "counterfactual": classification(Counter((r["gold"], r["counterfactual"]) for r in facts), LABELS),
        "attempt_status": dict(attempts_by_status),
        "named_attempt_status": targeted,
        "named_source_status": Counter(s["status"] for r in cards for s in r["sources"]),
        "signals": {
            "all_cards": signal_rate(cards),
            "eligible_fact_cards": signal_rate(eligible),
            "eligible_fact_cards_naming_a_source": signal_rate(named),
            "gold_facts": signal_rate(facts),
            "by_gold_label": {label: signal_rate([r for r in facts if r["gold"] == label]) for label in LABELS},
            "outside_gold_facts": Counter(r["gold_kind"] for r in cards if r["signal"] and r["gold_kind"] != "fact"),
            "gold_labels": Counter(r["gold"] for r in triggered),
            "precision_for_refutes": rate(sum(r["gold"] == "refutes" for r in triggered), len(triggered)),
            "already_refutes": len(triggered) - len(changed),
            "changed_facts": rate(len(changed), len(facts)),
            "improved": sum(r["gold"] == r["counterfactual"] for r in changed),
            "regressed": sum(r["gold"] == r["baseline"] for r in changed),
            "wrong_to_wrong": sum(r["gold"] not in (r["baseline"], r["counterfactual"]) for r in changed),
            "change_by_baseline_and_gold": Counter(f"{r['baseline']}|{r['gold']}" for r in changed),
        },
    }


def evaluate(tasks, runs):
    missing, rows, runs_by_status = [], [], Counter()
    seen = set()
    for task in tasks:
        key = task["id"]
        if not re.fullmatch(r"[a-z0-9_]+", key) or key in seen:
            raise ValueError(f"Некорректный или повторный ID задания {key!r}")
        seen.add(key)
        path = runs / f"{key}.json"
        if not path.is_file():
            missing.append(key)
            continue
        report = json.loads(path.read_text(encoding="utf-8-sig"))
        output = report.get("agent_output", report.get("output", report))
        if report.get("input_text", task["text"]) != task["text"] or "cards" not in output:
            raise ValueError(f"Вход или формат отчёта не совпадает с заданием {key}")
        runs_by_status[output.get("status", "unknown")] += 1
        rows.extend(_rows(task, output))
    return {
        "rule": "Офлайн. Для завершённой карточки факта достаточно одного явно названного источника "
                "с исключительно пустыми целевыми запросами, без найденных материалов или ошибок по нему. "
                "Тогда заменяем вердикт на refutes. В реальной проверке пустая выдача не доказывает ложность.",
        "tasks": dict(selected=len(seen), scored=runs_by_status.total(), missing_ids=missing, status=runs_by_status),
        **summarize(rows), "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("split", choices=("dev", "test"), nargs="?", default="dev")
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not args.runs.is_dir():
        parser.error("Нужен существующий каталог сохранённых отчётов")
    if args.out.resolve() == args.tasks.resolve() or args.out.resolve().parent == args.runs.resolve():
        parser.error("Сохраните сравнение отдельно от входных данных и исходных отчётов")
    try:
        raw = args.tasks.read_text(encoding="utf-8-sig")
        tasks = (json.loads(line) for line in raw.splitlines() if line.strip())
        selected = [task for task in tasks
                    if task["split"] == args.split and task["annotation"]["status"] in {"labeled", "checked"}]
        if not selected:
            parser.error("Нет размеченных заданий в указанной части")
        report = evaluate(selected, args.runs)
        args.out.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=args.out.parent, mode="w", encoding="utf-8", delete=False) as file:
            json.dump(report, file, ensure_ascii=False, indent=2)
        Path(file.name).replace(args.out)
    except (OSError, KeyError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps({k: report[k] for k in ("attempt_status", "named_source_status", "signals")},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
