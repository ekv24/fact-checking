"""Офлайн-оценка по Golden v2 и сохранённым отчётам fact_agent.pipeline.run.

python -m evals.stage_score --ref origin/review/golden-eval-v2-artifacts \
    --dataset live --split test --run-dir .scratch/golden-runs/v2
python -m evals.stage_score data/golden/v2/tasks.jsonl --split dev --run-dir RUN_DIR

Ожидается RUN_DIR/<id>.json. Читаются только имеющиеся прогоны, включая сбои.
Сопоставление по пересечению и нормализация URL совместимы с evals/golden/score.py.
Параллельно считаются строгие границы. Порядок запросов даёт наблюдаемый прирост.
Для причинного сравнения формулировок нужен отдельный контролируемый эксперимент.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
from urllib.parse import urlsplit

from evals.stage_coverage import DATA, read_file


KINDS = ("fact", "opinion", "unverifiable")
LABELS = ("supports", "refutes", "insufficient_data")
SEARCH_OK = {"ok", "empty", "filtered"}


def rate(n, total):
    return {"n": n, "total": total, "rate": round(n / total, 5) if total else None}


def metrics(tp, predicted, expected):
    return {"precision": rate(tp, predicted), "recall": rate(tp, expected),
            "f1": round(2 * tp / (predicted + expected), 5) if predicted + expected else None}


def classification(pairs, labels):
    by_label = {label: metrics(pairs[label, label],
                               sum(v for (_, p), v in pairs.items() if p == label),
                               sum(v for (g, _), v in pairs.items() if g == label))
                for label in labels}
    # Как в Golden, отсутствующий класс даёт 0 в макросреднем по фиксированному набору.
    n = sum(v for (g, _), v in pairs.items() if g in labels)
    return {"accuracy": rate(sum(pairs[k, k] for k in labels), n),
            "macro_f1": round(sum(m["f1"] or 0 for m in by_label.values()) / len(labels), 5) if n else None,
            "by_label": by_label, "confusion": {f"{g}->{p}": v for (g, p), v in sorted(pairs.items())}}


def kind_metrics(kinds):
    results = classification(kinds, KINDS)
    found = {(g, p): n for (g, p), n in kinds.items() if g in KINDS and p in KINDS}
    total = sum(found.values())
    results["accuracy_when_matched"] = rate(sum(n for (g, p), n in found.items() if g == p), total)
    results["fact_vs_nonfact_accuracy_when_matched"] = rate(
        sum(n for (g, p), n in found.items() if (g == "fact") == (p == "fact")), total)
    return results


def match(claims, cards):
    """Максимальное положительное пересечение в порядке разметки, без повторного зачёта."""
    free = {i: c for i, c in enumerate(cards) if c.get("span")}
    for claim in claims:
        a, b = claim["span"]
        size, i = max(((min(b, c["span"][1]) - max(a, c["span"][0]), i)
                       for i, c in free.items()), default=(0, None))
        yield claim, free.pop(i) if size > 0 else None
    for i, card in enumerate(cards):
        if i in free or not card.get("span"):
            yield None, card


def norm_url(url):
    parts = urlsplit(url.strip())
    return ((parts.hostname or "").removeprefix("www.") + parts.path.rstrip("/").lower()
            + ("?" + parts.query if parts.query else ""))


def normalized(text):
    return " ".join(text.split())


def web_steps(card, operation):
    for block in card.get("trace", []):
        for step in block["steps"]:
            if step.get("branch") == "yandex" and step.get("operation") == operation:
                yield block["round"], step


def web_stats(cards):
    """Технические показатели включают все веб-вызовы, в том числе у лишних карточек."""
    searches, reads, methods = Counter(), Counter(), Counter()
    accepted = discarded = 0
    for card in cards:
        searches.update(s["status"] for _, s in web_steps(card, "search"))
        for _, step in web_steps(card, "read"):
            reads[step["status"]] += 1
            info = step.get("excerpt", {})
            scope = info.get("parser_scope")
            if step["status"] == "ok" and scope and not scope.startswith("pdf"):
                methods[info.get("method", "unknown")] += 1
        if "trace" in card:
            accepted += len(card.get("evidence", []))
            discarded += sum(d["reason"] == "quote_mismatch" for block in card["trace"]
                             for d in block.get("discarded", []))
    anchors = sum(methods[k] for k in ("snippet_exact", "snippet_normalized", "snippet_fragment"))
    return {"search_status": searches, "read_status": reads,
            "search_success": rate(sum(searches[k] for k in SEARCH_OK), searches.total()),
            "read_success": rate(reads["ok"], reads.total()), "html_methods": methods,
            "html_anchor_given_snippet": rate(anchors, anchors + methods["query_fallback"]),
            "html_anchor_all_reads_with_method": rate(anchors, methods.total() - methods["unknown"]),
            "quote_passed_agent_text_check": rate(accepted, accepted + discarded)}


def cumulative(first, length, total):
    result, running = [], 0
    for i in range(1, length + 1):
        running += first[i]
        result.append({"index": i, "new": first[i], "cumulative": rate(running, total)})
    return result


def known_sources(pairs):
    """Единица учёта — пара (тезис, известный URL), включая пропущенные тезисы."""
    counts, decisions, per_query, per_round = Counter(), Counter(), Counter(), Counter()
    first_read = Counter()
    queries = rounds = 0
    for claim, card in pairs:
        if not claim or not claim["evidence"]:
            continue
        urls = {norm_url(e["url"]) for e in claim["evidence"] if e["stance"] == claim["label"]}
        searches = list(web_steps(card or {}, "search"))
        reads = list(web_steps(card or {}, "read"))
        trace = (card or {}).get("trace", [])
        attempts = [s for _, s in searches if s["status"] in SEARCH_OK]
        # Архивные ответы могут не содержать исходную выдачу или даже весь trace.
        has_trace = card is None or "trace" in card
        has_hits = has_trace and all("hits" in s for s in attempts)
        has_matches = has_trace and all("matched" in s for s in attempts)
        queries = max(queries, len(searches))
        rounds = max([rounds] + [b["round"] for b in trace])
        for url in urls:
            counts["known"] += 1
            quotes = {normalized(e["quote"]) for e in claim["evidence"]
                      if norm_url(e["url"]) == url and e["stance"] == claim["label"]}
            if has_hits:
                counts["raw_observed"] += 1
                counts["attempted"] += bool(searches)
                for i, (r, s) in enumerate(searches, 1):
                    if any(norm_url(h["url"]) == url for h in s.get("hits", [])[:5]):
                        per_query[i] += 1
                        per_round[r] += 1
                        break
            if has_matches:
                counts["filtered_observed"] += 1
                counts["after_filter"] += any(norm_url(u) == url for s in attempts for u in s["matched"])
            if has_trace:
                counts["trace_observed"] += 1
                pages = []
                for number, step in reads:
                    if step["status"] == "ok" and norm_url(step.get("candidate_id") or step["url"]) == url:
                        if not pages:
                            first_read[number] += 1
                        pages.append(step)
                counts["read"] += bool(pages)
                windows = [normalized(s["excerpt_text"]) for s in pages if s.get("excerpt_text")]
                if windows:
                    counts["windows"] += 1
                    counts["contains"] += any(q in text for q in quotes for text in windows)
                votes = [d["decision"] for b in trace for d in b.get("critic", [])
                         if norm_url(d["candidate_id"]) == url]
                decisions.update(votes)
                counts["kept"] += "keep" in votes
            evidence = [e for e in (card or {}).get("evidence", [])
                        if norm_url(e["url"]) == url and e["stance"] == claim["label"]
                        and e.get("direct") and e.get("covers_conditions")]
            counts["direct"] += bool(evidence)
            if all(e.get("quote") for e in evidence):
                counts["quote_observed"] += 1
                counts["exact"] += any(normalized(e["quote"]) in quotes for e in evidence)
    return {
        "claim_url_pairs": counts["known"],
        "raw_top5": rate(per_query.total(), counts["raw_observed"]),
        "raw_top5_given_search_attempt": rate(per_query.total(), counts["attempted"]),
        "raw_by_query": cumulative(per_query, queries, counts["raw_observed"]),
        "raw_by_round": cumulative(per_round, rounds, counts["raw_observed"]),
        "after_host_filter": rate(counts["after_filter"], counts["filtered_observed"]),
        "read_final_url": rate(counts["read"], counts["trace_observed"]),
        "read_by_round": cumulative(first_read, rounds, counts["trace_observed"]),
        "gold_quote_in_saved_window": rate(counts["contains"], counts["windows"]),
        "critic_decisions": decisions,
        "keep_given_decision": rate(decisions["keep"], decisions.total()),
        "kept": rate(counts["kept"], counts["trace_observed"]),
        "direct_full_coverage_same_stance": rate(counts["direct"], counts["known"]),
        "also_exact_gold_quote": rate(counts["exact"], counts["quote_observed"]),
    }


def score(tasks, run_dir):
    missing, pairs, cards = [], [], []
    statuses, kinds, verdicts, searched, fact_status = Counter(), Counter(), Counter(), Counter(), Counter()
    strict = matched = n_claims = 0
    seen = set()
    for task in tasks:
        task_id = task["id"]
        if not re.fullmatch(r"[a-z0-9_]+", task_id) or task_id in seen:
            raise ValueError(f"Недопустимый или повторный ID задания {task_id!r}")
        seen.add(task_id)
        path = run_dir / f"{task_id}.json"
        if not path.is_file():
            missing.append(task_id)
            continue
        obj = json.loads(path.read_text(encoding="utf-8-sig"))
        output = obj.get("agent_output", obj.get("output", obj))
        if obj.get("input_text", task["text"]) != task["text"] or "cards" not in output:
            raise ValueError(f"Проверьте вход и формат отчёта {path}")
        statuses[output.get("status", "unknown")] += 1
        claims = task["claims"]
        predictions = output["cards"]
        for card in predictions:
            if card.get("span") and "quote" in card:
                a, b = card["span"]
                if not 0 <= a < b <= len(task["text"]) or task["text"][a:b] != card["quote"]:
                    raise ValueError(f"Цитата тезиса не совпадает с заданием {task_id}. Проверьте версию набора.")
        n_claims += len(claims)
        cards.extend(predictions)
        gold = Counter(tuple(c["span"]) for c in claims)
        pred = Counter(tuple(c["span"]) for c in predictions if c.get("span"))
        strict += (gold & pred).total()
        pairs.extend(match(claims, predictions))
    for claim, card in pairs:
        kind = claim["kind"] if claim else "extra"
        kinds[kind, card["kind"] if card else "missing"] += 1
        if not claim:
            continue
        matched += card is not None
        if card is None or "trace" in card:
            searched[kind, "observed"] += 1
            searched[kind, "search"] += any(web_steps(card or {}, "search"))
        if kind == "fact":
            status = "missing" if card is None else card.get("status", "unknown")
            fact_status[status] += 1
            label = status if status in {"missing", "incomplete"} else card.get("verdict") or "no_verdict"
            verdicts[claim["label"], label] += 1
    return {
        "tasks": {"selected": len(seen), "scored": statuses.total(), "missing_ids": missing, "status": statuses},
        "extraction": {"claims": n_claims, "cards": len(cards), "extra": len(cards) - matched,
                       "missing": n_claims - matched, "exact_span": metrics(strict, len(cards), n_claims),
                       "any_overlap": metrics(matched, len(cards), n_claims)},
        "kind": kind_metrics(kinds),
        "web_search_attempted_by_gold_kind": {k: rate(searched[k, "search"], searched[k, "observed"])
                                              for k in KINDS},
        "web": web_stats(cards), "known_sources": known_sources(pairs),
        "fact_verdict": dict(classification(verdicts, LABELS), card_status=fact_status),
        "interpretation": [
            "Только сохранённые задания. Пропущенные тезисы и незавершённые факты снижают точность.",
            "После извлечения используется жадное сопоставление по любому пересечению span, как в Golden.",
            "Макро-F1 усредняется по трём классам. Отсутствующий класс даёт ноль.",
            "Покрытие измерено по известным URL, полнота поиска в интернете неизвестна.",
            "Прирост по номеру запроса и раунда зависит от порядка и ранней остановки.",
            "Точные цитаты сравниваются после свёртки пробелов. Совпадение текста не гарантирует верный смысл.",
            "При недоступной телеметрии знаменатель уменьшается. Нулевой знаменатель даёт null.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("jsonl", nargs="?", type=Path)
    source.add_argument("--ref")
    parser.add_argument("--dataset", choices=("live", "tasks"), default="live")
    parser.add_argument("--split", choices=("test", "dev", "all"), default="test")
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    if not args.run_dir.is_dir():
        parser.error("Нужен существующий каталог с отчётами.")
    try:
        data = read_file(args.jsonl or DATA / f"{args.dataset}.jsonl", args.ref)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    tasks = [json.loads(line) for line in data.splitlines() if line.strip()]
    selected = [task for task in tasks if (args.split == "all" or task["split"] == args.split)
                and task["annotation"]["status"] in {"checked", "labeled"}]
    if not selected:
        parser.error("В указанном срезе нет размеченных заданий.")
    print(json.dumps(score(selected, args.run_dir), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
