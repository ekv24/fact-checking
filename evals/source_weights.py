"""Офлайн-проверка агрегации и применимости бинарного Dawid–Skene.

python -m evals.source_weights --synthetic
python -m evals.source_weights --dev-jsonl DEV.jsonl --dev-run-dir DEV_DIR
Добавьте --test-jsonl TEST.jsonl --test-run-dir TEST_DIR для отложенной оценки.

Dev и test поступают раздельно. В fit нет полей с тестовыми ответами. Калибровка
вероятностей и доказательство условной независимости не входят в эксперимент.
"""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from itertools import combinations
import json
from math import exp, log
from pathlib import Path
import random
import re
from urllib.parse import urlsplit

from evals.stage_score import LABELS, classification, match, rate, web_steps

YES, NO, UNKNOWN = LABELS
BINARY = (YES, NO)
# Заранее выбранные предохранители пилота. Их выполнение не доказывает идентифицируемость.
LIMITS = dict(min_sources=3, events_per_source=20, events_per_stance=5,
              events_per_edge=10, events_with_three=10, anchor_events_per_label=5,
              max_parameter_shift=0.15, min_known_votes=2, lower=0.2, upper=0.8)
TG_PUBLISHERS = {"centralbank_russia": "cbr.ru", "tass_agency": "tass.ru", "rbc_news": "rbc.ru"}


@dataclass(frozen=True)
class Observation:
    split: str
    event: str
    votes: dict[str, str]
    anchor: str | None = None  # Только независимо проверенная метка dev.


@dataclass(frozen=True)
class Case:
    key: str
    row: Observation
    label: str
    direct: str | None
    status: str
    reads: tuple | None = None


def source(e):
    url = urlsplit(e.get("url") or "")
    host = (url.hostname or "").removeprefix("www.")
    name = str(e.get("source_id") or "").lower().removeprefix("www.")
    if host in {"t.me", "telegram.me"}:
        channel = url.path.strip("/").removeprefix("s/").split("/")[0].lower()
        return TG_PUBLISHERS.get(channel) or (name if name.startswith("tg:") else "tg:" + channel)
    return host or name


def collect_votes(evidence, stats=None):
    """Схлопываем одного издателя, явные группы происхождения и совпавшие цитаты.

    Неизвестный автор общей цитаты даёт максимум один голос при равных весах.
    Локальный идентификатор такой группы нельзя использовать для обучения.
    """
    if stats is None:
        stats = Counter()
    groups = []
    publishers = set()
    for e in evidence:
        stats["evidence"] += 1
        if e.get("stance") not in BINARY:
            stats["context"] += 1
            continue
        if not e.get("direct") or e.get("forwarded"):
            stats["indirect"] += 1
            continue
        if not e.get("covers_conditions"):
            stats["partial_conditions"] += 1
            continue
        quote = " ".join((e.get("quote") or "").casefold().split())
        owner = e.get("observer_id") or e.get("origin_source_id") or source(e)
        if not quote or not owner:
            stats["missing_quote_or_owner"] += 1
            continue
        owner = str(owner).lower().removeprefix("www.")
        stats["direct_and_covered"] += 1
        stats["same_publisher_repeats"] += owner in publishers
        publishers.add(owner)
        keys = {("owner", owner), ("quote", quote)}
        origin = e.get("origin_group") or e.get("origin_id")
        if origin:
            keys.add(("origin", origin))
        stances = {e["stance"]}
        # Одна запись может связать два прежних кластера через издателя и общую цитату.
        for existing, labels in groups[:]:
            if keys & existing:
                groups.remove((existing, labels))
                keys.update(existing)
                stances.update(labels)
        groups.append((keys, stances))
    votes = {}
    stats["cross_publisher_merges"] += len(publishers) - len(groups)
    for i, (keys, labels) in enumerate(groups):
        if len(labels) != 1:
            stats["conflicting_groups"] += 1
            continue
        owners = [name for kind, name in keys if kind == "owner"]
        owner = owners[0] if len(owners) == 1 else f"?copy:{i}"
        stats["unknown_origin_groups"] += len(owners) > 1
        votes[owner] = next(iter(labels))
    stats["votes"] += len(votes)
    return votes


def equal_rule(votes):
    for stance, n in Counter(votes.values()).items():
        if 5 * n > 4 * len(votes):
            return stance
    return UNKNOWN


def graph(rows, minimum=1):
    """Пересечение означает совместную позицию по тезису, размер ребра считаем по событиям."""
    events, pairs = defaultdict(set), defaultdict(set)
    per_stance, triple, anchors = defaultdict(set), set(), defaultdict(set)
    counts, cooccurrence, disagreed = Counter(), Counter(), Counter()
    histogram = Counter()
    for row in rows:
        names = sorted(row.votes)
        histogram[str(len(names)) if len(names) < 4 else "4+"] += 1
        if len(names) >= 3:
            triple.add(row.event)
        if row.anchor in BINARY and names:
            anchors[row.anchor].add(row.event)
        for name in names:
            events[name].add(row.event)
            counts[name] += 1
            per_stance[name, row.votes[name]].add(row.event)
        for a, b in combinations(names, 2):
            pairs[a, b].add(row.event)
            cooccurrence[a, b] += 1
            disagreed[a, b] += row.votes[a] != row.votes[b]
    neighbours = {name: set() for name in events}
    edges = []
    for (a, b), shared in sorted(pairs.items()):
        edges.append(dict(pair=[a, b], claims=cooccurrence[a, b], events=len(shared),
                          disagreements=disagreed[a, b]))
        if len(shared) >= minimum:
            neighbours[a].add(b)
            neighbours[b].add(a)
    components, left = [], set(events)
    while left:
        component, pending = set(), {min(left)}
        while pending:
            name = pending.pop()
            component.add(name)
            pending.update(neighbours[name] - component)
        left -= component
        components.append(sorted(component))
    return {
        "claims": len(rows),
        "sources_per_claim": {k: rate(histogram[k], len(rows)) for k in ("0", "1", "2", "3", "4+")},
        "events_with_three_or_more": len(triple),
        "anchor_events": {label: len(anchors[label]) for label in BINARY},
        "nodes": {name: dict(claims=counts[name], events=len(events[name]),
                             stance_events={k: len(per_stance[name, k]) for k in BINARY})
                  for name in sorted(events)},
        "edges": edges, "components": components, "min_edge_events": minimum,
    }


def _posterior(votes, prior, matrix):
    # matrix[s] = P(голос supports | истинный supports), P(голос supports | истинный refutes).
    odds = log(prior / (1 - prior))
    for name, value in votes.items():
        a, b = matrix[name]
        odds += log(a / b if value == YES else (1 - a) / (1 - b))
    return 1 / (1 + exp(-max(-700.0, min(700.0, odds))))


def _em(rows, *, correct=1.0, initial=0.8):
    """Сглаживание добавляет correct к диагонали и по единице к ошибкам и классам."""
    matrix = {name: (initial, 1 - initial) for name in sorted({s for row in rows for s in row.votes})}
    prior = 0.5
    for iteration in range(1, 501):
        counts = {s: [correct, 1., 1., correct] for s in matrix}
        mass = 0.0
        for row in rows:
            p = (float(row.anchor == YES) if row.anchor is not None
                 else _posterior(row.votes, prior, matrix))
            mass += p
            for name, stance in row.votes.items():
                col = int(stance == NO)
                counts[name][col] += p
                counts[name][2 + col] += 1 - p
        updated = {s: (a / (a + b), c / (c + d)) for s, (a, b, c, d) in counts.items()}
        prevalence = (mass + 1) / (len(rows) + 2)
        error = max(abs(prior - prevalence), _distance(updated, matrix))
        prior, matrix = prevalence, updated
        if error < 1e-8:
            break
    return dict(prevalence=prior, matrix=matrix, iterations=iteration, converged=error < 1e-8)


def _distance(left, right):
    return max((abs(a - b) for s in left for a, b in zip(left[s], right[s])), default=0.0)


def fit(rows):
    """Оцениваем матрицу строго на dev. Неустойчивая оценка доступна только в диагностике."""
    rows = list(rows)
    if any(r.split != "dev" or r.anchor not in (*BINARY, None)
           or any(v not in BINARY for v in r.votes.values()) for r in rows):
        raise ValueError("fit принимает только бинарные голоса и опорные метки dev")
    named = [replace(r, votes={s: v for s, v in r.votes.items() if not s.startswith("?")}) for r in rows]
    nodes = graph(named)["nodes"]
    core = {s for s, n in nodes.items() if n["events"] >= LIMITS["events_per_source"]
            and min(n["stance_events"].values()) >= LIMITS["events_per_stance"]}
    filtered = [replace(r, votes={s: v for s, v in r.votes.items() if s in core}) for r in named]
    overlap = graph(filtered, LIMITS["events_per_edge"])
    reasons = []
    if len(core) < LIMITS["min_sources"]:
        reasons.append("too_few_recurring_sources_with_both_stances")
    if len(overlap["components"]) > 1:
        reasons.append("disconnected_overlap_graph")
    if overlap["events_with_three_or_more"] < LIMITS["events_with_three"]:
        reasons.append("insufficient_three_source_overlap")
    if min(overlap["anchor_events"].values()) < LIMITS["anchor_events_per_label"]:
        reasons.append("insufficient_independent_anchors")
    samples = [r for r in (named if reasons else filtered) if r.votes]
    result = dict(usable=False, reasons=reasons, limits=LIMITS.copy(), eligible_sources=sorted(core),
                  core_graph=overlap, fitted_claims=len(samples), diagnostic=None)
    if not samples:
        reasons.append("no_named_votes")
        return result
    model = _em(samples)
    trials = {"smoothing_1_1": model, "smoothing_3_1": _em(samples, correct=3.0),
              "reversed_initialization": _em(samples, initial=0.2)}
    for trial in trials.values():
        trial["max_shift"] = max(abs(model["prevalence"] - trial["prevalence"]),
                                 _distance(model["matrix"], trial["matrix"]))
    if not all(m["converged"] for m in trials.values()):
        reasons.append("em_not_converged")
    if max(m["max_shift"] for m in trials.values()) > LIMITS["max_parameter_shift"]:
        reasons.append("prior_or_initialization_sensitive")
    result.update(usable=not reasons, diagnostic=trials)
    return result


def predict(model, votes):
    """Применение замороженных параметров. Метка abstain не входит в бинарный EM."""
    def fallback(reason):
        return dict(verdict=equal_rule(votes), method="equal_gt80", reason=reason)
    if not model["usable"]:
        return fallback("model_disabled")
    if len(votes) < model["limits"]["min_known_votes"]:
        return fallback("too_few_votes")
    if not set(votes).issubset(model["eligible_sources"]):
        return fallback("unknown_or_rare_source")
    data = model["diagnostic"]["smoothing_1_1"]
    p = _posterior(votes, data["prevalence"], data["matrix"])
    label = YES if p > model["limits"]["upper"] else NO if p < model["limits"]["lower"] else UNKNOWN
    # Веса не могут заменить отсутствие подходящего прямого свидетельства.
    if label not in votes.values():
        label = UNKNOWN
    return dict(verdict=label, method="dawid_skene", uncalibrated_support=p)


def _checked(annotation):
    return annotation.get("status") == "checked" and any(
        name and name != annotation.get("labeled_by") and not name.lower().startswith(("llm", "model", "codex"))
        for name in annotation.get("checked_by", [])
    )


def load_split(path, run_dir, split):
    """Только локальные ответы. Не используем ссылку из разметки в качестве голоса."""
    if not run_dir.is_dir():
        raise ValueError(f"Нет каталога {run_dir}")
    tasks = [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    ids = {t["id"] for t in tasks}
    if not tasks or len(ids) != len(tasks) or any(t["split"] != split for t in tasks):
        raise ValueError(f"Требуется отдельный непустой {split}.jsonl с уникальными ID")
    cases, missing = [], []
    stats, reads, statuses = Counter(), Counter(), Counter()
    for task in tasks:
        key = task["id"]
        if not re.fullmatch(r"[a-z0-9_]+", key):
            raise ValueError("Неверный ID задания")
        ann = task["annotation"]
        if ann["status"] not in {"checked", "labeled"}:
            raise ValueError(f"Неразмеченное задание {key}")
        report_path = run_dir / f"{key}.json"
        if not report_path.is_file():
            missing.append(key)
            continue
        obj = json.loads(report_path.read_text(encoding="utf-8-sig"))
        output = obj.get("agent_output", obj.get("output", obj))
        if obj.get("input_text", task["text"]) != task["text"]:
            raise ValueError(f"Не совпадает вход задания {key}")
        for card in output["cards"]:
            if card.get("span") and "quote" in card:
                a, b = card["span"]
                if not 0 <= a < b <= len(task["text"]) or task["text"][a:b] != card["quote"]:
                    raise ValueError(f"Не совпадает цитата тезиса в {key}")
        for i, (gold, card) in enumerate(match(task["claims"], output["cards"])):
            if not gold or gold["kind"] != "fact":
                continue
            status = ("missing" if card is None else "not_fact" if card["kind"] != "fact" else card["status"])
            statuses[status] += 1
            publishers = None
            if card is None or "trace" in card:
                publishers = set()
                for _, step in web_steps(card or {}, "read"):
                    reads[step["status"]] += 1
                    if step["status"] == "ok":
                        publishers.add(source({"url": step.get("candidate_id") or step["url"]}))
                publishers = tuple(sorted(publishers - {""}))
            direct = card.get("verdict") if status == "completed" else None
            votes = collect_votes(card["evidence"], stats) if status == "completed" else {}
            anchor = (gold["label"] if split == "dev" and _checked(ann) and gold["label"] in BINARY else None)
            row = Observation(split, task["event_group"], votes, anchor)
            cases.append(Case(f"{key}:{i}", row, gold["label"], direct, status, publishers))
    info = dict(selected=len(tasks), saved=len(tasks) - len(missing), missing_ids=missing,
                facts_in_saved_tasks=len(cases), fact_status=statuses, web_read_attempts=reads, evidence=stats)
    return cases, info, ids, {t["event_group"] for t in tasks}


def _percentiles(values):
    ordered = sorted(values)
    return [round(ordered[round(p * (len(ordered) - 1))], 5) for p in (0.025, 0.975)]


def compare(cases, predictions):
    """Интервалы строятся на общих ресэмплах событий без переобучения модели."""
    by_event = defaultdict(list)
    for i, case in enumerate(cases):
        by_event[case.row.event].append(i)
    groups = list(by_event.values())
    result = {}
    for method, labels in predictions.items():
        pairs = Counter((c.label, p or "missing") for c, p in zip(cases, labels, strict=True))
        decisive = [(c.label, p) for c, p in zip(cases, labels) if p in BINARY]
        result[method] = dict(classification(pairs, LABELS),
                              decisive=rate(len(decisive), len(cases)),
                              false_decisive=sum(g != p for g, p in decisive),
                              precision_decisive=rate(sum(g == p for g, p in decisive), len(decisive)),
                              changed_from_direct=sum(p != c.direct for p, c in zip(labels, cases)),
                              bootstrap95=None)
    if len(groups) < 10:
        return result
    rng = random.Random(2179)
    samples = defaultdict(list)
    for _ in range(500):
        subset = [i for group in rng.choices(groups, k=len(groups)) for i in group]
        for method, labels in predictions.items():
            pairs = Counter((cases[i].label, labels[i]) for i in subset)
            accuracy = sum(pairs[k, k] for k in LABELS) / len(subset)
            macro = 0.
            for k in LABELS:
                denominator = sum(n * ((g == k) + (p == k)) for (g, p), n in pairs.items())
                if denominator:
                    macro += 2 * pairs[k, k] / denominator / len(LABELS)
            samples[method].append((accuracy, macro))
    for method, points in samples.items():
        result[method]["bootstrap95"] = {
            "accuracy": _percentiles([p[0] for p in points]),
            "macro_f1": _percentiles([p[1] for p in points]),
            "accuracy_delta_vs_direct": _percentiles(
                [p[0] - q[0] for p, q in zip(points, samples["direct_evidence_v1"])]),
        }
    return result


def summarize(cases, model, *, held_out, extra_rules=None):
    rows = [c.row for c in cases]
    # Идентификаторы групп без известного издателя не связываем между событиями.
    named = [replace(r, votes={s: v for s, v in r.votes.items() if not s.startswith("?")}) for r in rows]
    read = [replace(c.row, votes=dict.fromkeys(c.reads, "read"), anchor=None)
            for c in cases if c.reads is not None]
    methods = {
        "direct_evidence_v1": [c.direct for c in cases],
        "equal_gt80": [equal_rule(c.row.votes) if c.status == "completed" else None for c in cases],
        **(extra_rules or {}),
    }
    use, ds_methods = Counter(), []
    if held_out:
        predictions = []
        for c in cases:
            if c.status != "completed":
                predictions.append(None)
                ds_methods.append("not_completed_fact")
                use["not_completed_fact"] += 1
                continue
            prediction = predict(model, c.row.votes)
            predictions.append(prediction["verdict"])
            ds_methods.append(prediction.get("reason", "dawid_skene"))
            use[prediction.get("reason", "dawid_skene")] += 1
        if use["dawid_skene"]:
            methods["ds_with_equal_fallback"] = predictions
    ablation = {}
    for source_id in sorted({s for row in named for s in row.votes}):
        counts = Counter()
        for row in rows:
            if source_id not in row.votes:
                continue
            reduced = {s: v for s, v in row.votes.items() if s != source_id}
            counts["claims"] += 1
            counts["equal_changed"] += equal_rule(row.votes) != equal_rule(reduced)
            if held_out and use["dawid_skene"]:
                counts["ds_or_fallback_changed"] += (
                    predict(model, row.votes)["verdict"] != predict(model, reduced)["verdict"])
        ablation[source_id] = counts
    records = []
    for i, c in enumerate(cases):
        task_id, _, number = c.key.partition(":")
        records.append(dict(task_id=task_id, claim_no=int(number or "0"), event_group=c.row.event,
                            label=c.label, status=c.status, votes=c.row.votes, web_publishers=c.reads,
                            ds_usage=ds_methods[i] if held_out else None,
                            **{name: methods[name][i] if name in methods else None
                               for name in ("direct_evidence_v1", "equal_gt80", "ds_with_equal_fallback")}))
    read_graph = graph(read)
    del read_graph["anchor_events"]
    for node in read_graph["nodes"].values():
        del node["stance_events"]
    for edge in read_graph["edges"]:
        del edge["disagreements"]
    return dict(coverage=graph(rows)["sources_per_claim"], graph=graph(named), web_read_graph=read_graph,
                rules=compare(cases, methods), ds_usage=use, remove_publisher=ablation, predictions=records)


def experiment(dev_path, dev_dir, test_path=None, test_dir=None):
    cases, info, ids, events = load_split(dev_path, dev_dir, "dev")
    model = fit(c.row for c in cases)
    result = dict(model=model, dev=dict(inputs=info, **summarize(cases, model, held_out=False)))
    # Первое чтение данных test происходит после fit. Метки test используются только в compare().
    if test_path is not None:
        holdout, stats, other_ids, other_events = load_split(test_path, test_dir, "test")
        if ids & other_ids or events & other_events:
            raise ValueError("Между dev и test пересекаются ID заданий или группы событий")
        result["test"] = dict(inputs=stats, **summarize(holdout, model, held_out=True))
    return result


def synthetic():
    """Положительный контроль с заранее заданными независимыми ошибками, без продуктовых данных."""
    seed = 71127
    rng = random.Random(seed)
    # P(правильный голос | supports), P(правильный голос | refutes).
    profiles = {"a": (.72, .60), "b": (.82, .83), "c": (.94, .92), "d": (.90, .95), "e": (.61, .74)}

    def generate(split, size):
        cases = []
        for i in range(size):
            event = f"{split}_{i}"
            label = UNKNOWN if rng.random() < 0.12 else rng.choice(BINARY)
            votes = {}
            if label in BINARY:
                for s, (sensitivity, specificity) in profiles.items():
                    if rng.random() < 0.12:
                        continue
                    p = sensitivity if label == YES else 1 - specificity
                    votes[s] = YES if rng.random() < p else NO
            anchor = label if split == "dev" and label in BINARY and i % 2 == 0 else None
            row = Observation(split, event, votes, anchor)
            direct = next(iter(votes.values())) if len(set(votes.values())) == 1 else UNKNOWN
            cases.append(Case(event, row, label, direct, "completed"))
        return cases

    dev = generate("dev", 600)
    model = fit(c.row for c in dev)
    holdout = generate("test", 360)
    extra = defaultdict(list)
    copies = Counter()
    for case in holdout:
        votes = case.row.votes
        for n in (1, 2):
            subset = dict(list(votes.items())[:n])
            extra[f"equal_first_{n}"].append(equal_rule(subset))
        items = [dict(source_id=s, quote=f"Сообщение {s}", stance=v, direct=True, covers_conditions=True,
                      origin_group=s, observer_id=s) for s, v in votes.items()]
        if items:
            items.extend(dict(items[0], source_id=f"copy-{i}") for i in range(20))
        raw = {e["source_id"]: e["stance"] for e in items}
        extra["naive_20_copies_gt80"].append(equal_rule(raw))
        grouped = collect_votes(items, copies)
        extra["grouped_20_copies_gt80"].append(equal_rule(grouped))
    return dict(seed=seed, synthetic=True, true_sensitivity_specificity=profiles,
                design="12% недостаточных данных без голосов, остальные двух классов поровну в ожидании. "
                       "Пропуск источника с вероятностью 12%. Каждый второй бинарный dev имеет опорную метку. "
                       "20 копий первого доступного голоса добавлены после генерации.",
                copy_audit=copies, model=model, dev=summarize(dev, model, held_out=False),
                test=summarize(holdout, model, held_out=True, extra_rules=extra))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--synthetic", action="store_true")
    group.add_argument("--dev-jsonl", type=Path)
    parser.add_argument("--dev-run-dir", type=Path)
    parser.add_argument("--test-jsonl", type=Path)
    parser.add_argument("--test-run-dir", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.synthetic and any((args.dev_run_dir, args.test_jsonl, args.test_run_dir)):
        parser.error("Синтетический контроль запускается отдельно от реальных прогонов.")
    if not args.synthetic and (not args.dev_run_dir or bool(args.test_jsonl) != bool(args.test_run_dir)):
        parser.error("Для каждой части укажите пару --*-jsonl и --*-run-dir.")
    try:
        result = synthetic() if args.synthetic else experiment(
            args.dev_jsonl, args.dev_run_dir, args.test_jsonl, args.test_run_dir)
    except (OSError, KeyError, ValueError) as exc:
        parser.error(str(exc))
    result["interpretation"] = [
        "В правилах учитываются все факты заданий с сохранёнными ответами, включая сбои и пропуски тезисов.",
        "В predictions индекс claim_no начинается с нуля. Отсутствующий прогноз весов обозначен null.",
        "Текущий direct_evidence_v1 взят из карточек. Другие правила пересчитывают те же свидетельства "
        "при том же раннем завершении поиска.",
        "Покрытие включает явные однозначные голоса. Граф голосов исключает копии с неизвестным автором. "
        "Граф чтения учитывает успешно прочитанные веб-хосты независимо от позиции.",
        "Сводятся www и основной домен, известные каналы, явно указанные группы и одинаковые цитаты. "
        "Независимость издателей, атрибуция и достоверность исходного текста отдельно не установлены.",
        "Элементы matrix — P(голос supports | supports), P(голос supports | refutes). При usable=false "
        "это лишь демонстрация зависимости от априорных параметров, для прогнозов они заблокированы.",
        "Пороги применимости — условия эксперимента. Оценки описывают также ошибки отбора и извлечения цитат. "
        "Вероятности не калиброваны. Единой гарантии идентифицируемости нет.",
        "Интервалы 95% — 500 парных бутстрэп-выборок по группам событий, минимум 10 групп, модель заморожена. "
        "Макро-F1 усредняется по трём классам, включая ноль для отсутствующего класса.",
    ]
    text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)


if __name__ == "__main__":
    main()
