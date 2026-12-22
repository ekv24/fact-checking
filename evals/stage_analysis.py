"""Offline diagnostic measures for a completed batch. No model or search access.

Use the same labeled split for source_empty and source_weights before calling this.
The output contains task identifiers and trace links, but no article, prompt or page text.
"""
import argparse
from collections import Counter, defaultdict
import csv
import json
from math import ceil
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np

from evals.stage_coverage import DATA, read_file
from evals.stage_score import LABELS, match, norm_url, normalized, rate, score, web_steps
from fact_agent.heuristics import aggregate, diagnose, SITE

DECISIVE = LABELS[:2]
SEED = 16122026
DRAWS = 5000


def latency(values):
    v = sorted(values)
    return dict(n=len(v), **{name: v[ceil(q * len(v)) - 1] if v else None
                             for name, q in [('p50', .5), ('p95', .95), ('max', 1)]})


def percentiles(values):
    valid = values[np.isfinite(values)]
    return np.percentile(valid, [2.5, 97.5]).round(5).tolist() if len(valid) else None


class Bootstrap:
    """Common event draws for every comparison, preserving all items in each group."""
    def __init__(self, events):
        self.events = sorted(set(events))
        n = len(self.events)
        rng = np.random.default_rng(SEED)
        self.w = rng.multinomial(n, [1/n] * n, size=DRAWS)

    def totals(self, rows):
        data = np.array([rows[key] for key in self.events])
        return np.vstack([data.sum(axis=0), self.w @ data])

    def ratio(self, records):
        rows = defaultdict(lambda: [0, 0])
        for event, num, den in records:
            rows[event][0] += num
            rows[event][1] += den
        n, d = self.totals(rows).T
        ci = percentiles(np.divide(n[1:], d[1:], out=np.full(DRAWS, np.nan), where=d[1:] > 0))
        return dict(**rate(int(n[0]), int(d[0])), ci=ci, contributing_groups=int(sum(row[1] > 0 for row in rows.values())))

    def rules(self, records, methods):
        result = {}
        for method in methods:
            rows = defaultdict(lambda: np.zeros(13, dtype=int))
            for r in records:
                row, y, p = rows[r["event"]], r["gold"], r[method]
                row[0] += 1
                row[1] += p == y
                row[2] += p in DECISIVE
                row[3] += p in DECISIVE and p != y
                for i, label in enumerate(LABELS):
                    row[4 + i] += y == label
                    row[7 + i] += p == label
                    row[10 + i] += p == y == label
            a = self.totals(rows)
            denom = a[:, 4:7] + a[:, 7:10]
            f1 = (2 * a[:, 10:] / np.maximum(1, denom)).mean(axis=1)
            with np.errstate(divide='ignore', invalid='ignore'):
                acc, precision = a[:, 1] / a[:, 0], 1 - a[:, 3] / a[:, 2]
            f1[a[:, 0] == 0] = np.nan
            if method == 'direct':
                base_f1, base_acc, base_wrong = f1, acc, a[:, 3]
            n, correct, decisive, wrong = map(int, a[0, :4])
            def measure(values):
                return dict(value=round(float(values[0]), 5) if np.isfinite(values[0]) else None,
                            ci=percentiles(values[1:]))
            result[method] = dict(n=n, correct=correct, decisive=decisive, false_decisive=wrong,
                precision=measure(precision), accuracy=measure(acc), macro_f1=measure(f1),
                delta_f1=measure(f1 - base_f1), delta_accuracy=measure(acc - base_acc),
                delta_false_decisive=measure(a[:, 3] - base_wrong),
                changed=sum(r[method] != r["direct"] for r in records))
        return result


def compare_windows(card):
    """Independently verify quoted text against the saved slice at the declared offset."""
    windows = defaultdict(list)
    for _, step in web_steps(card, "read"):
        if step["status"] == "ok" and "excerpt_text" in step:
            windows[step["candidate_id"]].append((step["excerpt"]["excerpt_span"][0], step["excerpt_text"]))
    for e in card["evidence"]:
        left, right = e["span"]
        yield any(left >= start and right <= start + len(text)
                  and text[left-start:right-start] == e["quote"]
                  for start, text in windows[e["candidate_id"]])


def source_path(gold, card):
    """One unit per unique gold URL for the labeled stance."""
    searches = list(web_steps(card, "search"))
    reads = list(web_steps(card, "read"))
    groups = defaultdict(list)
    for e in gold["evidence"]:
        if e["stance"] == gold["label"]:
            groups[norm_url(e["url"])].append(normalized(e["quote"]))
    for key, quotes in groups.items():
        def same(url):
            return norm_url(url) == key
        hits = [(i, num, rank) for i, (num, step) in enumerate(searches, 1)
                for rank, hit in enumerate(step.get("hits", [])[:5], 1) if same(hit["url"])]
        pages = [s for _, s in reads if s["status"] == "ok" and same(s["candidate_id"])]
        visible = any(q in normalized(s.get("excerpt_text", "")) for s in pages for q in quotes)
        critic = [d for b in card.get("trace", []) for d in b.get("critic", []) if same(d["candidate_id"])]
        votes = [e for e in card.get("evidence", []) if same(e["url"]) and e["direct"] and e["covers_conditions"]
                 and e["stance"] in DECISIVE]
        yield dict(searched=bool(searches), top5=bool(hits), first=bool(hits) and hits[0][0] == 1,
                   r1=bool(hits) and hits[0][1] == 1, top1=any(rank == 1 for _, _, rank in hits),
                   allowed=any(same(u) for _, s in searches for u in s.get("matched", [])),
                   attempted=any(same(s["url"]) or same(s.get("candidate_id", "")) for _, s in reads),
                   read=bool(pages), visible=visible, judged=bool(critic),
                   kept=any(d["decision"] == "keep" for d in critic),
                   decisive_vote=bool(votes), opposite=any(e["stance"] != gold["label"] for e in votes),
                   agreed=any(e["stance"] == gold["label"] for e in votes))


def shared_page_pairs(tasks, facts):
    """Single positive and negative in the same event on one URL, no fuzzy pairing."""
    groups = defaultdict(list)
    by_key = {(r["task"],r["index"]): r for r in facts}
    for task in tasks:
        for i, g in enumerate(task["claims"], 1):
            if g["kind"] != "fact" or g["label"] not in DECISIVE:
                continue
            urls = {norm_url(e["url"]) for e in g["evidence"] if e["stance"]==g["label"]}
            if len(urls) == 1:
                groups[task["event_group"], urls.pop()].append(by_key[task["id"], i])
    pairs = Counter()
    for rows in groups.values():
        if {r["gold"] for r in rows} != set(DECISIVE):
            continue
        if len(rows) != 2:
            pairs["ambiguous"] += 1
            continue
        pairs["total"] += 1
        pairs["both_correct"] += all(r["correct"] for r in rows)
        pairs["both_read"] += all(r["read"] for r in rows)
        pairs["both_correct_and_read"] += all(r["read"] and r["correct"] for r in rows)
        pairs["same_decisive"] += rows[0]["direct"] in DECISIVE and rows[0]["direct"] == rows[1]["direct"]
        pairs["any_abstain_or_failure"] += any(r["direct"] not in DECISIVE for r in rows)
    return pairs


def stats(runs, tasks, weights, empty, scopes):
    scores = score(tasks, runs)
    if scores["tasks"]["missing_ids"]:
        raise ValueError("Incomplete set of reports. Do not silently drop tasks.")
    cases, cards, task_rows = [], [], []
    counters, host_stats = defaultdict(Counter), defaultdict(Counter)
    predictions = {(p["task_id"], p["claim_no"]): p for p in weights["test"]["predictions"]}
    empty_rows = {(r["task_id"], r["gold_index"]): r for r in empty["rows"] if r["gold_kind"] == "fact"}
    cluster = Bootstrap(t["event_group"] for t in tasks)
    ratios = defaultdict(list)
    for t in tasks:
        key, event = t["id"], t["event_group"]
        report = json.loads((runs/(key+".json")).read_text())
        def add(name, n, d=1):
            ratios[name].append((event, int(n), int(d)))
        roster = report["cards"]
        pairs = list(match(t["claims"], roster))
        card_index = {id(card): i for i, card in enumerate(roster)}
        for card in roster:
            if "diagnostics" in card and diagnose(card) != card["diagnostics"]:
                raise ValueError("Saved diagnostics differ from the current rules")
        exact = (Counter(tuple(c["span"]) for c in t["claims"]) &
                 Counter(tuple(c["span"]) for c in roster if c.get("span"))).total()
        add("exact_recall", exact, len(t["claims"]))
        add("exact_precision", exact, len(roster))
        add("completed", report["status"] == "completed")
        n_good = 0
        for c in roster:
            cards.append(c)
            if c["kind"] == "fact":
                counters["gaps"][c.get("gap") or "decided"] += 1
                counters["rounds"][len(c["trace"])] += 1
                queries = [s for _, s in web_steps(c,"search")]
                add("planned",bool(queries))
                for i in range(1,8):
                    add(f"query_{i}",len(queries) >= i)
                for b in c["trace"]:
                    n = b["round"]
                    counters["searches_round"][n] += sum(s.get("operation")=="search" for s in b["steps"])
                    counters["reads_round"][n] += sum(s.get("operation")=="read" for s in b["steps"])
                add("site_given_search", any(SITE.search(s["query"].lower()) for s in queries), bool(queries))
                for _, step in web_steps(c,"search"):
                    counters["cache"][step.get("cache","unknown")] += 1
                    counters["hits"]["total"] += len(step.get("hits", []))
                    counters["hits"]["matched"] += len(step.get("matched", []))
                    add("site_query", bool(SITE.search(step["query"].lower())))
                for b in c["trace"]:
                    counters["critique"].update(d["decision"] for d in b.get("critic", []))
                    counters["discarded"].update(d["reason"] for d in b.get("discarded", []))
                for e, correct in zip(c["evidence"], compare_windows(c)):
                    counters["stance"][e["stance"]] += 1
                    add("coordinates", correct)
                    add("covered_direct", e["direct"] and e["covers_conditions"] and e["stance"] in DECISIVE)
                for _, s in web_steps(c, "read"):
                    host = (urlsplit(s["url"]).hostname or "unknown").removeprefix("www.")
                    host_stats[host][s["status"]] += 1
                    add("read", s["status"] == "ok")
                    if s["status"] != "ok":
                        continue
                    info = s["excerpt"]
                    pdf = info["parser_scope"].startswith("pdf")
                    counters["page_type"]["pdf" if pdf else "html"] += 1
                    add("window_limits", max(info["tokens_before"],info["tokens_after"]) <= 300)
                    if not pdf:
                        method = info["method"]
                        add("anchor", method.startswith("snippet_"), method != "no_snippet_fallback")
                        add("whole_snippet", method in ("snippet_exact","snippet_normalized"), method != "no_snippet_fallback")
        for i, (g, c) in enumerate(pairs):
            predicted = c.get("verdict") if c and c["status"] == "completed" else None
            if not g:
                counters["extras"][predicted or "no_verdict"] += 1
                continue
            kind, label = g["kind"], g["label"]
            correct = bool(c and c["kind"] == kind and c["status"] == "completed"
                           and (kind != "fact" or predicted == label))
            n_good += correct
            add("kind", c and c["kind"] == kind or False)
            known = list(source_path(g,c or {}))
            detail = dict(task=key, index=i+1, event=event, scope=scopes[key], origin=g["origin"],
                          kind=kind, predicted_kind=c["kind"] if c else None, gold=label, direct=predicted,
                          status=c["status"] if c else "missing", gap=c.get("gap") if c else "missing",
                          correct=correct, exact=bool(c and c["span"]==g["span"]),
                          rounds=len(c["trace"]) if c else 0, queries=sum(1 for _ in web_steps(c or {}, "search")),
                          known=len(known), top5=sum(s["top5"] for s in known), read=sum(s["read"] for s in known),
                          kept=sum(s["kept"] for s in known), visible=sum(s["visible"] for s in known),
                          agreed=sum(s["agreed"] for s in known), elapsed_ms=report["elapsed_ms"],
                          trace=report.get("langfuse_trace_id"), flags=",".join(sorted(set(
                              h["code"] for h in diagnose(c or {})["flags"]))))
            if kind == "fact":
                w, a = predictions[key, i], empty_rows[key, i]
                initial = a["baseline"] if a["baseline"] in LABELS else None
                if (w["label"] != label or predicted != w["direct_evidence_v1"] or a["gold"] != label
                        or initial != predicted or a["card_index"] != card_index.get(id(c))
                        or a["status"] != detail["status"] or a["event_group"] != event or w["event_group"] != event):
                    raise ValueError("Rule comparison uses a different report")
                detail.update(equal=w["equal_gt80"], empty=a["counterfactual"] if a["counterfactual"] in LABELS else None,
                              constant="supports" if i == 0 else None, oracle_constant="supports",
                              ds=w["ds_with_equal_fallback"], votes=len(w["votes"]), empty_signal=a["signal"])
                if label in DECISIVE:
                    has_targeted_empty = any(s["operation"]=="search" and s["status"]=="empty" and s["target"]
                                             for s in a["attempts"])
                    has_named_empty = any(a["attempts"][i]["status"]=="empty"
                                          for h in a["sources"] for i in h["attempt_indices"])
                    if has_targeted_empty:
                        counters["site_empty_attempt"][label] += 1
                    if has_named_empty:
                        counters["named_empty_attempt"][label] += 1
                if correct and predicted in DECISIVE:
                    add("correct_with_known_source",any(s["agreed"] for s in known))
                if predicted in DECISIVE:
                    counters["wrong_by_vote_count"][str(len(w["votes"]))+"_"+("right" if correct else "wrong")] += 1
                for flag in set(detail["flags"].split(",")) - {""}:
                    counters["flags_fact"][flag] += 1
                    if not correct:
                        counters["flags_missed"][flag] += 1
                if label == "refutes":
                    add("refutation_partial", "partial_refutation" in detail["flags"])
                add("by_scope_"+scopes[key],correct)
                add("by_origin_"+g["origin"],correct)
                add("recall_"+label,correct)
                if predicted in LABELS:
                    add("precision_"+predicted,correct)
                add("fact_identified", bool(c and c["kind"]=="fact"))
                add("fact_decisive",predicted in DECISIVE)
                add("conditional_verdict",correct,predicted in LABELS)
                add("abstention",predicted=="insufficient_data")
                for stage in (known or [{}]):
                    if correct:
                        reason = "correct"
                    elif not c or c["kind"] != "fact":
                        reason = "routing"
                    elif c["status"] != "completed":
                        reason = "incomplete"
                    elif not stage:
                        reason = "no_gold_url"
                    elif not stage["read"]:
                        reason = next((name for name in ("searched","top5","allowed","attempted","read")
                                       if not stage[name]), "read")
                    else:
                        reason = next((name for name in ("judged","kept","agreed") if not stage[name]), "final")
                    counters["first_gap"][reason] += 1
                    if stage:
                        if not correct:
                            counters["missed_with_quote"]["visible" if stage["visible"] else "not_visible"] += 1
                        if stage["visible"]:
                            counters["visible_by_prediction"][str(predicted)] += 1
                        for name, val in stage.items():
                            add("url_"+name,val)
                        add("url_keep_if_read",stage["kept"] and stage["read"],stage["read"])
                        add("url_visible_if_read",stage["visible"],stage["read"])
                        add("url_agreed_if_kept",stage["agreed"] and stage["kept"],stage["kept"])
                        add("url_gain_after_first",stage["top5"] and not stage["first"])
                        add("url_correct_elsewhere",correct and not stage["read"],not stage["read"])
                        add("url_correct_if_read",correct and stage["read"],stage["read"])
                        add("url_correct_if_visible",correct and stage["visible"],stage["visible"])
                        add("url_correct_if_kept",correct and stage["kept"],stage["kept"])
                detail.update(gap_bucket=reason)
            else:
                add("nonfact_not_routed",bool(c and c["kind"]!="fact"))
                add("nonfact_decisive",predicted in DECISIVE)
            cases.append(detail)
        good = n_good == len(roster) == len(t["claims"]) and report["status"] == "completed"
        add("all_correct",good)
        add("strict_task",good and exact == len(roster))
        task_rows.append(dict(task=key, elapsed_ms=report["elapsed_ms"], all_correct=good,
                              cards=len(roster), reason=report.get("reason"), status=report["status"]))
    methods = ["direct","constant","oracle_constant","empty","equal"]
    if "ds_with_equal_fallback" in weights["test"]["rules"]:
        methods.append("ds")
    facts = [r for r in cases if r["kind"]=="fact"]
    rules = cluster.rules(facts, methods)
    # stage_score rounds each class F1 to 5 decimals before averaging.
    # Here we round only after averaging, including for the paired resamples.
    diff = rules["direct"]["macro_f1"]["value"] - scores["fact_verdict"]["macro_f1"]
    if abs(diff) > 1.00001e-5:
        raise ValueError(f"Macro-F1 mismatch beyond rounding: {diff}")
    diag = aggregate(cards)
    del diag["ranked"]
    return dict(seed=SEED,draws=DRAWS,groups=len(cluster.events),rules=rules,diagnostics=diag,
                shared_page=shared_page_pairs(tasks, facts),
                ratios={k:cluster.ratio(v) for k,v in ratios.items()},counters=counters,hosts=host_stats,
                latency_ms=latency(r["elapsed_ms"] for r in task_rows),claims=cases,tasks=task_rows,
                multi_url=any(r['known'] > 1 for r in cases),scores=scores)


def costs(runs):
    calls = json.loads((runs/"calls.json").read_text())
    result = {}
    for api in ("llm","yandex"):
        rows = [c for c in calls if c["api"]==api]
        result[api] = dict(status=Counter(str(c["status"]) for c in rows),count=len(rows),
                           latency_ms=latency(c["ms"] for c in rows if "ms" in c))
    llm = [c for c in calls if c["api"]=="llm"]
    result["llm"].update(inputs=sum(c.get("inputs",0) for c in llm),outputs=sum(c.get("outputs",0) for c in llm),
                         reserved=sum("inputs" not in c for c in llm),rub=round(sum(c["rub"] for c in llm),4))
    result["yandex"].update(rub=round(.488*result["yandex"]["count"],4))
    if calls:
        result.update(first_call=min(c["started"] for c in calls),last_call=max(c["started"] for c in calls))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path, required=True)
    args = parser.parse_args()
    base, runs = args.artifacts, args.runs
    manifest = json.loads((runs/"manifest.json").read_text())
    if not manifest["ref"]:
        raise ValueError("Use a pinned data version")
    scopes = {r["id"]:r["provenance"]["scope"] for r in map(json.loads,
               read_file(DATA/"annotations.jsonl",manifest["ref"]).splitlines())}
    tasks = [json.loads(line) for line in (base/"test.jsonl").read_text().splitlines() if line.strip()]
    if {t["id"] for t in tasks} != set(manifest["ids"]):
        raise ValueError("Task list differs from run manifest")
    analysis = stats(runs,tasks,json.loads((base/"weights.json").read_text()),
                     json.loads((base/"empty.json").read_text()),scopes)
    analysis["costs"] = costs(runs)
    (base/"analysis.json").write_text(json.dumps(analysis,ensure_ascii=False,indent=2))
    with (base/"claims.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in analysis["claims"] for k in r)))
        writer.writeheader()
        writer.writerows(analysis["claims"])


if __name__ == "__main__":
    main()
