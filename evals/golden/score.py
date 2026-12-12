"""Метрики агента на голден-сете: вердикт, тип высказывания и подтверждающие ссылки."""
from collections import Counter
from urllib.parse import urlsplit

LABELS = ("supports", "refutes", "insufficient_data")
DECISIVE = ("supports", "refutes")


def norm_url(url):
    parts = urlsplit(url.strip())
    host = (parts.hostname or "").removeprefix("www.")
    path = parts.path.rstrip("/").lower()
    return f"{host}{path}?{parts.query}" if parts.query else f"{host}{path}"


def host(url):
    return (urlsplit(url).hostname or "").removeprefix("www.")


def overlap(a, b):
    return max(0, min(a[1], b[1]) - max(a[0], b[0]))


def match_cards(task, output):
    """Каждому эталонному тезису — карточка агента с наибольшим пересечением span."""
    cards = [c for c in output.get("cards", []) if c.get("span")]
    used, pairs = set(), []
    for claim in task.claims:
        scored = [(overlap(claim.span, c["span"]), i) for i, c in enumerate(cards) if i not in used]
        best = max(scored, default=(0, None))
        if best[0] > 0:
            used.add(best[1])
            pairs.append((claim, cards[best[1]]))
        else:
            pairs.append((claim, None))
    return pairs, len(cards) - len(used)


def card_links(card):
    return [e for e in card.get("evidence", [])
            if e.get("stance") == card.get("verdict") and e.get("direct") and e.get("covers_conditions")]


def score_task(task, output):
    pairs, extra = match_cards(task, output)
    rows = []
    for claim, card in pairs:
        predicted = card.get("verdict") if card else None
        links = card_links(card) if card else []
        gold_urls = {norm_url(e.url) for e in claim.evidence}
        gold_hosts = {host(e.url) for e in claim.evidence}
        rows.append({
            "task_id": task.id, "quote": claim.quote[:80], "kind": claim.kind, "pred_kind": card and card["kind"],
            "label": claim.label, "pred": predicted, "status": card["status"] if card else "missing",
            "links": len(links),
            "links_gold_url": sum(norm_url(e["url"]) in gold_urls for e in links),
            "links_gold_host": sum(host(e["url"]) in gold_hosts for e in links),
        })
    return rows, extra


def f1(tp, fp, fn):
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0


def summarize(rows, extra_cards):
    facts = [r for r in rows if r["kind"] == "fact"]
    pairs = Counter((r["label"], r["pred"]) for r in facts)
    per_label = {}
    for label in LABELS:
        tp = pairs[(label, label)]
        fp = sum(v for (g, p), v in pairs.items() if p == label and g != label)
        fn = sum(v for (g, p), v in pairs.items() if g == label and p != label)
        per_label[label] = round(f1(tp, fp, fn), 3)
    decisive = [r for r in facts if r["pred"] in DECISIVE]
    links = sum(r["links"] for r in decisive)
    return {
        "claims": len(rows),
        "facts": len(facts),
        "verdict_accuracy": round(sum(r["label"] == r["pred"] for r in facts) / len(facts), 3) if facts else None,
        "macro_f1": round(sum(per_label.values()) / len(LABELS), 3),
        "f1_by_label": per_label,
        "kind_accuracy": round(sum(r["kind"] == r["pred_kind"] for r in rows) / len(rows), 3) if rows else None,
        "decisive_cards": len(decisive),
        "false_decisive": sum(r["pred"] != r["label"] for r in decisive),
        "incomplete_or_missing": sum(r["status"] in ("incomplete", "missing") for r in rows),
        "extra_cards": extra_cards,
        "supporting_links": links,
        "supporting_links_gold_url_share": round(sum(r["links_gold_url"] for r in decisive) / links, 3)
        if links else None,
        "supporting_links_gold_host_share": round(sum(r["links_gold_host"] for r in decisive) / links, 3)
        if links else None,
        "confusion": {f"{g}->{p}": v for (g, p), v in sorted(pairs.items(), key=str)},
    }
