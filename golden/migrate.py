"""Перенос pilot_v2 в формат голден-сета.

В pilot_v2 нет полных текстов новостей, поэтому текстом задания служит сам тезис.
Тезисы, чьи доказательства ведут на мёртвые ссылки, остаются в файле со статусом excluded.
"""
from .schema import Annotation, Evidence, GoldClaim, Source, Task

LABELS = {"SUPPORTS": "supports", "REFUTES": "refutes", "NOT_ENOUGH_INFO": "insufficient_data"}


def claim_task(claim, corpus, news, bad_urls):
    label = LABELS[claim["label"]] if claim["kind"] == "fact" else None
    evidence = []
    broken = []
    for ref in claim["evidence"]:
        doc = corpus[ref["doc_id"]]
        if doc["url"] in bad_urls:
            broken.append(f"{ref['doc_id']}: {bad_urls[doc['url']]}")
        if label in ("supports", "refutes"):
            sentence = doc["sentences"][ref["sentence_id"]]["text"]
            evidence.append(Evidence(url=doc["url"], quote=sentence, stance=label, publisher=doc["publisher"]))
    origin = "perturbed" if claim.get("origin_detail") == "perturbed" else "constructed"
    item = news.get(claim.get("news_id"))
    source = Source(kind="constructed", url=item["url"] if item else None, outlet=item["outlet"] if item else None)
    annotation = Annotation(status="labeled", labeled_by=claim.get("annotator"))
    if broken:
        annotation = Annotation(status="excluded", labeled_by=claim.get("annotator"),
                                excluded_reason="мёртвая ссылка в доказательстве: " + "; ".join(sorted(set(broken))))
    text = claim["claim"]
    return Task(
        id=f"pv2_{claim['id'].removeprefix('claim_')}", split=claim["split"], event_group=claim["event_group"],
        text=text, published_at=None, source=source, annotation=annotation,
        claims=[GoldClaim(quote=text, span=(0, len(text)), kind=claim["kind"], label=label, origin=origin,
                          evidence=evidence)])


def migrate(claims, corpus_rows, news_rows, bad_urls):
    """bad_urls: {url: причина}. Возвращает задания в исходном порядке тезисов."""
    corpus = {row["doc_id"]: row for row in corpus_rows}
    news = {row["id"]: row for row in news_rows}
    return [claim_task(claim, corpus, news, bad_urls) for claim in claims]
