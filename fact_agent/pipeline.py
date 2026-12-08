import asyncio
from datetime import datetime, timezone
import re

from .contracts import Critique, EvidenceBatch, Extraction, QueryPlan, WebQueryPlan
from .llm import StageError
from .prompts import CLAIM_GUIDE, EVIDENCE_GUIDE, RELEVANCE_GUIDE, WEB_QUERY_GUIDE
from .settings import MAX_ROUNDS


def new_queries(variants, previous, limit):
    selected = []
    for variant in variants:
        key = " ".join(variant.q.casefold().split())
        if key not in previous:
            previous.add(key)
            selected.append(variant.model_dump())
            if len(selected) == limit:
                break
    return selected


def assess(evidence):
    votes = {e["stance"] for e in evidence if e["stance"] != "context" and e["covers_conditions"]}
    if len(votes) > 1:
        return "insufficient_data", "conflicting_evidence"
    if any(e["direct"] and e["covers_conditions"] and e["stance"] in votes for e in evidence):
        return votes.pop(), None
    return "insufficient_data", "missing_direct_evidence"


async def review(llm, claim, candidates, trace, published_at):
    unique = {doc.id: doc for doc in candidates}
    packet = {f"D{i}": doc for i, doc in enumerate(unique.values(), 1)}
    if not packet:
        return []
    # Raw search snippets are locators, not verified evidence for the model.
    docs = [dict(doc.model_dump(exclude={"id", "url", "excerpt_info"}), id=key) for key, doc in packet.items()]
    data = {"claim": claim.model_dump(), "news_published_at": published_at, "documents": docs}
    critique = await llm.ask(Critique,
        "Оцени релевантность каждого документа. Верни ровно одно решение на каждый id из documents. "
        "candidate_id скопируй из поля id. Причина — одно короткое предложение. "
        "Твоя задача — отобрать материалы о том же событии для дальнейшей проверки. "
        "Если совпадают объект, событие и период, выбери keep, независимо от значения показателя. "
        "Десятичные нули, пробелы, написание процентов и чисел словами не меняют релевантность. "
        "И подтверждения, и опровержения передай дальше. reject только для другого события, "
        "uncertain при нехватке контекста.\n" + RELEVANCE_GUIDE, data)
    if sorted(d.candidate_id for d in critique.decisions) != sorted(packet):
        raise StageError("critic_invalid_ids")
    trace["critic"] = [dict(d.model_dump(), candidate_id=packet[d.candidate_id].id) for d in critique.decisions]
    kept = {d.candidate_id for d in critique.decisions if d.decision == "keep"}
    if not kept:
        return []
    data["documents"] = [doc for doc in docs if doc["id"] in kept]
    extracted = await llm.ask(EvidenceBatch,
        "Извлеки дословный непрерывный фрагмент на языке оригинала для каждого свидетельства. "
        "Прямое собственное сообщение первоисточника пометь direct. Пересказ чужого заявления "
        "о событии является косвенным. Проверь сущность, дату, число, единицы, базу сравнения "
        "и все slots. covers_conditions=true только при полном покрытии. Пустой список допустим.\n"
        + EVIDENCE_GUIDE, data)
    evidence = []
    for passage in extracted.passages:
        if passage.candidate_id not in kept:
            raise StageError("evidence_invalid_id")
        doc = packet[passage.candidate_id]
        # Типографика источника сохраняется в цитате и её координатах.
        pattern = r"\s+".join(re.escape(token) for token in passage.quote.split())
        match = re.search(pattern, doc.text)
        if match is None:
            trace.setdefault("discarded", []).append({"candidate_id": doc.id, "reason": "quote_mismatch"})
            continue
        evidence.append(dict(passage.model_dump(), quote=match.group(), candidate_id=doc.id,
                             source_id=doc.source_id, url=doc.url,
                             span=[doc.text_offset + i for i in match.span()],
                             direct=passage.direct and not doc.forwarded,
                             published_at=doc.published_at, edited_at=doc.edited_at))
    return evidence


async def check_fact(llm, web, telegram, claim, card, published_at):
    branches = {"yandex": web}
    schema = WebQueryPlan
    instructions = ("Для Яндекса до трёх разных запросов: общий, запрос на первичный документ "
                    "с оператором site: для подходящего домена из web_hosts и поиск уточнения. ")
    if telegram is not None:
        branches["telegram"] = telegram
        schema = QueryPlan
        instructions += "Для поиска по Telegram до двух коротких ключевых выражений. "
    past = {name: set() for name in branches}
    seen = {name: set() for name in branches}
    gap = None
    has_read_candidates = False
    for number in range(1, MAX_ROUNDS + 1):
        plan = await llm.ask(schema,
            "Составь короткие поисковые запросы. " + instructions + "Ищи также возможное "
            "опровержение. Используй дату публикации для контекста поиска. Не придумывай дату события. "
            "При повторе учти предыдущую выдачу и сформулируй новые запросы под пробел.\n" + WEB_QUERY_GUIDE,
            {"claim": claim.model_dump(), "news_published_at": published_at, "web_hosts": sorted(web.hosts),
             "round": number, "max_rounds": MAX_ROUNDS,
             "query_limits": {"yandex": 3 if number == 1 else 2, "telegram": 2 if number == 1 else 1},
             "gap": gap, "history": card["trace"]})
        variants = {
            "yandex": new_queries(plan.yandex, past["yandex"], 3 if number == 1 else 2),
        }
        if telegram is not None:
            variants["telegram"] = new_queries(plan.telegram, past["telegram"], 2 if number == 1 else 1)
        trace = {"round": number, "gap": gap, "plan": variants, "steps": []}
        card["trace"].append(trace)
        active = [name for name in branches if variants[name]]
        if not active:
            break
        results = await asyncio.gather(*(branches[name].search(
            [q["q"] for q in variants[name]], 4 if number == 1 else 3, seen[name]) for name in active))
        complete = True
        candidates = []
        for result in results:
            trace["steps"].extend(result.steps)
            candidates.extend(result.candidates)
            usable_web_results = telegram is None and bool(result.candidates) and result.only_read_failures
            complete = complete and (result.complete or usable_web_results)
        if telegram is None and not candidates and results[0].only_read_failures:
            if not has_read_candidates:
                gap = "pages_unavailable"
                card.update(status="incomplete", verdict=None, gap=gap)
            continue
        if complete and gap == "pages_unavailable":
            if not candidates:
                return
            card.update(status="completed", verdict="insufficient_data")
        has_read_candidates = has_read_candidates or bool(candidates)
        card["evidence"].extend(await review(llm, claim, candidates, trace, published_at))
        verdict, gap = assess(card["evidence"])
        if not complete:
            card.update(status="incomplete", verdict=None, gap="incomplete_search")
            return
        if not gap:
            card.update(verdict=verdict, confidence="medium", confidence_reason="direct_quote_covers_conditions", gap=None)
            return
        if not has_read_candidates:
            gap = "no_readable_candidates"
        card["gap"] = gap


async def run(text, llm, web, telegram=None, published_at=None):
    as_of = datetime.now(timezone.utc).isoformat()
    report = {"as_of": as_of, "status": "completed", "cards": [], "max_rounds": MAX_ROUNDS,
              "search_branches": ["yandex"] if telegram is None else ["yandex", "telegram"]}
    if not text.strip() or len(text) > 16000:
        return dict(report, status="invalid_input", reason="expected_1_to_16000_characters")
    try:
        extraction = await llm.ask(Extraction,
            "Выдели самостоятельные атомарные тезисы в порядке появления. quote копируй из новости "
            "дословно, text сделай самодостаточным. kind=fact для проверяемого факта, opinion "
            "для мнения, unverifiable для непроверяемого. В slots перечисли существенные условия. "
            "Относительные даты разрешай только по известной дате публикации.\n" + CLAIM_GUIDE,
            {"input_text": text, "published_at": published_at})
    except StageError as exc:
        return dict(report, status="incomplete", reason=str(exc))
    for index, claim in enumerate(extraction.claims, 1):
        start = text.find(claim.quote)
        card = {"claim_id": f"claim_{index}", **claim.model_dump(), "span": None,
                "status": "completed", "verdict": None, "confidence": None, "confidence_reason": None,
                "gap": None, "method": None,
                "evidence": [], "trace": []}
        report["cards"].append(card)
        if start < 0:
            card.update(status="incomplete", gap="claim_quote_mismatch")
        else:
            card["span"] = [start, start + len(claim.quote)]
            if claim.kind == "fact":
                card.update(verdict="insufficient_data", method="direct_evidence_v1")
                try:
                    await check_fact(llm, web, telegram, claim, card, published_at)
                except StageError as exc:
                    card.update(status="incomplete", verdict=None, gap=str(exc))
    states = {c["status"] for c in report["cards"]}
    if "incomplete" in states:
        report["status"] = "partial" if "completed" in states else "incomplete"
    return report
