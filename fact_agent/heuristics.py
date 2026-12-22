"""Offline review hints for a saved claim card. No calls, mutations or new verdicts."""
from collections import Counter, defaultdict
import re
from urllib.parse import urldefrag, urlsplit

from .settings import MAX_ROUNDS


LEVELS = ("high", "medium", "low", "none")
DECISIVE = {"supports", "refutes"}
OK = {"ok", "empty", "filtered"}

# Keep aliases narrow. An organisation in the claim is a lead, not proof of authorship.
PUBLISHERS = {
    "cbr.ru": r"банк(?:а|ом|е|у)? россии|цб (?:рф|россии)|центробанк(?:а|ом|е|у)? рф",
    "rosstat.gov.ru": r"росстат(?:а|ом|е|у)?",
    "government.ru": r"правительств[оаеу] (?:рф|россии)",
    "tass.ru": r"тасс",
    "ria.ru": r"риа новости",
    "interfax.ru": r"интерфакс(?:а|ом|е|у)?",
    "rbc.ru": r"рбк",
    "kommersant.ru": r"коммерсантъ",
    "vedomosti.ru": r"«ведомости»",
}
HOST = r"(?:[a-z0-9][a-z0-9-]*\.)+(?:[a-z]{2,63}|рф)"
DOMAIN = re.compile(rf"(?<![\w@./-])(?:https?://)?({HOST})(?![\w-]|\.[\w-])(?:[/?#]\S*)?")
SITE = re.compile(rf"(?:^|\s)site:(?:https?://)?({HOST})(?=/|\s|$)")
CHANNEL = re.compile(r"(?<![\w@./-])(?:@|(?:https?://)?(?:t\.me|telegram\.me)/(?:s/)?)"
                     r"([a-z][a-z0-9_]{3,31})(?![\w-]|\.[\w-])")
SOURCE_HINT = {
    "empty": "Целевой поиск ничего не вернул. Это не опровергает тезис.",
    "error": "Проверку источника ограничила ошибка или запрет доступа.",
    "not_queried": "В журнале нет отдельного поиска по этому источнику.",
    "unread": "Есть совпадения, но чтение материала не подтверждено.",
    "other_hosts": "По запросу к домену в выдаче оказались только другие сайты.",
    "unknown": "В журнале недостаточно сведений о проверке источника.",
}


def _host(url):
    try:
        return (urlsplit(url or "").hostname or "").removeprefix("www.")
    except ValueError:
        return ""


def _mentions(card):
    text = " ".join((card.get("quote") or card.get("text") or "").casefold().split())
    sources = set()
    for match in DOMAIN.finditer(text):
        host = match[1].removeprefix("www.")
        if host not in {"t.me", "telegram.me"}:
            sources.add(host)
        elif channel := CHANNEL.match(match[0]):
            sources.add("@" + channel[1])
    # Avoid treating query parameters, paths and handles as another publisher.
    words = DOMAIN.sub(" ", text)
    sources.update("@" + name for name in CHANNEL.findall(words))
    words = CHANNEL.sub(" ", words)
    sources.update(h for h, pattern in PUBLISHERS.items()
                   if re.search(rf"(?<![\w@-])(?:{pattern})(?![\w-])", words))
    return sorted(sources)


def _web_status(host, steps, evidence):
    if any(_host(e.get("url")) == host for e in evidence):
        return "read"
    states = set()
    for step in steps:
        if step.get("branch") != "yandex":
            continue
        status = step.get("status")
        if step.get("operation") == "read":
            if status == "ok" and _host(step.get("candidate_id") or step.get("url")) == host:
                return "read"
            if _host(step.get("url")) == host:
                states.add("unread" if status == "ok" else "error")
        elif step.get("operation") == "search":
            hosts = {_host(hit.get("url")) for hit in step.get("hits", [])}
            hosts.update(_host(url) for url in step.get("matched", []))
            hosts.discard("")
            if host in hosts:
                states.add("unread")
            targets = {h.removeprefix("www.") for h in SITE.findall(step.get("query", "").casefold())}
            if targets != {host}:
                continue
            if not status:
                states.add("unknown")
            elif status not in OK:
                states.add("error")
            elif hosts:
                states.add("other_hosts")
            elif status == "empty" and not step.get("returned"):
                states.add("empty")
            else:
                states.add("unknown")
    return next((s for s in ("error", "unread", "other_hosts", "unknown", "empty") if s in states), "not_queried")


def _telegram_status(handle, steps, reviewed_ids):
    # The Telegram adapter only logs ok/empty after resolving and approving the channel.
    states = set()
    for step in steps:
        if step.get("branch") != "telegram" or (step.get("channel") or "").lstrip("@").casefold() != handle[1:]:
            continue
        status = step.get("status")
        if not status:
            states.add("unknown")
        elif status not in {"ok", "empty"} or step.get("skipped_forwards"):
            states.add("error")
        elif not step.get("query"):
            states.add("unknown")
        elif step.get("matched"):
            if reviewed_ids.intersection(step["matched"]):
                return "read"
            states.add("unread")
        else:
            states.add("empty" if status == "empty" else "unknown")
    return next((s for s in ("error", "unread", "unknown", "empty") if s in states), "not_queried")


def _publisher(e):
    url = e.get("url") or ""
    host = _host(url)
    if host in {"t.me", "telegram.me"}:
        channel = CHANNEL.match(url.casefold())
        return "@" + channel[1] if channel else ""
    return host


def _read_limit_reached(trace):
    # Only count URLs accepted by the registry. A later round can still read them.
    skipped, visited = set(), set()
    for block in trace:
        web = [s for s in block.get("steps", []) if s.get("branch") == "yandex"]
        reads = [s for s in web if s.get("operation") == "read"]
        visited.update(value for s in reads for value in (s.get("url"), s.get("candidate_id")) if value)
        if block.get("round") and len(reads) >= (4 if block["round"] == 1 else 3):
            skipped.update(url for s in web if s.get("operation") == "search" for url in s.get("matched", []))
    return bool(skipped - visited)


def diagnose(card):
    """Return {level, flags: [{code, level, message, source}], sources: [{branch, source, status}]}.

    Levels rank review priority, never probability. A source status summarizes all rounds.
    Web read = successful download and parse. Telegram read = selected for review.
    """
    flags, sources = [], []

    def flag(code, level, message, source=None):
        flags.append(dict(code=code, level=level, message=message, source=source))

    trace = card.get("trace", [])
    steps = [step for block in trace for step in block.get("steps", [])]
    evidence = card.get("evidence", [])
    verdict = card.get("verdict")
    fact = card.get("kind") == "fact"
    incomplete = card.get("status") == "incomplete"
    if incomplete:
        flag("incomplete", "high", "Проверка прервалась. Сначала разберите причину сбоя.")

    if fact:
        ids = {x.get("candidate_id") for block in trace for x in block.get("critic", [])}
        ids.update(e.get("candidate_id") for e in evidence)
        ids.discard(None)
        for source in _mentions(card):
            tg = source.startswith("@")
            status = _telegram_status(source, steps, ids) if tg else _web_status(source, steps, evidence)
            if "trace" not in card and status == "not_queried":
                status = "unknown"
            sources.append(dict(branch="telegram" if tg else "yandex", source=source, status=status))
            if status in SOURCE_HINT:
                level = "medium" if status in {"error", "empty", "unread"} else "low"
                flag("source_" + status, level, f"{source}. {SOURCE_HINT[status]}", source)

    covered = {e["stance"] for e in evidence if e.get("stance") in DECISIVE and e.get("covers_conditions")}
    direct = [e for e in evidence if e.get("stance") in DECISIVE and e.get("direct") and e.get("covers_conditions")]
    if len(covered) > 1:
        flag("conflicting_evidence", "high", "Есть цитаты за и против с полным покрытием условий.")
    if any(e.get("stance") == "refutes" and e.get("covers_conditions") is False for e in evidence):
        flag("partial_refutation", "medium", "Есть цитата против. Проверьте, какие условия тезиса она покрывает.")
    if any(e.get("stance") == "context" and e.get("covers_conditions") for e in evidence):
        flag("context_covers", "medium", "Для контекстной цитаты отмечено полное покрытие условий.")
    if ((verdict is not None and (not fact or incomplete))
            or (fact and card.get("status") == "completed" and verdict not in DECISIVE | {"insufficient_data"})
            or (verdict in DECISIVE and "evidence" in card and (not direct or covered != {verdict}))
            or (verdict == "insufficient_data" and direct and len(covered) == 1)):
        flag("inconsistent_verdict", "high", "Вердикт расходится со статусом или признаками доказательств.")
    if any(not e.get("quote") or not _host(e.get("url")) for e in direct):
        flag("missing_provenance", "high", "У решающего свидетельства нет проверяемой ссылки или цитаты.")
    if any(d.get("reason") == "quote_mismatch" for b in trace for d in b.get("discarded", [])):
        flag("quote_mismatch", "medium", "Агент отбросил цитату, которую не нашёл в прочитанном тексте.")

    links, repeats = defaultdict(set), defaultdict(set)
    for e in evidence:
        publisher = _publisher(e)
        if not publisher:
            continue
        links[publisher].add(urldefrag(e["url"]).url)
        quote = " ".join((e.get("quote") or "").casefold().split())
        if len(quote.split()) >= 10:
            repeats[quote].add(publisher)
    for publisher, urls in sorted(links.items()):
        if len(urls) > 1:
            flag("same_publisher", "low", f"{publisher}. Несколько ссылок ведут на один сайт или канал.", publisher)
    if any(len(publishers) > 1 for publishers in repeats.values()):
        flag("possible_reprint", "medium", "На разных сайтах или каналах совпадает длинная цитата. Возможна перепечатка.")
    if verdict in DECISIVE and len({_publisher(e) for e in direct} - {""}) == 1:
        flag("one_source", "low", "Решающее свидетельство найдено только на одном сайте или канале.")

    if not incomplete and any(s.get("status") and s["status"] not in OK for s in steps):
        flag("access_limited", "medium", "Часть страниц не открылась или поиск не ответил.")
    if _read_limit_reached(trace):
        flag("read_limit", "low", "Раунд исчерпал лимит чтения. Часть разрешённых ссылок осталась без проверки.")
    if fact and verdict == "insufficient_data" and any(
        b.get("round") == MAX_ROUNDS and any(s.get("query") and s.get("status") in OK for s in b.get("steps", []))
        for b in trace
    ):
        flag("round_limit", "low", "Поиск дошёл до последнего разрешённого раунда.")
    flags.sort(key=lambda f: LEVELS.index(f["level"]))
    return {"level": flags[0]["level"] if flags else "none", "flags": flags, "sources": sources}


def aggregate(cards):
    """Count each risk once per card. Rank by highest priority then number of distinct flags."""
    ranked, by_code = [], Counter()
    by_level = dict.fromkeys(LEVELS, 0)
    for index, card in enumerate(cards):
        result = diagnose(card)
        level = result["level"]
        by_level[level] += 1
        if result["flags"]:
            codes = list(dict.fromkeys(f["code"] for f in result["flags"]))
            by_code.update(codes)
            ranked.append(dict(claim_id=card.get("claim_id"), index=index, level=level, codes=codes))
    ranked.sort(key=lambda r: (LEVELS.index(r["level"]), -len(r["codes"])))
    return dict(cards=sum(by_level.values()), flagged=len(ranked), by_level=by_level,
                by_code=dict(by_code.most_common()), ranked=ranked)
