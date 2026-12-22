"""Схемы проверки: путь от запросов до вывода и страницы, на которых он держится."""
from difflib import SequenceMatcher
from html import escape
from math import log
import re
from urllib.parse import urlsplit

from app import adapter


def plural(n, one, few, many):
    if n % 10 == 1 and n % 100 != 11:
        return one
    return few if n % 10 in (2, 3, 4) and n % 100 not in (12, 13, 14) else many


def counted(n, *forms):
    return f"{n} {plural(n, *forms)}"


def host(url):
    return (urlsplit(url).hostname or "").removeprefix("www.") if adapter.source_url(url) else ""


def seconds(value):
    value = round(value)
    return f"{value} с" if value < 60 else f"{value // 60} мин {value % 60} с"


def rubles(value):
    return (f"{value:.1f}".removesuffix(".0") if value < 10 else f"{value:.0f}").replace(".", ",") + " ₽"


def deciding_sites(card):
    """Сайты цитат, по которым базовое правило ставит вывод."""
    quotes = [item for item in card.get("evidence") or [] if item.get("stance") == card.get("verdict")]
    strict = [item for item in quotes if item.get("direct") is True and item.get("covers_conditions") is True]
    return list(dict.fromkeys(name for item in strict or quotes if (name := host(item.get("url")))))


def path(card):
    """Сколько чего прошло через каждый шаг проверки одного факта."""
    trace = card.get("trace") or []
    steps = [step for record in trace for step in record.get("steps") or []]
    reads = [step for step in steps if step.get("operation") == "read"]
    searches = [step for step in steps if step.get("operation") != "read"]
    critic = [item for record in trace for item in record.get("critic") or []]
    return {
        "rounds": len(trace), "searches": searches, "reads": reads,
        "listed": len({url for step in searches for url in step.get("matched") or []}),
        "opened": sum(step.get("status") == "ok" for step in reads),
        "kept": len({item.get("candidate_id") for item in critic if item.get("decision") == "keep"}),
    }


def outcome(card):
    category = adapter.card_category(card)
    if category in adapter.VERDICTS:
        sites = deciding_sites(card)
        return adapter.card_label(card), "по " + ", ".join(sites) if sites else ""
    if card.get("status") == "incomplete":
        return "Прервалась", "вывода нет"
    return adapter.card_label(card), "вывода нет" if category == "counterevidence" else "точной цитаты не нашлось"


def run_line(report):
    """Итог работы одной фразой."""
    facts = [path(card) for card in report.get("cards", []) if card.get("trace")]
    if not facts:
        return ""
    usage = report.get("usage") or {}
    searches = sum(len(item["searches"]) for item in facts)
    # Одну страницу агент может прочитать для нескольких фактов.
    opened = len({step.get("url") for item in facts for step in item["reads"] if step.get("status") == "ok"})
    quotes = sum(len(card.get("evidence") or []) for card in report["cards"])
    line = (f"Агент сделал {counted(searches, 'запрос', 'запроса', 'запросов')}, "
            f"прочитал {counted(opened, 'страницу', 'страницы', 'страниц')} "
            f"и нашёл {counted(quotes, 'цитату', 'цитаты', 'цитат')}")
    extra = [seconds(usage["seconds"])] if usage.get("seconds") else []
    if usage.get("rub"):
        extra.append("около " + rubles(usage["rub"]))
    return line + (f" ({', '.join(extra)})" if extra else "")


STATES = {
    "supports": "цитата подтверждает", "refutes": "цитата опровергает", "partial": "цитата совпала не во всём",
    "unused": "не пригодилась", "failed": "не открылась",
}


def page_states(card):
    """Каждая страница факта и то, что она дала: адрес, заголовок, состояние."""
    trace = card.get("trace") or []
    steps = [step for record in trace for step in record.get("steps") or []]
    titles = {hit.get("url"): hit.get("title") for step in steps for hit in step.get("hits") or []}
    found = {}
    for item in card.get("evidence") or []:
        full = item.get("covers_conditions") is not False and item.get("stance") in adapter.VERDICTS
        state = item["stance"] if full else "partial"
        key = item.get("candidate_id") or item.get("url")
        if found.get(key, (None, "partial"))[1] == "partial":
            found[key] = item.get("url") or "", state
    result = {}
    for step in steps:
        if step.get("operation") != "read":
            continue
        url, key = step.get("url") or "", step.get("candidate_id")
        state = "failed" if step.get("status") != "ok" else found.pop(key)[1] if key in found else "unused"
        result.setdefault(url, state)
    for url, state in found.values():
        result.setdefault(url, state)
    return [(url, titles.get(url) or "", state) for url, state in result.items()]


def _terms(text):
    return {word[:5] for word in re.findall(r"[^\W_]+", text.lower()) if len(word) > 3 or word.isdigit()}


def unopened(card):
    """Ссылки из выдачи вне списка сайтов, сначала похожие на тезис. Агент их не читал."""
    steps = [step for record in card.get("trace") or [] for step in record.get("steps") or []]
    hits, listed = {}, {url for step in steps for url in step.get("matched") or []}
    for step in steps:
        for hit in step.get("hits") or []:
            if hit.get("url") not in listed and host(hit.get("url")):
                hits.setdefault(hit["url"], hit)
    goal = _terms(" ".join([card.get("text") or "", card.get("quote") or "",
                            *(re.sub(r"site:\S+", "", step.get("query") or "") for step in steps)]))
    parts = {url: [part for passage in hit.get("passages") or [] for part in re.split(r"(?<=[.!?])\s+", passage)]
             for url, hit in hits.items()}
    seen = [goal & _terms(" ".join(value)) for value in parts.values()]
    weight = {term: log(1 + len(seen) / sum(term in terms for terms in seen)) for terms in seen for term in terms}
    ranked = []
    for url, sentences in parts.items():
        best = max(sentences, key=lambda part: sum(weight.get(term, 0) for term in goal & _terms(part)), default="")
        shared = goal & _terms(best)
        ranked.append((sum(weight[term] for term in shared) if len(shared) >= 4 else 0, url, best))
    return sorted(ranked, key=lambda row: -row[0])


def _basis(card, pages):
    category = adapter.card_category(card)
    quotes = sum(state in ("supports", "refutes", "partial") for _, _, state in pages)
    if card.get("status") == "incomplete":
        return "Проверка прервалась", "вывода нет"
    if category in adapter.VERDICTS:
        sites = deciding_sites(card)
        return counted(len(sites), "сайт", "сайта", "сайтов"), "на них держится вывод" if len(sites) > 1 else "на нём держится вывод"
    if card.get("gap") == "conflicting_evidence":
        return "Источники расходятся", "вывода нет"
    return "Точной цитаты нет", f'{counted(quotes, "страница", "страницы", "страниц")} по теме' if quotes else "по теме ничего"


def run_scheme(report):
    """Все факты: какие страницы дали цитаты и что осталось непрочитанным."""
    facts = [(number, card) for number, card in enumerate(report.get("cards", []), 1)
             if adapter.card_category(card) != "unchecked"]
    if not any(card.get("trace") for _, card in facts):
        return ""
    claims = (report.get("usage") or {}).get("claims") or {}
    rows, used = [], set()
    for number, card in facts:
        pages = page_states(card)
        used.update(state for _, _, state in pages)
        sites = {}
        for page in pages:
            sites.setdefault(host(page[0]) or "источник", []).append(page)
        order = list(STATES)
        chips = ""
        for name, items in sorted(sites.items(), key=lambda row: min(order.index(page[2]) for page in row[1])):
            squares = ""
            for url, title, state in sorted(items, key=lambda page: order.index(page[2])):
                label = escape(f"{title or name}: {STATES[state]}", quote=True)
                link = f'href="{escape(url, quote=True)}" target="_blank" rel="noopener noreferrer"' if adapter.source_url(url) else ""
                squares += f'<a {link} class="sv-page sv-p-{state}" title="{label}" aria-label="{label}"></a>'
            chips += f'<span class="sv-site">{escape(name)}<span>{squares}</span></span>'
        flow, notes = path(card), ""
        if flow["rounds"] > 1:
            limit = ", остановился по лимиту" if flow["rounds"] == report.get("max_rounds") else ""
            notes += (f'<div class="sv-hint">Искал {counted(flow["rounds"], "раз", "раза", "раз")}, '
                      f'каждый раз с новыми запросами{limit}</div>')
        if adapter.card_category(card) not in adapter.VERDICTS and (outside := unopened(card)):
            leads = "".join(
                f'<li><a href="{escape(url, quote=True)}" target="_blank" rel="noopener noreferrer"><b>{escape(host(url))}</b></a> '
                f'{escape(text)}</li>' for score, url, text in outside[:2] if score and score >= .8 * outside[0][0])
            count = counted(len(outside), "ссылку", "ссылки", "ссылок")
            notes += (f'<div class="sv-lead"><div>Ещё {count} агент видел в поиске, но не открывал: сайты не из списка'
                      + (". По словам ближе всего к фразе:" if leads else "") + f'</div>{f"<ul>{leads}</ul>" if leads else ""}</div>')
        own = claims.get(card.get("claim_id")) or {}
        spent = [seconds(sum(own.get(key, 0) for key in ("model", "search", "read")))] if own else []
        if own.get("rub"):
            spent.append(rubles(own["rub"]))
        title, basis = _basis(card, pages)
        rows.append(
            f'<div class="sv-row">{adapter.badge(card, number)}<div class="sv-what">'
            f'<div class="sv-claim">{escape(card.get("quote") or "")}</div>'
            f'<div class="sv-sites">{chips or "Ни одной страницы не прочитано"}</div>{notes}</div>'
            f'<div class="sv-out"><b style="color: {adapter.ink(card)}">{escape(title)}</b><span>{escape(basis)}</span>'
            f'<span>{" · ".join(spent)}</span></div></div>')
    legend = "".join(f'<span><i class="sv-page sv-p-{key}"></i>{label}</span>' for key, label in STATES.items() if key in used)
    return f'<div class="sv-run">{"".join(rows)}<div class="sv-legend">{legend}</div></div>'


def _query_row(step):
    query, status = step.get("query") or "без текста", step.get("status")
    place = re.fullmatch(r"site:(?:www\.)?(\S+)\s+((?:(?!site:).)+)", query)
    text = f"{escape(place[2])} <em>на {escape(place[1])}</em>" if place else escape(query)
    if status in ("ok", "filtered") and "returned" in step:
        good = len(step.get("matched") or [])
        tag = f"{good} из {step['returned']}"
    else:
        good, tag = 0, "отказ, слишком часто" if status == "http_429" else adapter.step_label(step).lower()
    kind = "good" if good else "none" if status in ("empty", "filtered") else "bad" if status != "ok" else "none"
    return f'<li class="sv-{kind}"><span>{text}</span><small>{escape(tag)}</small></li>'


def _page_row(url, title, tag, kind, quote=""):
    name = host(url) or url or "страница"
    label = f"<b>{escape(name)}</b> {escape(title or '')}"
    if adapter.source_url(url):
        label = f'<a href="{escape(url, quote=True)}" target="_blank" rel="noopener noreferrer">{label}</a>'
    text = f"<q>{escape(quote)}</q>" if quote else ""
    return f'<li class="sv-{kind}"><span>{label}{text}</span><small>{escape(tag)}</small></li>'


def pages(card, shown):
    """Прочитанные страницы вместе с цитатами из них. shown: цитаты, которые уже видны в карточке."""
    trace = card.get("trace") or []
    titles = {hit.get("url"): hit.get("title") for record in trace for step in record.get("steps") or []
              for hit in step.get("hits") or []}
    critic = {item.get("candidate_id"): item.get("decision") for record in trace for item in record.get("critic") or []}
    dropped = {item.get("candidate_id") for record in trace for item in record.get("discarded") or []}
    evidence = {}
    for item in card.get("evidence") or []:
        evidence.setdefault(item.get("candidate_id") or item.get("url"), []).append(item)
    stances = {"supports": "цитата за", "refutes": "цитата против", "context": "цитата по теме"}

    def quotes(url, title, items):
        for item in items:
            if any(item is other for other in shown):
                yield 0, _page_row(url, title, "цитата в карточке", "good")
            else:
                partial = ", совпало не всё" if item.get("covers_conditions") is False else ""
                yield 1, _page_row(url, title, stances.get(item.get("stance"), "позиция не указана") + partial,
                                   "good" if item.get("stance") in adapter.VERDICTS else "none", item.get("quote") or "")

    rows = []
    for step in (step for record in trace for step in record.get("steps") or [] if step.get("operation") == "read"):
        url, key = step.get("url") or "", step.get("candidate_id")
        title = titles.get(url)
        if step.get("status") != "ok":
            rows.append((4, _page_row(url, title, adapter.step_label(step).lower(), "bad")))
        elif key in evidence:
            rows.extend(quotes(url, title, evidence.pop(key)))
        elif key in dropped:
            rows.append((2, _page_row(url, title, "цитата не совпала с текстом", "bad")))
        else:
            tag = {"keep": "подошла, но без цитаты", "reject": "не подошла", "uncertain": "под вопросом"}
            rows.append((3, _page_row(url, title, tag.get(critic.get(key), "прочитана"), "none")))
    for key, items in evidence.items():
        rows.extend(quotes(items[0].get("url") or "", titles.get(key), items))
    return [row for _, row in sorted(rows, key=lambda row: row[0])]


def reworded(card):
    """Как агент понял фразу, если он заметно её переписал."""
    text, quote = (card.get("text") or "").strip(), card.get("quote") or ""
    close = SequenceMatcher(None, text.lower().split(), quote.lower().split()).ratio() > .5
    return "" if not text or close else text


def claim_scheme(card, shown):
    """Путь одного факта: запросы, страницы, вывод."""
    flow = path(card)
    title, basis = outcome(card)
    searches = len(flow["searches"])
    nodes = [(searches, plural(searches, "запрос", "запроса", "запросов")
              + (f' за {counted(flow["rounds"], "заход", "захода", "заходов")}' if flow["rounds"] > 1 else "")),
             (flow["listed"], plural(flow["listed"], "ссылка", "ссылки", "ссылок") + " с сайтов из списка"),
             (flow["opened"], plural(flow["opened"], "страница прочитана", "страницы прочитаны", "страниц прочитано")),
             (flow["kept"], plural(flow["kept"], "подошла", "подошли", "подошли"))]
    boxes = "".join(f"<li><b>{count}</b><span>{label}</span></li>" for count, label in nodes)
    boxes += (f'<li class="sv-end" style="background: {adapter.CATEGORIES[adapter.card_category(card)][2]}">'
              f'<b>{escape(title)}</b><span>{escape(basis)}</span></li>')
    lists = ""
    if flow["searches"]:
        lists += f'<div><h3>Что искал <small>ссылок с сайтов из списка</small></h3><ul>{"".join(map(_query_row, flow["searches"]))}</ul></div>'
    if rows := pages(card, shown):
        lists += f'<div><h3>Что прочитал</h3><ul>{"".join(rows)}</ul></div>'
    return f'<div class="sv-path"><ol>{boxes}</ol><div class="sv-lists">{lists}</div></div>'
