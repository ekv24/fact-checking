import asyncio
from collections import Counter
from datetime import datetime, timezone
from html import escape
import re
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

MAX_LENGTH = 16_000
MOSCOW = ZoneInfo("Europe/Moscow")
TIMEOUT = 20 * 60
NO_RESULT = "Не удалось получить результат"
INSUFFICIENT = {
    "conflicting_evidence": "источники расходятся",
    "missing_direct_evidence": "ни одна цитата не совпала с фразой во всех деталях",
    "no_readable_candidates": "подходящих материалов не нашлось",
}
INCOMPLETE = {
    "pages_unavailable": "часть найденных страниц не открылась",
    "incomplete_search": "поиск выполнен не полностью",
    "claim_quote_mismatch": "агент не нашёл тезис в тексте новости",
}
KINDS = {"opinion": "Мнение автора", "unverifiable": "Непроверяемая фраза"}
VERDICTS = {"supports": "Подтверждается", "refutes": "Опровергается"}
CATEGORIES = {
    "refutes": ("опровергается", "Красный", "#F5D3CF"),
    "counterevidence": ("есть цитата против", "Оранжевый", "#F8D9C4"),
    "supports": ("подтверждается", "Зелёный", "#DCEBDC"),
    "insufficient_data": ("не хватило данных", "Жёлтый", "#F7E8B5"),
    "incomplete": ("проверка прервалась", "Серый пунктир", "#E3DFD4"),
    "unchecked": ("не проверялось", "Светло-серый", "#ECE9E1"),
    "unknown": ("неизвестный результат", "Серый", "#E3DFD4"),
}
STEPS = {
    "ok": "Выполнено", "empty": "Ничего не найдено",
    "filtered": "Результаты вне списка разрешённых сайтов",
    "read_error": "Страница не открылась", "search_error": "Ошибка поиска",
    "not_configured": "Поиск не настроен",
}


def normalize(text):
    return text.replace("\r\n", "\n").replace("\r", "\n")


def validate(text):
    if not text.strip():
        return "Введите текст новости"
    if len(text) > MAX_LENGTH:
        return f"Текст длиннее 16 000 символов, сейчас {len(text):,}".replace(",", " ")
    return None


def format_date(value, fmt="%d.%m.%Y %H:%M МСК", fallback="—"):
    try:
        dt = datetime.fromisoformat(value)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(MOSCOW).strftime(fmt)
    except (ValueError, TypeError, OverflowError):
        return fallback


async def run_check(text, published_at, *, llm, web, runner=None):
    text = normalize(text)
    if validate(text):
        return {"status": "invalid_input", "reason": "expected_1_to_16000_characters", "cards": []}
    if runner is None:
        from fact_agent.pipeline import run as runner

    try:
        report = await asyncio.wait_for(
            runner(text, llm, web, telegram=None, published_at=published_at), TIMEOUT
        )
        return report if isinstance(report, dict) else {"status": "no_response", "cards": []}
    except TimeoutError:
        return {"status": "no_response", "reason": "timeout", "cards": []}
    except Exception:
        return {"status": "no_response", "reason": "unexpected_error", "cards": []}


def report_label(report, text=""):
    cards = report.get("cards", [])
    status = report.get("status")
    if status in ("completed", "partial"):
        facts = [card for card in cards if card.get("kind") == "fact"]
        if not cards:
            return "В тексте не найдено проверяемых тезисов"
        if status == "completed" and any(card.get("status") == "incomplete" for card in cards):
            return "Часть фактов проверить не удалось"
        if not facts:
            return f"Фактов для проверки нет. Мнений и непроверяемых фраз: {len(cards)}"
        if status == "partial":
            ready = sum(card.get("status") == "completed" for card in facts)
            return f"Проверено частично, готово фактов: {ready} из {len(facts)}"
        return f"Тезисов: {len(cards)}. Фактов: {len(facts)}"
    if status == "invalid_input":
        return validate(normalize(text)) or "Агент не принял текст новости"
    if status == "incomplete":
        reason = report.get("reason") or ""
        if not cards and reason == "neuraldeep_not_configured":
            return "Не удалось начать: сервис модели не настроен"
        if not cards and reason.startswith("neuraldeep_"):
            return "Сервис модели не ответил, проверка не выполнена"
        return "Проверка прервалась"
    return NO_RESULT


def card_category(card):
    if card.get("status") == "incomplete":
        category = "incomplete"
    elif card.get("kind") in KINDS:
        return "unchecked"
    else:
        category = card.get("verdict")
    if category in ("incomplete", "insufficient_data"):
        if any(item.get("stance") == "refutes" for item in card.get("evidence") or []):
            return "counterevidence"
        return category
    return category if category in VERDICTS else "unknown"


def card_label(card):
    category = card_category(card)
    if category == "counterevidence":
        return ("Проверка прервалась, но есть цитата против" if card.get("status") == "incomplete"
                else "Есть цитата против")
    if category == "unchecked":
        return KINDS[card["kind"]]
    return CATEGORIES[category][0].capitalize()


def search_failure(card):
    if card.get("status") != "incomplete" or card.get("gap") != "incomplete_search":
        return None
    statuses = {step.get("status") for record in card.get("trace", []) for step in record.get("steps", [])
                if step.get("operation") == "search"}
    return next((code for code in ("http_401", "http_403", "http_429") if code in statuses), None)


def card_reason(card):
    gap = card.get("gap")
    if card.get("status") == "incomplete":
        failure = search_failure(card)
        if failure in ("http_401", "http_403"):
            return "поиск не принял ключ доступа. Повтор не поможет, напишите тому, кто запустил сервис"
        if failure == "http_429":
            return "поиск временно ограничил запросы, повторите через несколько минут"
        return INCOMPLETE.get(gap, "техническая ошибка")
    if card.get("verdict") == "insufficient_data":
        fallback = "техническая ошибка" if gap else "агент не указал причину"
        return INSUFFICIENT.get(gap, fallback)


def best_evidence(card, stance=None):
    evidence = card.get("evidence") or []
    if not evidence:
        return None
    if stance is not None:
        sides = (stance,)
    elif card.get("verdict") == "supports":
        sides = ("supports", "refutes", evidence[0].get("stance"))
    else:
        sides = ("refutes", "supports", evidence[0].get("stance"))
    for side in sides:
        matches = [item for item in evidence if item.get("stance") == side]
        if matches:
            return next((item for item in matches if item.get("direct") is True
                         and item.get("covers_conditions") is True), matches[0])
    return None


READ_FAILURES = {
    "tls_certificate_error": "Не удалось проверить сертификат сайта",
    "connect_timeout": "Сайт не ответил при подключении",
    "read_timeout": "Истекло время ожидания страницы",
    "access_challenge": "Сайт просит пройти проверку посетителя",
    "access_denied": "Сайт ограничил доступ к странице",
    "empty_document": "В документе нет доступного текста",
    "pdf_error": "Не удалось прочитать PDF",
    "page_too_large": "Документ превышает лимит размера",
    "unsupported_content_type": "Формат документа не поддерживается",
    "redirect_outside_registry": "Переход ведёт за пределы разрешённых сайтов",
    "redirect_limit": "Слишком много перенаправлений",
    "network_error": "Ошибка сети при чтении страницы",
}


def step_label(step):
    code = step.get("status")
    if code == "read_error":
        return READ_FAILURES.get(step.get("reason"), STEPS[code])
    if code and re.fullmatch(r"http_[0-9]{3}", code):
        if step.get("operation") == "search":
            return f"Ошибка поиска (HTTP {code[5:]})"
        return "Страница не открылась"
    return STEPS.get(code, code or "Исход неизвестен")


def comment_text(value):
    """Модель обрывает комментарий на 300 знаках, поэтому показываем только целые предложения."""
    value = value.strip()
    if len(value) < 299 or value[-1] in ".!?…»)":
        return value
    end = max(value.rfind(mark) for mark in (". ", "! ", "? "))
    return value[:end + 1] if end > 0 else value + "…"


INK = {"refutes": "#A32B2B", "counterevidence": "#A3480C", "supports": "#2B6A43", "insufficient_data": "#7A5A00"}


def badge(card, number):
    """Кружок с номером: одинаковый в тексте новости и в карточке."""
    category = card_category(card)
    border = "1px dashed currentColor" if card.get("status") == "incomplete" else "1px solid transparent"
    return (f'<span style="display: inline-block; box-sizing: border-box; min-width: 1.4rem; height: 1.4rem; '
            f'padding: 0 .3rem; border-radius: .7rem; border: {border}; background: {INK.get(category, "#6B675E")}; '
            f'color: #FFF; font: 600 .75rem/1.3rem &quot;Source Sans&quot;, sans-serif; text-align: center">{number}</span>')


def summary_line(cards):
    """Итог и расшифровка цветов в одной строке."""
    counts = Counter(card_category(card) for card in cards)
    rows = [(color, "1px dashed currentColor" if key == "incomplete" else "1px solid transparent", label, counts[key])
            for key, (label, _, color) in CATEGORIES.items() if counts[key]]
    interrupted = sum(card.get("status") == "incomplete" for card in cards)
    if interrupted > counts["incomplete"]:
        rows.append(("transparent", "1px dashed currentColor", "всего прервано", interrupted))
    items = "".join(f'<span style="background: {color}; border: {border}; border-radius: 1rem; padding: .15rem .75rem">'
                    f'{escape(label.capitalize())}: <b>{count}</b></span>' for color, border, label, count in rows)
    return f'<div style="display: flex; flex-wrap: wrap; gap: .5rem">{items}</div>'


TERMS = {"слот": "условие", "слота": "условия", "слоту": "условию", "слотом": "условием", "слоте": "условии",
         "слоты": "условия", "слотов": "условий", "слотам": "условиям", "слотами": "условиями", "слотах": "условиях",
         "context": "«по теме»", "supports": "«за»", "refutes": "«против»", "covers_conditions": "«покрывает условия»"}


def plain_comment(value):
    """Комментарий агента без служебных терминов и внутренних номеров документов D1, D2. Смысл не сокращаем."""
    verdict = r"статус\s*[—–-]\s*(?:context|supports|refutes)\b"
    text = re.sub(rf"(?<=[.!?])\s+Поскольку [^.!?]*, {verdict}\.?|,?\s*{verdict}", "", comment_text(value or ""), flags=re.I)
    text = re.sub(r"\b(?:" + "|".join(TERMS) + r")\b", lambda m: TERMS[m[0].lower()].capitalize() if m[0][0].isupper()
                  else TERMS[m[0].lower()], text, flags=re.I)
    return re.sub(r"\b([Дд]окумент\w*\s+)?D(\d+)\b", lambda m: (m[1] or "документ ") + m[2], text)


def single_site(card):
    """Сайт, если все цитаты в пользу вывода взяты с него одного."""
    hosts = {urlsplit(item["url"]).hostname.removeprefix("www.") for item in card.get("evidence") or []
             if item.get("stance") == card.get("verdict") and source_url(item.get("url"))}
    return hosts.pop() if len(hosts) == 1 else None


def count_quotes(n):
    if n % 10 == 1 and n % 100 != 11:
        return f"{n} цитата"
    return f"{n} цитаты" if n % 10 in (2, 3, 4) and n % 100 not in (12, 13, 14) else f"{n} цитат"


# Заметки о работе поиска. Читателю новости они не помогают, поэтому показаны в блоке «Как искал агент».
TECHNICAL_FLAGS = {"context_covers", "access_limited", "same_publisher", "read_limit", "round_limit", "quote_mismatch"}


def card_heading(card, number):
    ink = INK.get(card_category(card), "#6B675E")
    return (f'<div style="display: flex; align-items: center; gap: .5rem; margin-bottom: .5rem; '
            f'color: {ink}; font-size: .9rem; font-weight: 600">{badge(card, number)}<span>{escape(card_label(card))}</span></div>'
            f'<h2 id="fact-{number}" style="margin: 0; padding: 0; font: 600 1.2rem/1.4 &quot;Source Serif&quot;, Georgia, serif; '
            f'font-variant-numeric: lining-nums; letter-spacing: 0; overflow-wrap: anywhere">{escape(card.get("quote", ""))}</h2>')


def quote_block(value):
    return (f'<blockquote style="margin: 0; padding: 0; border: 0; color: inherit; '
            f'font: 400 1.05rem/1.55 &quot;Source Serif&quot;, Georgia, serif; font-variant-numeric: lining-nums; '
            f'white-space: pre-wrap; overflow-wrap: anywhere">{escape(value)}</blockquote>')


def page_name(url, titles):
    host = (urlsplit(url).hostname or url).removeprefix("www.") if source_url(url) else url or "страница"
    return f"{host}: {titles[url]}" if titles.get(url) else host


def _found(step):
    if step.get("status") == "http_429":
        return "Яндекс отказал: слишком много запросов подряд"
    if step.get("status") not in ("ok", "filtered") or "returned" not in step:
        return step_label(step)
    return f'найдено страниц: {step["returned"]}, на сайтах из списка: {len(step.get("matched", []))}'


def search_timeline(card):
    """Ход поиска по порядку: запросы, страницы и решения агента."""
    good, bad, neutral = "#4A8F5D", "#C8483B", "#A8A396"
    muted = "color: #6B675E; font-size: .875rem"

    def row(color, title, *notes):
        lines = "".join(f'<div style="{muted}">{escape(note)}</div>' for note in notes if note)
        return (f'<div style="position: relative; padding: 0 0 .8rem 1.2rem; border-left: 2px solid #E0DCCF; '
                f'margin-left: .4rem; overflow-wrap: anywhere"><span style="position: absolute; left: -.4rem; '
                f'top: .4rem; width: .65rem; height: .65rem; border-radius: 50%; background: {color}"></span>'
                f'<div style="font-size: .95rem">{escape(title)}</div>{lines}</div>')

    trace = card.get("trace", [])
    steps = [step for record in trace for step in record.get("steps", [])]
    reads = [step for step in steps if step.get("operation") == "read"]
    opened = sum(step.get("status") == "ok" for step in reads)
    parts = [f'<div style="margin-bottom: .8rem; {muted}">Запросов: {len(steps) - len(reads)}, '
             f'прочитано страниц: {opened}' + (f', не открылось: {len(reads) - opened}' if len(reads) > opened else "")
             + '</div>']
    decisions = {"keep": "подошла", "reject": "не подошла", "uncertain": "под вопросом"}
    for record in trace:
        if len(trace) > 1:
            parts.append(f'<div style="margin: .4rem 0; font-size: .9rem; font-weight: 600">'
                         f'Раунд {escape(str(record.get("round", "—")))}</div>')
        titles = {hit.get("url"): hit.get("title") for step in record.get("steps", []) for hit in step.get("hits") or []}
        critic = {item.get("candidate_id"): item for item in record.get("critic", [])}
        for step in record.get("steps", []):
            ok = step.get("status") == "ok"
            if step.get("operation") == "read":
                choice = critic.pop(step.get("candidate_id"), None) if ok else None
                verdict = decisions.get(choice.get("decision"), choice.get("decision")) if choice else None
                parts.append(row(
                    (neutral if choice and choice.get("decision") == "reject" else good) if ok else bad, page_name(step.get("url"), titles),
                    "Остальные страницы не открылись, поэтому агент взял другой сайт"
                    if step.get("selection_reason") == "untried_host_after_read_failures" else None,
                    f'Прочитана, {verdict}: {choice.get("reason", "")}' if choice else
                    "Прочитана" if ok else step_label(step)))
            else:
                color = good if ok else neutral if step.get("status") in ("empty", "filtered") else bad
                query = step.get("query") or "без текста"
                place = re.fullmatch(r"site:(?:www\.)?(\S+)\s+((?:(?!site:).)+)", query)
                parts.append(row(color, f"Искал на {place[1]}: {place[2]}" if place else f"Искал: {query}", _found(step)))
        for item in critic.values():
            parts.append(row(neutral, page_name(item.get("candidate_id"), titles),
                             f'{decisions.get(item.get("decision"), item.get("decision"))}: {item.get("reason", "")}'))
        for item in record.get("discarded", []):
            reason = item.get("reason")
            if reason == "quote_mismatch":
                reason = "Цитата не совпала с текстом источника"
            parts.append(row(bad, f'Цитата отброшена: {page_name(item.get("candidate_id"), titles)}', reason or "Причина не указана"))
    return "".join(parts)


def news_highlights(text, cards):
    marks = []
    omitted = {}
    for number, card in enumerate(cards, 1):
        span = card.get("span")
        if not span or text[span[0]:span[1]] != card.get("quote"):
            omitted[number] = "Фраза не найдена в тексте новости"
            continue
        start, end = span
        overlap = next((n for left, right, n, _ in marks if start < right and left < end), None)
        if overlap is not None:
            omitted[number] = f"Фраза не подсвечена в тексте: пересекается с фразой {overlap}"
            continue
        marks.append((start, end, number, card))

    body = []
    cursor = 0
    for start, end, number, card in sorted(marks):
        body.append(escape(text[cursor:start]))
        category = card_category(card)
        color = CATEGORIES[category][2]
        border = "; outline: 1px dashed currentColor" if card.get("status") == "incomplete" else ""
        phrase, last = re.match(r"(.*\s)?(\S*\s*)$", text[start:end], re.S).groups()
        style = f"background-color: {color}; color: inherit; padding: .1rem 0; box-decoration-break: clone{border}"
        body.append(f'<a href="#fact-{number}" style="color: inherit; text-decoration: none">'
                    f'<mark style="{style}">{escape(phrase or "")}</mark><span style="white-space: nowrap">'
                    f'<mark style="{style}">{escape(last)}</mark>&nbsp;{badge(card, number)}</span></a>')
        cursor = end
    body.append(escape(text[cursor:]))
    return (f'<div style="white-space: pre-wrap; overflow-wrap: anywhere; '
            f'font: 400 1.25rem/1.75 &quot;Source Serif&quot;, Georgia, serif; font-variant-numeric: lining-nums">'
            f'{"".join(body)}</div>'), omitted


def source_url(value):
    if not isinstance(value, str) or re.search(r"[\\\s\x00-\x1f\x7f]", value):
        return None
    try:
        parts = urlsplit(value)
        if parts.scheme in {"http", "https"} and parts.hostname:
            return value
    except ValueError:
        pass
    return None
