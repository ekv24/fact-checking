import asyncio
from collections import Counter
from datetime import datetime, timezone
from html import escape
import re
import string
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

MAX_LENGTH = 16_000
MOSCOW = ZoneInfo("Europe/Moscow")
TIMEOUT = 20 * 60
NO_RESULT = "Не удалось получить результат"
INSUFFICIENT = {
    "conflicting_evidence": "источники расходятся",
    "missing_direct_evidence": "ни одна цитата не совпадает с тезисом во всех деталях (кто, что, когда, сколько)",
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
    "refutes": ("опровергается", "Красный", "rgba(218, 48, 62, .35)"),
    "counterevidence": ("есть цитата против", "Оранжевый", "rgba(245, 112, 16, .55)"),
    "supports": ("подтверждается", "Зелёный", "rgba(45, 165, 85, .3)"),
    "insufficient_data": ("не хватило данных", "Жёлтый", "rgba(245, 211, 48, .4)"),
    "incomplete": ("проверка прервалась", "Серый пунктир", "rgba(130, 130, 130, .35)"),
    "unchecked": ("не проверялось", "Светло-серый", "rgba(180, 180, 180, .22)"),
    "unknown": ("неизвестный результат", "Серый", "rgba(145, 145, 145, .3)"),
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
        if any(item.get("stance") == "refutes" for item in card.get("evidence", [])):
            return "counterevidence"
        return category
    return category if category in VERDICTS else "unknown"


def card_label(card):
    category = card_category(card)
    if category == "counterevidence":
        label = "Проверка прервалась" if card.get("status") == "incomplete" else "Не хватило данных"
        return label + ", но есть цитата против"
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


def report_summary(report, text=""):
    cards = report.get("cards", [])
    counts = Counter(card_category(card) for card in cards)
    if not counts:
        return report_label(report, text)
    parts = [f"{label.capitalize()}: {counts[key]}" for key, (label, _, _) in CATEGORIES.items() if counts[key]]
    # Прерванные карточки с цитатой против попадают в «Есть цитата против», поэтому общее число прерванных отдельно.
    interrupted = sum(card.get("status") == "incomplete" for card in cards)
    if interrupted > counts["incomplete"]:
        parts.append(f"Всего прервано: {interrupted}")
    return " · ".join(parts)


def best_evidence(card, stance=None):
    evidence = card.get("evidence", [])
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


def expanded(card):
    return card.get("status") == "incomplete" or card.get("verdict") in {"refutes", "insufficient_data"}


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


def legend(cards):
    """Цвета из текста новости с расшифровкой, по одной строке на статус."""
    present = {card_category(card) for card in cards}
    rows = [(color, "1px dashed currentColor" if key == "incomplete" else "0", label)
            for key, (label, _, color) in CATEGORIES.items() if key in present]
    if "incomplete" not in present and any(card.get("status") == "incomplete" for card in cards):
        rows.append(("transparent", "1px dashed currentColor", "проверка прервалась"))
    items = "".join(
        f'<div style="display: flex; align-items: center; gap: .5rem">'
        f'<span style="flex: none; width: .9rem; height: .9rem; border-radius: 3px; '
        f'background: {color}; border: {border}"></span>{escape(label)}</div>' for color, border, label in rows)
    return (f'<div style="display: flex; flex-wrap: wrap; gap: .35rem 1rem; font-size: .85rem; '
            f'color: color-mix(in srgb, currentColor 70%, gray)">{items}</div>')


# Заметки о работе поиска. Читателю новости они не помогают, поэтому живут в «Ходе поиска».
TECHNICAL_FLAGS = {"context_covers", "access_limited", "same_publisher", "read_limit", "round_limit", "quote_mismatch"}


def escape_label(value):
    # Заголовок expander понимает Markdown, LaTeX и директивы Streamlit, поэтому экранируем всю пунктуацию.
    return re.sub(f"([{re.escape(string.punctuation)}])", r"\\\1", " ".join(value.splitlines()))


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
        interrupted = card.get("status") == "incomplete"
        border = "; border: 1px dashed currentColor" if interrupted else ""
        marker = f"{number} ⚠" if interrupted else str(number)
        body.append(f'<mark style="background-color: {color}; color: inherit{border}">'
                    f'{escape(text[start:end])}<sup>[{marker}]</sup></mark>')
        cursor = end
    body.append(escape(text[cursor:]))
    return f'<div style="white-space: pre-wrap; overflow-wrap: anywhere">{"".join(body)}</div>', omitted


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
