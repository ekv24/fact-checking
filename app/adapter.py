import asyncio
from collections import Counter
from datetime import datetime, timezone
import hmac
from html import escape
import re
import string
from time import monotonic
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

from fact_agent import pipeline


MAX_LENGTH = 16_000
MOSCOW = ZoneInfo("Europe/Moscow")
TIMEOUT = 20 * 60
NO_RESULT = "Не удалось получить результат"
INSUFFICIENT = {
    "conflicting_evidence": "источники расходятся",
    "missing_direct_evidence": "ни одна цитата не совпадает с тезисом во всех деталях (кто, что, когда, сколько)",
    "no_readable_candidates": "новых материалов не нашлось, подходящих цитат нет",
}
INCOMPLETE = {
    "pages_unavailable": "часть найденных страниц не открылась",
    "incomplete_search": "поиск выполнен не полностью",
    "claim_quote_mismatch": "Агент не смог сопоставить тезис с текстом",
}
KINDS = {"opinion": "Мнение — не проверялось", "unverifiable": "Непроверяемая фраза"}
VERDICTS = {"supports": "Подтверждается", "refutes": "Опровергается"}
# Order is shared by the summary and the legend.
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
        return f"Текст длиннее 16 000 символов: сейчас {len(text)}"
    return None


def check_time(value):
    try:
        dt = datetime.fromisoformat(value)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(MOSCOW).strftime("%d.%m.%Y %H:%M МСК")
    except (ValueError, TypeError, OverflowError):
        return "—"


def clean_fields(record, fields):
    result = record.copy()
    for key in fields.split():
        if key in record and not isinstance(record[key], str):
            value = record[key]
            result[key] = str(value) if key == "status" and type(value) in (int, float) else ""
    return result


def records(value, fields):
    if not isinstance(value, list):
        return []
    return [clean_fields(item, fields) for item in value if isinstance(item, dict)]


def normalize_report(raw):
    """Prepare a display copy. Keep the original agent JSON for download and logs."""
    if not isinstance(raw, dict):
        raw = {"status": "no_response"}
    report = clean_fields(raw, "status as_of reason")
    branches = report.get("search_branches")
    report["search_branches"] = [s for s in branches if isinstance(s, str)] if isinstance(branches, list) else []
    report["cards"] = records(raw.get("cards"),
                              "status kind text quote verdict confidence gap claim_id method confidence_reason")
    for card in report["cards"]:
        card["evidence"] = records(card.get("evidence"),
                                   "quote url source_id stance rationale candidate_id published_at edited_at")
        card["trace"] = records(card.get("trace"), "gap")
        for record in card["trace"]:
            plan = record.get("plan")
            record["plan"] = {"yandex": records(plan.get("yandex"), "q intent")} if isinstance(plan, dict) else {}
            record["steps"] = records(record.get("steps"), "status operation url query")
            record["critic"] = records(record.get("critic"), "decision candidate_id reason")
            record["discarded"] = records(record.get("discarded"), "candidate_id reason")
    return report


def credentials_match(login, password, expected_login, expected_password):
    if not expected_login or not expected_password:
        return False
    login_ok = hmac.compare_digest(login.encode(), expected_login.encode())
    password_ok = hmac.compare_digest(password.encode(), expected_password.encode())
    return login_ok and password_ok


async def run_check(text, published_at, *, llm, web, runner=pipeline.run):
    text = normalize(text)
    if validate(text):
        return {"status": "invalid_input", "reason": "expected_1_to_16000_characters", "cards": []}
    try:
        start = monotonic()
        report = await asyncio.wait_for(
            runner(text, llm, web, telegram=None, published_at=published_at), TIMEOUT
        )
        # A synchronous agent stage can block the event loop past wait_for's deadline.
        if monotonic() - start > TIMEOUT:
            raise TimeoutError
        return report if isinstance(report, dict) else {"status": "no_response", "cards": []}
    except TimeoutError:
        return {"status": "no_response", "reason": "timeout", "cards": []}
    except Exception:
        return {"status": "no_response", "reason": "unexpected_error", "cards": []}


def plural(count, one, few, many):
    if 11 <= count % 100 <= 14:
        return many
    if count % 10 == 1:
        return one
    if 2 <= count % 10 <= 4:
        return few
    return many


def report_label(report, text=""):
    cards = report.get("cards", [])
    status = report.get("status")
    if status in ("completed", "partial"):
        count = len(cards)
        facts = [card for card in cards if card.get("kind") == "fact"]
        noun = plural(count, "тезис", "тезиса", "тезисов")
        if not count:
            return "В тексте не найдено проверяемых тезисов"
        if status == "completed" and any(card.get("status") == "incomplete" for card in cards):
            return "Часть фактов проверить не удалось"
        if not facts:
            kinds = "мнение или непроверяемая фраза" if noun == "тезис" else "мнения и непроверяемые фразы"
            return f"Фактов для проверки нет: {count} {noun} — {kinds}"
        if status == "partial":
            ready = sum(card.get("status") == "completed" for card in facts)
            unit = plural(len(facts), "факта", "фактов", "фактов")
            return f"Проверено частично: готово {ready} из {len(facts)} {unit}"
        return f"Проверка завершена: {count} {noun}, из них фактов: {len(facts)}"
    if status == "invalid_input":
        return validate(normalize(text)) or "Агент не принял текст новости"
    if status == "incomplete":
        reason = report.get("reason") or ""
        if not cards and reason == "neuraldeep_not_configured":
            return "Не удалось начать: сервис модели не настроен"
        if not cards and reason.startswith("neuraldeep_"):
            return "Сервис модели не ответил, проверка не выполнена"
        return "Проверка не завершена"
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
            return "поиск не принял ключ доступа — повтор не поможет, сообщите тому, кто запустил сервис."
        if failure == "http_429":
            return "поиск временно ограничил запросы — повторите через несколько минут."
        return INCOMPLETE.get(gap, "техническая ошибка")
    if card.get("verdict") == "insufficient_data":
        fallback = "техническая ошибка" if gap else "агент не указал причину"
        return INSUFFICIENT.get(gap, fallback)


def report_summary(report, text=""):
    cards = report.get("cards", [])
    counts = Counter(card_category(card) for card in cards)
    if not counts:
        return report_label(report, text)
    parts = []
    for key, (label, _, _) in CATEGORIES.items():
        count = counts[key]
        if count:
            if key == "refutes":
                label = plural(count, label, "опровергаются", "опровергаются")
            elif key == "counterevidence":
                label = "с цитатой против"
            elif key == "supports":
                label = plural(count, label, "подтверждаются", "подтверждаются")
            elif key == "incomplete":
                label = plural(count, label, "проверки прервались", "проверок прервалось")
            elif key == "unknown":
                label = plural(count, label, "неизвестных результата", "неизвестных результатов")
            parts.append(f"{count} {label}")
    interrupted = sum(card.get("status") == "incomplete" for card in cards)
    if interrupted > counts["incomplete"]:
        parts.append(f"из них прервано: {interrupted}")
    return "Итог: " + " · ".join(parts)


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


def step_label(step):
    code = step.get("status")
    if code and re.fullmatch(r"http_[0-9]{3}", code):
        if step.get("operation") == "search":
            return f"Ошибка поиска (HTTP {code[5:]})"
        return "Страница не открылась"
    return STEPS.get(code, code or "Исход неизвестен")


def escape_label(value):
    # Expander labels support Markdown, LaTeX and Streamlit's inline directives.
    return re.sub(f"([{re.escape(string.punctuation)}])", r"\\\1", " ".join(value.splitlines()))


def news_highlights(text, cards):
    marks = []
    omitted = {}
    for number, card in enumerate(cards, 1):
        span = card.get("span")
        if (not isinstance(span, (list, tuple)) or len(span) != 2 or any(type(i) is not int for i in span)
                or not 0 <= span[0] < span[1] <= len(text) or card.get("gap") == "claim_quote_mismatch"
                or text[span[0]:span[1]] != card.get("quote")):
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


def highlighted_news(text, cards):
    html, _ = news_highlights(text, cards)
    return html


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
