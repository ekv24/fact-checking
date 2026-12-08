import asyncio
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
    "missing_direct_evidence": "нет цитаты, покрывающей все условия тезиса",
    "no_readable_candidates": "новых материалов не нашлось, подходящих цитат нет",
}
INCOMPLETE = {
    "pages_unavailable": "Не удалось прочитать найденные страницы",
    "incomplete_search": "Поиск выполнен не полностью",
    "claim_quote_mismatch": "Агент не смог сопоставить тезис с текстом",
}
KINDS = {"opinion": "Мнение — не проверялось", "unverifiable": "Непроверяемая фраза"}
VERDICTS = {"supports": "Подтверждается", "refutes": "Опровергается"}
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


def claim_noun(count):
    if 11 <= count % 100 <= 14:
        return "тезисов"
    if count % 10 == 1:
        return "тезис"
    if 2 <= count % 10 <= 4:
        return "тезиса"
    return "тезисов"


def report_label(report, text=""):
    cards = report.get("cards", [])
    status = report.get("status")
    if status in ("completed", "partial"):
        count = len(cards)
        facts = [card for card in cards if card.get("kind") == "fact"]
        noun = claim_noun(count)
        if not count:
            return "В тексте не найдено проверяемых тезисов"
        if not facts:
            kinds = "мнение или непроверяемая фраза" if noun == "тезис" else "мнения и непроверяемые фразы"
            return f"Фактов для проверки нет: {count} {noun} — {kinds}"
        if status == "partial":
            ready = sum(card.get("status") == "completed" for card in facts)
            unit = "факта" if claim_noun(len(facts)) == "тезис" else "фактов"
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


def card_label(card):
    gap = card.get("gap")
    if card.get("status") == "incomplete":
        return INCOMPLETE.get(gap, "Техническая ошибка")
    if card.get("kind") in KINDS:
        return KINDS[card["kind"]]
    if card.get("verdict") == "insufficient_data":
        return "Недостаточно данных" + (": " + INSUFFICIENT[gap] if gap in INSUFFICIENT else "")
    return VERDICTS.get(card.get("verdict"), "Неизвестный результат")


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


def highlighted_news(text, card):
    span = card.get("span")
    body = escape(text)
    if isinstance(span, (list, tuple)) and len(span) == 2:
        start, end = span
        if (type(start) is int and type(end) is int and 0 <= start < end <= len(text)
                and text[start:end] == card.get("quote") and card.get("gap") != "claim_quote_mismatch"):
            body = escape(text[:start]) + "<mark>" + escape(text[start:end]) + "</mark>" + escape(text[end:])
    return f'<div style="white-space: pre-wrap; overflow-wrap: anywhere">{body}</div>'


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
