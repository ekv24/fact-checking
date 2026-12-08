from datetime import date, datetime
from html import escape
import json
import os
import re
from pathlib import Path
import time
from urllib.parse import urlsplit

from dotenv import load_dotenv
import streamlit as st

from app import adapter, runtime


EXAMPLES = Path(__file__).with_name("examples")
state = st.session_state


def login():
    state.login_error = runtime.authenticate(state.login, state.password)
    state.authenticated = state.login_error is None
    state.password = ""


def missing_keys():
    keys = [key for key in ("NEURALDEEP_API_KEY", "YANDEX_API_KEY") if not os.getenv(key)]
    if not runtime.web_hosts():
        keys.append("WEB_HOSTS (хотя бы один сайт)")
    return keys


def clear_error():
    state.error = None


def remember_input():
    state.text = adapter.normalize(state.draft)
    state.published_at = state.date.isoformat() if state.date else None


def show_report(report, params, text, published_at, *, example=None, job=None):
    state.report = report
    state.params = params
    state.report_date = published_at
    state.report_text = text
    state.example = example
    state.error = None
    if job is None or state.shown_job is not job:
        state.shown_job = job
        state.report_number += 1
    state.phase = "report"


def open_example(data):
    if state.running is not None:
        return
    remember_input()
    params = {key: data[key] for key in ("model_calls", "hosts", "published_at")}
    show_report(data["output"], params, data["input_text"], data["published_at"], example=data["id"])


def start(retry=False):
    if state.running is not None or not state.authenticated:
        return
    if state.phase != ("report" if retry else "input"):
        return
    if retry:
        text, published_at = state.report_text, state.report_date
    else:
        remember_input()
        text, published_at = state.text, state.published_at
    state.error = adapter.validate(text)
    if state.error or missing_keys():
        return

    try:
        run = runtime.start_check(text, published_at)
    except ValueError as exc:
        state.error = str(exc)
        return
    if run is not None:
        follow(run)


def follow(run, save_input=False):
    if save_input:
        remember_input()
    state.running = run
    state.error = None
    state.phase = "running"


def open_last(finished):
    remember_input()
    show_report(finished.report, finished.params, finished.run.text, finished.run.published_at, job=finished.run.job)


def shared_checks(current, last):
    if current:
        st.info(f"Идёт проверка (запущена в {current.started_at:%H:%M})")
        st.button("Следить за проверкой", on_click=follow, args=(current, state.phase == "input"))

        @st.fragment(run_every=2)
        def refresh_when_finished():
            if current.job.done():
                st.rerun()

        refresh_when_finished()
    if last:
        st.button(f"Открыть последнюю проверку ({last.finished_at:%H:%M})", on_click=open_last, args=(last,))


def edit():
    state.phase = "input"
    state.error = None


def key_notice():
    keys = missing_keys()
    if keys:
        st.text("Для проверки укажите " + ", ".join(keys) + ". Сохранённые примеры доступны.")
    return bool(keys)


def input_screen():
    st.write("Находит в новости проверяемые факты и ищет к ним цитаты на сайтах ЦБ, Росстата, "
             "правительства и крупных СМИ. Вердикт ставит агент, решение — за вами.")
    st.write("Нет своей новости? Откройте готовый пример — бесплатно и сразу:")
    for column, name in zip(st.columns(3), ("H09", "H02", "D09")):
        data = json.loads((EXAMPLES / f"{name}.json").read_text(encoding="utf-8"))
        column.button(data["title"], on_click=open_example, args=(data,), width="stretch")
    state.setdefault("draft", state.text)
    state.setdefault("date", date.fromisoformat(state.published_at) if state.published_at else None)
    st.text_area("Текст новости", key="draft", height=200, on_change=clear_error,
                 placeholder="Например: Банк России 24 октября 2025 года снизил ключевую ставку до 16,5%.")
    if state.error:
        st.error(state.error)
    length = len(adapter.normalize(state.draft))
    if length > 3000 and not state.error:
        st.warning("Проверка может занять больше 10 минут")
    st.date_input("Дата публикации (необязательно)", value=None, format="DD.MM.YYYY", key="date",
                  help="Помогает агенту понять «вчера», «в прошлом месяце» и т. п.")
    disabled = key_notice()
    current, last = runtime.checks()
    st.button("Проверить", type="primary", on_click=start, disabled=disabled or current is not None)
    st.caption("Около 30 секунд на каждый факт. Запуск платный, одновременно идёт одна проверка.")
    shared_checks(current, last)


def wait_for_report():
    run = state.running
    deadline = run.started_clock + adapter.TIMEOUT + 60
    with st.spinner(f"Идёт проверка, запущена в {run.started_at:%H:%M}. Около 30 с на каждую проверяемую "
                    "фразу. Можно закрыть вкладку: результат откроется кнопкой „Открыть последнюю проверку“"):
        while not run.job.done() and time.monotonic() < deadline:
            time.sleep(0.5)
            if state.running is not run:
                return
    try:
        report, params = run.job.result(timeout=0)
    except BaseException:
        report, params = {"status": "no_response", "cards": []}, {}
    if report.get("status") == "invalid_input" and not report.get("cards"):
        state.phase = "input"
        state.error = adapter.report_label(report, run.text)
    else:
        show_report(report, params, run.text, run.published_at, job=run.job)
    state.running = None


def reading_guide():
    with st.expander("Как читать результат", expanded=False, key=f"guide_{state.report_number}"):
        st.write("Подтверждается / Опровергается — агент нашёл прямую цитату, которая покрывает тезис целиком.")
        st.write("Не хватило данных — например, ни одна цитата не совпадает с тезисом во всех деталях "
                 "(кто, что, когда, сколько) или источники расходятся. Цитаты против проверьте вручную.")
        st.write("Проверка прервалась — техническая причина. Найденные цитаты сохранены.")
        st.write("Мнение — оценка автора. Непроверяемая фраза — утверждение без конкретики, "
                 "которое не с чем сверить. Обе агент не проверяет.")
        hosts = dict.fromkeys(host.strip().lower().removeprefix("www.") for host in state.params.get("hosts", []))
        if hosts:
            st.write("Где искал: " + ", ".join(hosts))
        st.write("Telegram не используется. Надёжность источника не оценивалась. "
                 "Несколько цитат с одного сайта — не независимые подтверждения.")


def render_evidence(item, key, *, show_direct=False, warn_coverage=True):
    st.text(item.get("quote", ""))
    url = adapter.source_url(item.get("url"))
    source = (item.get("source_id") or "Источник не указан").removeprefix("www.")
    if url:
        parts = urlsplit(url)
        source = parts.hostname.removeprefix("www.") + parts.path
        if len(source) > 60:
            source = source[:59] + "…"
    published = item.get("published_at")
    if published:
        try:
            dt = datetime.fromisoformat(published)
            if dt.tzinfo is not None:
                dt = dt.astimezone(adapter.MOSCOW)
            source += f" · опубликовано {dt:%d.%m.%Y}"
        except (ValueError, OverflowError):
            pass
    st.html(f'<small style="color: color-mix(in srgb, currentColor 45%, gray); overflow-wrap: anywhere">'
            f'{escape(source)}</small>')
    if url:
        st.link_button("Открыть источник", url, key=key)
    if warn_coverage and item.get("covers_conditions") is False:
        st.warning("Цитата покрывает не все условия тезиса")
    if show_direct and item.get("direct") is True:
        st.caption("Прямое сообщение (оценка агента)")
    rationale = item.get("rationale")
    if rationale:
        st.caption("Комментарий агента")
        comment = re.sub(r"\b([Дд]окумент\w*)\s+D(\d+)\b", r"\1 \2", rationale)
        st.text(re.sub(r"\bD(\d+)\b", r"документ \1", comment) + ("…" if len(rationale) >= 300 else ""))


def stance_labels(card):
    if card.get("status") != "incomplete" and card.get("verdict") in adapter.VERDICTS:
        return {"supports": "Источник подтверждает", "refutes": "Источник опровергает", "context": "Контекст"}
    return {"supports": "Цитата за", "refutes": "Цитата против", "context": "Контекст"}


def empty_evidence(card):
    return "Цитат нет: поиск не завершился" if card.get("status") == "incomplete" else "Агент не нашёл цитат"


def evidence_tab(card, number):
    evidence = card["evidence"]
    if not evidence:
        st.text(empty_evidence(card))
        return
    sides = stance_labels(card)
    groups = {heading: [] for heading in (*sides.values(), "Сторона не указана")}
    for i, item in enumerate(evidence):
        groups[sides.get(item.get("stance"), "Сторона не указана")].append((i, item))
    for heading, group in groups.items():
        if group:
            st.markdown(f"**{heading}**")
            for i, item in group:
                render_evidence(item, f"source_{number}_{i}", show_direct=True)


def trace_tab(card):
    gap = card.get("gap")
    if gap:
        st.text(f"Причина остановки: {adapter.INSUFFICIENT.get(gap) or adapter.INCOMPLETE.get(gap) or gap}")
    decisions = {"keep": "Оставить", "reject": "Отклонить", "uncertain": "Под вопросом"}
    for record in card.get("trace", []):
        st.text(f"Раунд {record.get('round', '—')}")
        for query in record.get("plan", {}).get("yandex", []):
            st.text(f"Запрос: {query.get('q', '')}\nЦель: {query.get('intent', '')}")
        for step in record.get("steps", []):
            subject = step.get("query") or step.get("url") or "Поиск"
            st.text(f"{subject} — {adapter.step_label(step)}")
        for decision in record.get("critic", []):
            code = decision.get("decision")
            st.text(f"Решение критика: {decisions.get(code, code or '—')}\n"
                    f"{decision.get('candidate_id', '')}\n{decision.get('reason', '')}")
        for item in record.get("discarded", []):
            reason = item.get("reason")
            if reason == "quote_mismatch":
                reason = "Цитата не совпала с текстом источника"
            st.text(f"Отброшено: {item.get('candidate_id', '')}\n{reason or 'Причина не указана'}")


def card_intro(card, span_note):
    if span_note:
        st.caption(span_note)
    text = card.get("text", "")
    if text.strip() and text.split() != card.get("quote", "").split():
        st.text(f"Агент понял так: {text}")


def render_card(card, number, span_note):
    label = adapter.card_label(card)
    quote = adapter.escape_label(card.get("quote", ""))
    if span_note == "Фраза не найдена в тексте новости":
        quote += " (не найдена в тексте)"
    with st.expander(f"{number}. {label} · {quote}", expanded=adapter.expanded(card)):
        category = adapter.card_category(card)
        if category == "unchecked":
            card_intro(card, span_note)
            if card["kind"] == "opinion":
                st.text("Агент отнёс фразу к мнениям и не проверял её")
            else:
                st.text("Агент счёл фразу непроверяемой и не проверял её")
            return
        main, quotes, trace = st.tabs(["Главное", f"Все цитаты ({len(card['evidence'])})", "Ход поиска"])
        with main:
            card_intro(card, span_note)
            slots = card.get("slots")
            if isinstance(slots, list):
                conditions = " · ".join(slot for slot in slots if isinstance(slot, str) and slot.strip())
                if conditions:
                    st.text(f"Что проверял агент: {conditions}")
            reason = adapter.card_reason(card)
            if reason:
                st.text(f"Почему: {reason}")
            if card.get("status") == "incomplete":
                st.warning("Проверка оборвалась — агент не сделал вывод."
                           + (" Цитаты ниже собраны до сбоя." if card["evidence"] else ""))
            elif category == "counterevidence":
                against = [e for e in card["evidence"] if e.get("stance") == "refutes"]
                detail = ("они покрывают не все его условия" if all(e.get("covers_conditions") is False for e in against)
                          else "агент не счёл их достаточными для вердикта")
                st.warning(f"Есть цитаты против тезиса, но {detail} — проверьте вручную")
            best = []
            if card.get("gap") == "conflicting_evidence":
                best = [item for side in ("supports", "refutes")
                        if (item := adapter.best_evidence(card, side)) is not None]
            if not best and card["evidence"]:
                best = [adapter.best_evidence(card)]
            if not best:
                st.text(empty_evidence(card))
            sides = stance_labels(card)
            for index, item in enumerate(best):
                st.caption(sides.get(item.get("stance"), "Сторона не указана"))
                render_evidence(item, f"best_{number}_{index}",
                                warn_coverage=not (category == "counterevidence" and item.get("stance") == "refutes"))
            confidence = card.get("confidence")
            if confidence:
                level = {"high": "высокая", "medium": "средняя", "low": "низкая"}.get(confidence, confidence)
                message = f"Уверенность агента: {level}"
                if confidence == "medium" and card.get("confidence_reason") == "direct_quote_covers_conditions":
                    message += " — его стандартная оценка, когда найдена прямая цитата. Это не вероятность."
                st.caption(message)
        with quotes:
            evidence_tab(card, number)
        with trace:
            trace_tab(card)


def report_screen():
    report = adapter.normalize_report(state.report)
    cards = report["cards"]
    if state.example:
        st.info(f"Сохранённый пример: настоящая проверка от {adapter.check_time(report.get('as_of'))}. "
                "Повторный запуск может дать другой результат.")
    with st.container(key="report_summary"):
        st.subheader(adapter.report_summary(report, state.report_text), anchor=False)
    if cards and not any(card.get("kind") == "fact" for card in cards):
        st.info("Проверяемых фактов агент не нашёл — ничего не проверено. Прочитайте текст сами.")
    status = report.get("status")
    interrupted = [card for card in cards if card.get("status") == "incomplete"]
    needs_retry = status != "completed" or bool(interrupted)
    rejected_keys = bool(interrupted) and all(adapter.search_failure(card) in ("http_401", "http_403")
                                              for card in interrupted)
    show_retry = needs_retry and not state.example and not rejected_keys
    message = retry = st
    if cards and show_retry:
        message, retry = st.columns([3, 1])
    if cards and needs_retry:
        message.warning(adapter.report_label(report, state.report_text))
    if state.error:
        st.error(state.error)
    if show_retry:
        disabled = key_notice()
        current, _ = runtime.checks()
        shared_checks(current, None)
        retry.button("Повторить (платно)", key=f"retry_{state.report_number}", on_click=start, args=(True,),
                     disabled=disabled or current is not None)
    st.button("Проверить другой текст", key="edit_top", on_click=edit)
    html, omitted = adapter.news_highlights(state.report_text, cards)
    st.html(html)
    if cards:
        present = {adapter.card_category(card) for card in cards}
        legend = [f"{color} — {label}" for key, (label, color, _) in adapter.CATEGORIES.items() if key in present]
        if interrupted and "incomplete" not in present:
            legend.append("пунктир и ⚠ — проверка прервалась")
        st.caption(" · ".join(legend) + ". Число в скобках — номер карточки.")
    filename = state.example or state.params.get("run_id", "report")
    for number, card in enumerate(cards, 1):
        try:
            render_card(card, number, omitted.get(number))
        except Exception as exc:
            runtime.log_event(runtime.log_directory(), filename, card_index=number - 1, error_code=type(exc).__name__)
            st.error(f"{number}. Карточку не удалось показать")
    reading_guide()
    with st.expander("Для разработчиков"):
        st.caption("Параметры запуска")
        publication = state.report_date
        st.text(f"Дата публикации: {publication or 'не указана'}\n"
                f"Время проверки: {adapter.check_time(report.get('as_of'))}\n"
                f"Максимум раундов: {report.get('max_rounds', '—')}\n"
                f"Настроенные ветки: {', '.join(report.get('search_branches', [])) or '—'}\n"
                f"Сайты: {', '.join(state.params.get('hosts', [])) or '—'}\n"
                f"Вызовов модели: {state.params.get('model_calls', '—')}\nTelegram не использовался.")
        st.download_button("Скачать JSON", json.dumps(state.report, ensure_ascii=False, indent=2),
                           file_name=f"{filename}.json", mime="application/json", on_click="ignore")


def main():
    st.set_page_config(page_title="Сверка", layout="centered")
    load_dotenv(Path(".env"))
    runtime.log_directory()
    st.html('<style>[data-testid="stStatusWidget"]{display:none}'
            '@media(max-width: 600px){.st-key-report_summary h3{font-size:1.25rem;line-height:1.35}}</style>')
    st.title("Сверка")
    if not os.getenv("SVERKA_LOGIN") or not os.getenv("SVERKA_PASSWORD"):
        st.info("Вход не настроен")
        return
    if not state.get("authenticated", False):
        with st.form("sign_in"):
            st.text_input("Логин", key="login")
            st.text_input("Пароль", key="password", type="password")
            st.form_submit_button("Войти", on_click=login)
        if state.get("login_error"):
            st.error(state.login_error)
        return
    for key, default in (("phase", "input"), ("running", None), ("shown_job", None), ("text", ""), ("published_at", None),
                         ("report_number", 0), ("error", None)):
        state.setdefault(key, default)
    if state.phase == "report" and "report_date" not in state:
        state.report_date = state.params.get("published_at", state.published_at)
    if state.running is not None:
        wait_for_report()
    if state.phase == "report":
        report_screen()
    elif state.phase == "input":
        input_screen()


main()
