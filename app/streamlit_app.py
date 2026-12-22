from datetime import date
from html import escape
import json
import os
import re
from pathlib import Path
import time
from urllib.parse import urlsplit

from dotenv import load_dotenv
import streamlit as st

from app import adapter, runtime, scheme
from fact_agent.heuristics import diagnose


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
    params = {key: data[key] for key in ("model_calls", "hosts")}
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
        st.info("Новые проверки выключены: владелец сервиса не настроил " + ", ".join(keys)
                + ". Готовые отчёты и примеры открываются.")
    return bool(keys)


def input_screen():
    st.header("Проверьте факты в новости", anchor=False)
    st.write("Агент найдёт в тексте факты и поищет для каждого цитату на сайтах ЦБ, Росстата, "
             "правительства и крупных СМИ.")
    state.setdefault("draft", state.text)
    state.setdefault("date", date.fromisoformat(state.published_at) if state.published_at else None)
    with st.container(border=True, key="form"):
        st.text_area("Текст новости", key="draft", height=200, on_change=clear_error,
                     placeholder="Например: Банк России 24 октября 2025 года снизил ключевую ставку до 16,5%.")
        if state.error:
            st.error(state.error)
        length = len(adapter.normalize(state.draft))
        if length > 3000 and not state.error:
            st.warning("Проверка может занять больше 10 минут")
        day, action = st.columns([3, 2], vertical_alignment="bottom")
        day.date_input("Дата публикации (необязательно)", value=None, format="DD.MM.YYYY", key="date",
                       help="Помогает агенту понять «вчера», «в прошлом месяце» и т. п.")
        disabled = key_notice()
        current, last = runtime.checks()
        action.button("Проверить", type="primary", on_click=start, disabled=disabled or current is not None,
                      width="stretch")
        st.caption("Около 30 секунд и 3 ₽ на факт.")
    shared_checks(current, last)
    st.caption("Или откройте готовый пример")
    for column, name in zip(st.columns(3), ("H09", "H02", "D09")):
        data = json.loads((EXAMPLES / f"{name}.json").read_text(encoding="utf-8"))
        column.button(data["title"], on_click=open_example, args=(data,), width="stretch")


def wait_for_report():
    run = state.running
    deadline = run.started_clock + adapter.TIMEOUT + 60
    with st.spinner(f"Идёт проверка (запущена в {run.started_at:%H:%M}), около 30 секунд на факт. "
                    "Вкладку можно закрыть: результат откроется кнопкой «Открыть последнюю проверку»"):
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
    st.rerun()  # шапка уже нарисована для экрана ожидания


STANCES = {"supports": "Цитата за", "refutes": "Цитата против", "context": "Цитата по теме"}
NO_STANCE = "Позиция не указана"


def render_evidence(item, key, *, comment=True, warn_coverage=True):
    url = adapter.source_url(item.get("url"))
    source = (item.get("source_id") or "Источник не указан").removeprefix("www.")
    if url:
        source = urlsplit(url).hostname.removeprefix("www.")
    published = adapter.format_date(item.get("published_at"), "%d.%m.%Y", fallback="")
    if published:
        source += f", {published}"
    with st.container(key=f"quote_{key}", gap="xxsmall"):
        st.html(adapter.quote_block(item.get("quote", "")))
        if url:
            st.link_button(f"{source} ↗", url, key=key, type="tertiary")
        else:
            st.html(f"<small>{escape(source)}</small>")
    if warn_coverage and item.get("covers_conditions") is False:
        st.caption("Цитата совпадает с фразой не во всём")
    text = adapter.plain_comment(item.get("rationale")) if comment else ""
    if text:
        agent_note(text)


def agent_note(comment):
    """Текст модели без разметки: знаки доллара и ссылки в нём не должны срабатывать."""
    st.html(f'<div class="sv-note">Агент: {escape(comment)}</div>')


def drawing(build, report):
    """Схема необязательна: ошибка в одной карточке не должна закрыть весь отчёт."""
    try:
        return build(report)
    except Exception as exc:
        runtime.log_event(runtime.log_directory(), state.params.get("run_id"), error_code=type(exc).__name__)
        return ""


def card_details(card, review, best):
    text = scheme.reworded(card)
    if text:
        st.text(f"Агент понял фразу так: {text}")
    st.html(scheme.claim_scheme(card, best))
    if adapter.card_category(card) in adapter.VERDICTS:
        for item in best:
            if comment := adapter.plain_comment(item.get("rationale")):
                agent_note(comment)
    for flag in review["flags"]:
        if flag["code"] in ("context_covers", "access_limited", "quote_mismatch"):
            st.caption(flag["message"])


def conclusion(card, category):
    """Одна строка о том, почему вывода нет."""
    reason = adapter.card_reason(card)
    if scheme.retold(card):
        return "Условия совпали, но это пересказ. Прямого сообщения агент не нашёл."
    if card.get("gap") == "missing_direct_evidence" and not card.get("evidence"):
        return ""
    if category == "counterevidence" and card.get("status") != "incomplete" and card.get("gap") != "conflicting_evidence":
        against = [item for item in card["evidence"] if item.get("stance") == "refutes"]
        partial = all(item.get("covers_conditions") is False for item in against)
        reason = ("источник говорит другое, но условия совпали не полностью" if partial
                  else "источник говорит другое, но агент не счёл цитату достаточной для вывода")
        return f"{reason.capitalize()}. Проверьте сами."
    if reason:
        reason = reason[0].upper() + reason[1:] + "."
        if card.get("status") == "incomplete" and card.get("evidence"):
            reason += " Вывода нет, цитаты ниже найдены до сбоя."
        elif category == "counterevidence":
            reason += " Проверьте сами."
    return reason


def render_card(card, number, span_note):
    """Слева фраза из новости с выводом, справа цитата из источника."""
    category = adapter.card_category(card)
    if category == "unchecked":
        st.html(adapter.card_heading(card, number))
        if span_note:
            st.caption(span_note)
        st.text("Мнения агент не проверяет." if card["kind"] == "opinion"
                else "Здесь нечего сверить с источниками.")
        return
    evidence = card.get("evidence") or []
    best = []
    if card.get("gap") == "conflicting_evidence":
        best = [item for side in ("supports", "refutes")
                if (item := adapter.best_evidence(card, side)) is not None]
    if not best and evidence:
        best = [adapter.best_evidence(card)]
    interrupted = card.get("status") == "incomplete"
    agreed = category in adapter.VERDICTS
    reason = conclusion(card, category)
    review = card.get("diagnostics") or diagnose(card)
    if best:
        phrase, source = st.columns(2, gap="medium")
    else:
        phrase = source = st.container()
    with phrase:
        st.html(adapter.card_heading(card, number))
        if span_note:
            st.caption(span_note)
        if reason:
            (st.warning if interrupted else st.text)(reason)
        if not best and not interrupted:
            st.text("Агент не нашёл цитат")
        if len(best) == 1 and not agreed and (comment := adapter.plain_comment(best[0].get("rationale"))):
            agent_note(comment)
        hidden = {"incomplete", "conflicting_evidence", "one_source"} | adapter.TECHNICAL_FLAGS
        if category == "counterevidence" and not interrupted:
            hidden.add("partial_refutation")
        for flag in review["flags"]:
            if flag["code"] not in hidden:
                st.caption(flag["message"])
    with source:
        for index, item in enumerate(best):
            stance = item.get("stance")
            if not agreed or stance != card["verdict"]:
                st.caption(STANCES.get(stance, NO_STANCE))
            # Общая причина слева уже говорит о неполном совпадении.
            told = card.get("gap") == "missing_direct_evidence" or category == "counterevidence" and stance == "refutes"
            render_evidence(item, f"best_{number}_{index}", comment=len(best) > 1, warn_coverage=not told)
        if agreed and len(scheme.deciding_sites(card)) == 1:
            st.caption(("Подтверждение" if category == "supports" else "Опровержение") + " нашлось только на одном сайте")
    more = len(evidence) - len(best)
    label = f"Ещё {scheme.counted(more, 'цитата', 'цитаты', 'цитат')} и ход поиска" if more > 0 else "Ход поиска"
    with st.expander(label, key=f"details_{state.report_number}_{number}"):
        card_details(card, review, best)


def about_check(report, checked_at):
    if picture := drawing(scheme.run_scheme, report):
        with st.container(border=True, key="run"):
            st.html(f'<h2 class="sv-title">На чём держатся выводы</h2><div class="sv-sub">Каждый квадратик ведёт на страницу, которую открывал агент</div>{picture}')
    with st.expander("Об этой проверке", key=f"about_{state.report_number}"):
        st.write("Вывод появляется, когда модель решила, что цитата прямо отвечает на фразу и условия совпадают. "
                 "Она может ошибиться, поэтому сравните цитату с фразой сами. Надёжность сайтов агент не оценивает.")
        hosts = dict.fromkeys(host.strip().lower().removeprefix("www.") for host in state.params.get("hosts", []))
        if hosts:
            st.caption("Сайты поиска: " + ", ".join(hosts))
        published = adapter.format_date(state.report_date, "%d.%m.%Y", fallback="не указана")
        st.caption(f"Проверено {checked_at}. Дата публикации: {published}.")
        trace_id = report.get("langfuse_trace_id")
        if trace_id and re.fullmatch(r"[a-f0-9]{32}", trace_id):
            st.link_button("Открыть трассу в локальном Langfuse",
                           f"http://127.0.0.1:3000/project/sverka/traces/{trace_id}")
        filename = state.example or state.params.get("run_id", "report")
        st.download_button("Скачать отчёт (JSON)", json.dumps(report, ensure_ascii=False, indent=2),
                           file_name=f"{filename}.json", mime="application/json", on_click="ignore")


def report_screen():
    report = state.report
    cards = report.get("cards", [])
    checked_at = adapter.format_date(report.get("as_of"))
    status = report.get("status")
    interrupted = [card for card in cards if card.get("status") == "incomplete"]
    needs_retry = status != "completed" or bool(interrupted)
    rejected_keys = bool(interrupted) and all(adapter.search_failure(card) in ("http_401", "http_403")
                                              for card in interrupted)
    show_retry = needs_retry and not state.example and not rejected_keys
    if state.example:
        st.caption(f"Сохранённый пример от {checked_at}. Новая проверка может дать другой результат.")
    if not cards:
        st.subheader(adapter.report_label(report, state.report_text), anchor=False)
    elif needs_retry:
        st.warning(adapter.report_label(report, state.report_text))
    if cards and not any(card.get("kind") == "fact" for card in cards):
        st.info("Агент не нашёл в тексте проверяемых фактов.")
    if state.error:
        st.error(state.error)
    if show_retry:
        disabled = key_notice()
        current, _ = runtime.checks()
        shared_checks(current, None)
        st.button("Повторить (платно)", key=f"retry_{state.report_number}", on_click=start, args=(True,),
                  disabled=disabled or current is not None)
    html, omitted = adapter.news_highlights(state.report_text, cards)
    if cards:
        st.html(adapter.summary_line(cards))
        if line := drawing(scheme.run_line, report):
            st.caption(line)
    with st.container(key="news"):
        label = "Текст примера" if state.example else "Текст, который прислали на проверку"
        st.html(f'<div class="sv-label">{label}</div>{html}')
    for number, card in enumerate(cards, 1):
        try:
            with st.container(border=True, key=f"fact_{number}"):
                render_card(card, number, omitted.get(number))
        except Exception as exc:
            runtime.log_event(runtime.log_directory(), state.params.get("run_id"), card_index=number - 1,
                              error_code=type(exc).__name__)
            st.error(f"{number}. Карточку не удалось показать")
    about_check(report, checked_at)


def main():
    st.set_page_config(page_title="Сверка", layout="centered")
    load_dotenv(Path(".env"))
    runtime.log_directory()
    st.html(f"<style>{Path(__file__).with_name('style.css').read_text(encoding='utf-8')}</style>")
    top = st.container(key="top", horizontal=True, horizontal_alignment="distribute", vertical_alignment="center")
    top.html('<h1 style="margin: 0; padding: 0; font: 700 1.5rem &quot;Source Serif&quot;, Georgia, serif">Сверка</h1>')
    if state.get("authenticated") and state.get("phase") == "report":
        top.button("Проверить другой текст", key="edit_top", on_click=edit)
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
    if state.running is not None:
        wait_for_report()
    if state.phase == "report":
        report_screen()
    elif state.phase == "input":
        input_screen()


main()
