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

from app import adapter, runtime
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
        st.text("Чтобы запускать проверки, задайте в .env: " + ", ".join(keys) + ". Примеры работают и без этого.")
    return bool(keys)


def input_screen():
    st.write("Находит в новости проверяемые факты и ищет к ним цитаты на сайтах ЦБ, Росстата, "
             "правительства и крупных СМИ. Перед выводами откройте источники.")
    st.write("Готовые примеры открываются сразу и бесплатно.")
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
    st.caption("Около 30 секунд на факт. Запуск платный, одновременно идёт одна проверка.")
    shared_checks(current, last)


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


def reading_guide():
    with st.expander("Как читать результат", expanded=False, key=f"guide_{state.report_number}"):
        st.write("«Подтверждается» и «Опровергается»: агент нашёл прямую цитату, которая покрывает тезис целиком.")
        st.write("«Не хватило данных»: например, ни одна цитата не совпадает с тезисом во всех деталях "
                 "(кто, что, когда, сколько) или источники расходятся. Цитаты против проверьте вручную.")
        st.write("«Проверка прервалась»: технический сбой. Найденные цитаты сохранены.")
        st.write("Мнения автора и фразы без конкретики, которые не с чем сверить, агент не проверяет.")
        hosts = dict.fromkeys(host.strip().lower().removeprefix("www.") for host in state.params.get("hosts", []))
        if hosts:
            st.write("Сайты поиска: " + ", ".join(hosts))
        st.write("Надёжность источника не оценивалась. "
                 "Несколько цитат с одного сайта могут ссылаться на один источник.")


def render_evidence(item, key, *, show_direct=False, warn_coverage=True):
    st.text(item.get("quote", ""))
    url = adapter.source_url(item.get("url"))
    source = (item.get("source_id") or "Источник не указан").removeprefix("www.")
    if url:
        parts = urlsplit(url)
        source = parts.hostname.removeprefix("www.") + parts.path
        if len(source) > 60:
            source = source[:59] + "…"
    published = adapter.format_date(item.get("published_at"), "%d.%m.%Y", fallback="")
    if published:
        source += f" · опубликовано {published}"
    st.html(f'<small style="color: color-mix(in srgb, currentColor 45%, gray); overflow-wrap: anywhere">'
            f'{escape(source)}</small>')
    if url:
        st.link_button("Открыть источник", url, key=key)
    if warn_coverage and item.get("covers_conditions") is False:
        st.warning("Цитата покрывает не все условия тезиса")
    if show_direct and item.get("direct") is True:
        st.caption("Первоисточник, по оценке агента")
    rationale = item.get("rationale")
    if rationale:
        st.caption("Комментарий агента")
        # Агент называет документы внутренними номерами D1, D2.
        st.text(re.sub(r"\b([Дд]окумент\w*\s+)?D(\d+)\b", lambda m: (m[1] or "документ ") + m[2],
                       adapter.comment_text(rationale)))


STANCES = {"supports": "Цитата за", "refutes": "Цитата против", "context": "Контекст"}
NO_STANCE = "Позиция не указана"


def empty_evidence(card):
    return "Цитат нет: проверка прервалась" if card.get("status") == "incomplete" else "Агент не нашёл цитат"


def evidence_tab(card, number):
    evidence = card.get("evidence", [])
    if not evidence:
        st.text(empty_evidence(card))
        return
    groups = {heading: [] for heading in (*STANCES.values(), NO_STANCE)}
    for i, item in enumerate(evidence):
        groups[STANCES.get(item.get("stance"), NO_STANCE)].append((i, item))
    for heading, group in groups.items():
        if group:
            st.markdown(f"**{heading}**")
            for i, item in group:
                render_evidence(item, f"source_{number}_{i}", show_direct=True)


def trace_tab(card):
    review = card.get("diagnostics") or diagnose(card)
    if review["sources"]:
        st.caption("Упомянутые источники")
        for item in review["sources"]:
            if item["status"] == "read":
                st.text(f'{item["source"]} · материал прочитан')
            else:
                for flag in review["flags"]:
                    if flag["source"] == item["source"] and flag["code"].startswith("source_"):
                        st.text(flag["message"])
    notes = [f["message"] for f in review["flags"] if f["code"] in adapter.TECHNICAL_FLAGS]
    if notes:
        st.caption("Заметки о поиске")
        for note in notes:
            st.text(note)
    gap = card.get("gap")
    if gap:
        st.text(f"Причина остановки: {adapter.INSUFFICIENT.get(gap) or adapter.INCOMPLETE.get(gap) or gap}")
    decisions = {"keep": "оставлена", "reject": "отклонена", "uncertain": "под вопросом"}
    for record in card.get("trace", []):
        st.text(f"Раунд {record.get('round', '—')}")
        for query in record.get("plan", {}).get("yandex", []):
            st.text(f"Запрос: {query.get('q', '')}\nЦель: {query.get('intent', '')}")
        for step in record.get("steps", []):
            if step.get("selection_reason") == "untried_host_after_read_failures":
                st.caption("Страницы не открылись. Последняя попытка в раунде отдана другому сайту.")
            subject = step.get("query") or step.get("url") or "Поиск"
            st.text(f"{subject} · {adapter.step_label(step)}")
        for decision in record.get("critic", []):
            code = decision.get("decision")
            st.text(f"Отбор цитат: {decisions.get(code, code or '—')}\n"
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
        evidence = card.get("evidence", [])
        main, quotes, trace = st.tabs(["Главное", f"Все цитаты ({len(evidence)})", "Ход поиска"])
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
            review = card.get("diagnostics") or diagnose(card)
            already_shown = {"incomplete", "conflicting_evidence"} | adapter.TECHNICAL_FLAGS
            if category == "counterevidence" and card.get("status") != "incomplete":
                already_shown.add("partial_refutation")
            hints = [f for f in review["flags"] if f["code"] not in already_shown]
            if hints:
                st.caption("На что обратить внимание")
                for flag in hints:
                    st.text(flag["message"])
            if card.get("status") == "incomplete":
                st.warning("Проверка прервалась, вывода нет."
                           + (" Цитаты ниже найдены до сбоя." if evidence else ""))
            elif category == "counterevidence":
                against = [e for e in evidence if e.get("stance") == "refutes"]
                detail = ("они покрывают не все его условия" if all(e.get("covers_conditions") is False for e in against)
                          else "агент не счёл их достаточными для вердикта")
                st.warning(f"Есть цитаты против тезиса, но {detail}. Проверьте вручную.")
            best = []
            if card.get("gap") == "conflicting_evidence":
                best = [item for side in ("supports", "refutes")
                        if (item := adapter.best_evidence(card, side)) is not None]
            if not best and evidence:
                best = [adapter.best_evidence(card)]
            if not best:
                st.text(empty_evidence(card))
            for index, item in enumerate(best):
                st.caption(STANCES.get(item.get("stance"), NO_STANCE))
                render_evidence(item, f"best_{number}_{index}",
                                warn_coverage=not (category == "counterevidence" and item.get("stance") == "refutes"))
            confidence = card.get("confidence")
            if confidence:
                level = {"high": "высокая", "medium": "средняя", "low": "низкая"}.get(confidence, confidence)
                message = f"Уверенность агента: {level}"
                if confidence == "medium" and card.get("confidence_reason") == "direct_quote_covers_conditions":
                    message += " (ставится всегда, когда найдена прямая цитата)"
                st.caption(message)
        with quotes:
            evidence_tab(card, number)
        with trace:
            trace_tab(card)


def report_screen():
    report = state.report
    cards = report.get("cards", [])
    checked_at = adapter.format_date(report.get("as_of"))
    if state.example:
        st.info(f"Сохранённый пример, проверка от {checked_at}. Новый запуск может дать другой результат.")
    with st.container(key="report_summary"):
        st.subheader(adapter.report_summary(report, state.report_text), anchor=False)
    if cards and not any(card.get("kind") == "fact" for card in cards):
        st.info("Агент не нашёл в тексте проверяемых фактов.")
    status = report.get("status")
    interrupted = [card for card in cards if card.get("status") == "incomplete"]
    needs_retry = status != "completed" or bool(interrupted)
    rejected_keys = bool(interrupted) and all(adapter.search_failure(card) in ("http_401", "http_403")
                                              for card in interrupted)
    show_retry = needs_retry and not state.example and not rejected_keys
    if cards and show_retry:
        message, retry = st.columns([3, 1])
        message.warning(adapter.report_label(report, state.report_text))
    else:
        retry = st
        if cards and needs_retry:
            st.warning(adapter.report_label(report, state.report_text))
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
    if cards:
        news, side = st.columns([3, 1], gap="medium")
        news.html(html)
        side.html(adapter.legend(cards))
    else:
        st.html(html)
    filename = state.example or state.params.get("run_id", "report")
    for number, card in enumerate(cards, 1):
        try:
            render_card(card, number, omitted.get(number))
        except Exception as exc:
            runtime.log_event(runtime.log_directory(), state.params.get("run_id"), card_index=number - 1,
                              error_code=type(exc).__name__)
            st.error(f"{number}. Карточку не удалось показать")
    reading_guide()
    with st.expander("Для разработчиков"):
        st.caption("Параметры запуска")
        st.text(f"Дата публикации: {state.report_date or 'не указана'}\n"
                f"Время проверки: {checked_at}\n"
                f"Максимум раундов: {report.get('max_rounds', '—')}\n"
                f"Ветки поиска: {', '.join(report.get('search_branches', [])) or '—'}\n"
                f"Сайты поиска: {', '.join(state.params.get('hosts', [])) or '—'}\n"
                f"Вызовов модели: {state.params.get('model_calls', '—')}")
        trace_id = report.get("langfuse_trace_id")
        if trace_id and re.fullmatch(r"[a-f0-9]{32}", trace_id):
            st.link_button("Открыть трассу в локальном Langfuse",
                           f"http://127.0.0.1:3000/project/sverka/traces/{trace_id}")
            st.code(trace_id, language=None)
        st.download_button("Скачать JSON", json.dumps(state.report, ensure_ascii=False, indent=2),
                           file_name=f"{filename}.json", mime="application/json", on_click="ignore")


def main():
    st.set_page_config(page_title="Сверка", layout="centered")
    load_dotenv(Path(".env"))
    runtime.log_directory()
    st.html('<style>[data-testid="stStatusWidget"]{display:none}'
            '[data-testid="stMainBlockContainer"]{max-width:960px}'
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
    if state.running is not None:
        wait_for_report()
    if state.phase == "report":
        report_screen()
    elif state.phase == "input":
        input_screen()


main()
