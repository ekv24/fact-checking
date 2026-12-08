from datetime import date
import json
import os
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


def show_report(report, params, text, example=None, job=None):
    state.report = report
    state.params = params
    state.report_text = text
    state.example = example
    state.error = None
    if job is None or state.shown_job is not job:
        state.shown_job = job
        state.report_number += 1
    state.phase = "report"


def open_example():
    if state.running is not None:
        return
    remember_input()
    name = state.example_choice
    data = json.loads((EXAMPLES / f"{name}.json").read_text(encoding="utf-8"))
    params = {key: data[key] for key in ("model_calls", "hosts", "published_at")}
    show_report(data["output"], params, data["input_text"], name)


def start(retry=False):
    if state.running is not None or not state.authenticated:
        return
    if state.phase != ("report" if retry else "input"):
        return
    if not retry:
        remember_input()
    state.error = adapter.validate(state.text)
    if state.error or missing_keys():
        return

    try:
        run = runtime.start_check(state.text, state.published_at)
    except ValueError as exc:
        state.error = str(exc)
        return
    if run is not None:
        follow(run)


def follow(run):
    state.running = run
    state.text = run.text
    state.published_at = run.published_at
    state.error = None
    state.phase = "running"


def open_last(finished):
    state.text = finished.run.text
    state.published_at = finished.run.published_at
    show_report(finished.report, finished.params, state.text, job=finished.run.job)


def shared_checks(current, last):
    if current:
        st.info(f"Идёт проверка (запущена в {current.started_at:%H:%M})")
        st.button("Следить за проверкой", on_click=follow, args=(current,))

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
    st.caption("Вставьте короткую новость. Агент выделит тезисы и для каждого покажет вердикт "
               "и цитаты из источников со ссылками. Решение о правке остаётся за вами.")
    state.setdefault("draft", state.text)
    state.setdefault("date", date.fromisoformat(state.published_at) if state.published_at else None)
    st.text_area("Текст новости", key="draft", height=200, on_change=clear_error)
    if state.error:
        st.error(state.error)
    length = len(adapter.normalize(state.draft))
    if length > 3000 and not state.error:
        st.warning("Проверка может занять больше 10 минут")
    elif length <= 3000:
        st.caption("Если в тексте больше 3000 символов, проверка может занять больше 10 минут.")
    st.date_input("Дата публикации", value=None, format="DD.MM.YYYY", key="date")
    disabled = key_notice()
    current, last = runtime.checks()
    st.button("Проверить", type="primary", on_click=start, disabled=disabled or current is not None)
    shared_checks(current, last)
    st.selectbox("Сохранённый пример", ("H09", "H02", "D09"), key="example_choice")
    st.caption("Примеры открываются сразу и бесплатно")
    st.button("Открыть пример", on_click=open_example)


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
    state.text = run.text
    state.published_at = run.published_at
    if report.get("status") == "invalid_input":
        state.phase = "input"
        state.error = adapter.report_label(report, run.text)
    else:
        show_report(report, params, run.text, job=run.job)
    state.running = None


def reading_guide():
    with st.expander("Как читать результат", expanded=state.report_number == 1,
                     key=f"guide_{state.report_number}"):
        st.text("«Подтверждается» и «Опровергается» показывают, как прямая цитата соотносится "
                "с тезисом. «Недостаточно данных» означает, что агенту не хватило доказательств "
                "для вывода. Это не значит, что тезис верен: агент не нашёл цитаты, которая подтверждает или "
                "опровергает его целиком. Смотрите цитаты „Опровергает“ — они могут указывать на ошибку")
        st.text("Мнения и непроверяемые фразы агент пропускает. При технической ошибке "
                "проверка прервалась. Уже полученные цитаты остаются в отчёте.")
        if not state.example:
            st.text("Поиск ограничен списком WEB_HOSTS. "
                    "По умолчанию в списке ЦБ, Росстат, правительство, ТАСС, РИА, Интерфакс, "
                    "РБК, Коммерсантъ и Ведомости.")
        if "hosts" in state.params:
            st.text(f"Хостов в этом запуске: {len(state.params['hosts'])}")
        st.text("Telegram не используется. Надёжность источника не оценивалась. "
                "Несколько цитат с одного сайта не считаются независимыми подтверждениями.")
        st.text("Запуск на новом тексте платный. Ожидание — около 30 с на каждую проверяемую фразу.")


def evidence_tab(card, number):
    evidence = card.get("evidence", [])
    if card.get("status") == "incomplete" and evidence:
        st.warning("Получено до сбоя")
    for stance, heading in (("supports", "Подтверждает"), ("refutes", "Опровергает"), ("context", "Контекст")):
        st.markdown(f"**{heading}**")
        group = [(i, item) for i, item in enumerate(evidence) if item.get("stance") == stance]
        if not group:
            st.caption("Агент не нашёл таких цитат")
        for i, item in group:
            st.text(item.get("quote", ""))
            url = adapter.source_url(item.get("url"))
            st.text(urlsplit(url).hostname if url else item.get("source_id", "Источник не указан"))
            if url:
                st.link_button("Открыть источник", url, key=f"source_{number}_{i}")
            if item.get("covers_conditions") is False:
                st.warning("Цитата не покрывает все условия тезиса")
            st.caption("Прямое сообщение (оценка агента)" if item.get("direct") else "Не помечено как прямое")
            if item.get("rationale"):
                st.caption("Комментарий агента", help="D1, D2 и т. п. — внутренние номера документов.")
                st.text(item["rationale"])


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


def render_card(card, number):
    label = adapter.card_label(card)
    quote = adapter.escape_label(card.get("quote", ""))
    with st.expander(f"{label} · {quote}", expanded=adapter.expanded(card)):
        st.caption("Как агент понял тезис")
        st.text(card.get("text", ""))
        st.caption("Уверенность")
        if card.get("confidence") == "medium":
            st.text("Средняя, по правилу агента: найдена прямая цитата, покрывающая условия тезиса. "
                    "Вероятность ошибки не оценивалась")
        elif card.get("status") == "incomplete":
            st.text("Не оценивалась: проверка не завершена")
        elif card.get("kind") in adapter.KINDS:
            st.text("Не оценивалась: фраза не проверяется")
        else:
            st.text("Не оценивалась: вердикт не вынесен")
        if card.get("kind") in adapter.KINDS:
            st.text("Агент такие фразы не проверяет")
            st.caption("В тексте")
            st.html(adapter.highlighted_news(state.report_text, card))
            return
        if card.get("verdict") == "insufficient_data" and any(e.get("stance") == "refutes" for e in card["evidence"]):
            st.warning("Есть цитаты против тезиса, но они покрывают не все его условия — проверьте вручную")
        quotes, news, trace = st.tabs(["Цитаты", "В тексте", "Ход поиска"])
        with quotes:
            evidence_tab(card, number)
        with news:
            st.html(adapter.highlighted_news(state.report_text, card))
        with trace:
            trace_tab(card)


def report_screen():
    report = adapter.normalize_report(state.report)
    if state.example:
        st.info("Учебный прогон: локальная модель, фиксированный корпус вместо Яндекса")
        st.caption("Ссылки из корпуса могут не открыться или не содержать цитату.")
    reading_guide()
    st.subheader(adapter.report_label(report))
    with st.expander("Параметры запуска"):
        publication = state.params.get("published_at", state.published_at)
        st.text(f"Дата публикации: {publication or 'не указана'}\n"
                f"Время проверки: {adapter.check_time(report.get('as_of'))}\n"
                f"Максимум раундов: {report.get('max_rounds', '—')}\n"
                f"Настроенные ветки: {', '.join(report.get('search_branches', [])) or '—'}\n"
                f"Хосты: {', '.join(state.params.get('hosts', [])) or '—'}\n"
                f"Вызовов модели: {state.params.get('model_calls', '—')}\nTelegram не использовался.")
    filename = state.example or state.params.get("run_id", "report")
    st.download_button("Скачать JSON", json.dumps(state.report, ensure_ascii=False, indent=2),
                       file_name=f"{filename}.json", mime="application/json", on_click="ignore")
    if state.error:
        st.error(state.error)
    if not state.example and report.get("status") != "completed":
        disabled = key_notice()
        current, _ = runtime.checks()
        shared_checks(current, None)
        st.button("Повторить", key=f"retry_{state.report_number}", on_click=start, args=(True,), disabled=disabled or current is not None)
    st.button("Изменить текст", on_click=edit)
    for number, card in enumerate(report["cards"]):
        try:
            render_card(card, number)
        except Exception as exc:
            runtime.log_event(runtime.log_directory(), filename, card_index=number, error_code=type(exc).__name__)
            st.error("Карточку не удалось показать")


def main():
    st.set_page_config(page_title="Сверка", layout="centered")
    load_dotenv(Path(".env"))
    runtime.log_directory()
    st.html('<style>[data-testid="stStatusWidget"]{display:none}</style>')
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
