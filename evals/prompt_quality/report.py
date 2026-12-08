import argparse
from html import escape
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from .benchmark import CASES, ROOT
from .run import HERE,OUT,save
from .summarize import collect

REPORT=ROOT/"reports/prompt-eval"
LABELS={"task_accuracy":"Все вердикты задания", "grounded_task_accuracy":"Задание с эталонной цитатой",
        "verdict_with_routing":"Верная метка на тезис","routing":"Выделение и тип тезиса","plan_hit_r1":"План · найден релевантный документ в R1",
        "retrieval_hit":"Релевантный URL найден за все раунды","read_hit":"Релевантный документ прочитан",
        "critic_precision":"Критик · precision keep","critic_recall":"Критик · recall keep","critic_f1":"Критик · F1",
        "gold_quote_recall":"Цитата на определённый тезис","evidence_precision":"Precision решающих цитат",
        "false_decisive":"Ошибочные определённые выводы","extra_cards":"Лишние карточки","incomplete":"Технически незавершённые задания"}


def stat(value):
    if not isinstance(value,dict):return str(value)
    if value["value"] is None:return "-"
    return f'{value["n"]}/{value["d"]} ({value["value"]:.0%})'


def table(headers,rows):
    return "<table><thead><tr>"+''.join(f"<th>{escape(str(v))}</th>" for v in headers)+"</tr></thead><tbody>"+''.join(
        "<tr>"+''.join(f"<td>{escape(str(v))}</td>" for v in row)+"</tr>" for row in rows)+"</tbody></table>"


def case_trace(path):
    log = json.loads(path.read_bytes())
    chunks = [f'<details class="trace"><summary>{escape(log["version"])} · ход проверки</summary>']
    for card in log["output"]["cards"]:
        chunks.append(f'<p><b>{escape(card["kind"])}</b> · {escape(card["text"])}</p>')
        for step in card["trace"]:
            queries = [q["q"] for q in step["plan"]["yandex"]]
            chunks.append(f'<p>Раунд {step["round"]}</p><ul>' +
                          "".join(f"<li>{escape(q)}</li>" for q in queries) + "</ul>")
            decisions = step.get("critic", [])
            if decisions:
                chunks.append(table(["Документ", "Решение критика", "Основание"],
                                    [(d["candidate_id"], d["decision"], d["reason"]) for d in decisions]))
        for proof in card["evidence"]:
            chunks.append("<blockquote>" + escape(proof["quote"]) + "<footer>" +
                          escape(proof["stance"] + " · " + proof["url"]) + "</footer></blockquote>")
        if card.get("gap"):
            chunks.append("<p>Основание остановки · " + escape(card["gap"]) + "</p>")
    return "".join(chunks) + "</details>"


def main(chosen):
    summary=collect()
    decision = json.loads((REPORT/"selection.json").read_bytes())
    if chosen != decision["selected"]:
        raise ValueError("Selected version must match the frozen dev decision.")
    save(REPORT/"metrics.json",summary)
    chunks=['<h1>Проверка новостных тезисов</h1>',
            '<p>18 заданий, 20 тезисов. Сравнение промптов на Qwen3.8-27B, локальная квантизация UD-Q3_K_XL. '
            'Для каждого разбиения используются одинаковые страницы. Оплаченных вызовов к Яндексу и NeuralDeep в основном эксперименте - 0.</p>',
            '<p><a href="results.md">Выводы и разбор ошибок</a> · <a href="protocol.md">Критерии оценки</a> · <a href="ground-truth.json">Эталонные ответы</a> · '
            '<a href="metrics.json">Все метрики в JSON</a> · <a href="experiments.zip">Журналы экспериментов и код</a></p>']
    if "holdout" in summary[chosen]:
        before = summary["baseline"]["holdout"]["summary"]["grounded_task_accuracy"]
        after = summary[chosen]["holdout"]["summary"]["grounded_task_accuracy"]
        chunks += [f'<section class="result"><b>Контрольная выборка · {escape(chosen)}</b><p>Полностью верные задания с доказательством: <strong>{stat(before)} → {stat(after)}</strong>.</p><p>Выбор по dev зафиксирован до контрольного прогона. sgr1 меняет инструкции всех четырёх этапов, sgr2 - только извлечение доказательств.</p></section>']
    for split,name in [("dev","Настройка"),("holdout","Контроль на других событиях")]:
        versions=[v for v in summary if split in summary[v]]
        if not versions:continue
        chunks += [f"<h2>{name}</h2>",table(["Метрика",*versions],
            [[label,*[stat(summary[v][split]["summary"][key]) for v in versions]] for key,label in LABELS.items()])]
        for case in (c for c in CASES if c["split"]==split):
            rows=[]
            for v in versions:
                data=next((x for x in summary[v][split]["cases"] if x["id"]==case["id"]),None)
                if data:
                    rows.extend([[v,u["id"],u["expected"],u["predicted"],u["gold_quote"],u["queries"]] for u in data["units"]])
            traces = [OUT/"runs"/v/split/f'{case["id"]}.json' for v in versions]
            chunks.append(f'<details><summary>{case["id"]} · {escape(case["text"])}</summary>'+
                          table(["Версия","Тезис","Эталон","Ответ","Зачтена цитата","Запросы"],rows) +
                          "".join(case_trace(p) for p in traces if p.exists()) + '</details>')
    isolated=[]
    for f in sorted((OUT/"isolated").glob("*/*.json")):
        d=json.loads(f.read_bytes())
        isolated.append([d["version"],d["case"],d["expected"],"верно" if d["ok"] else "ошибка",d["invalid"]])
    if isolated:
        chunks+=["<h2>Извлечение при заданных источниках</h2><p>Одинаковые тезис и документы подаются сразу на EvidenceBatch.</p>",
                 table(["Версия","Кейс","Ожидание","Результат","Ошибки цитирования"],isolated)]
    archive=[]
    for f in sorted((OUT/"archive").glob("*.json")):
        d=json.loads(f.read_bytes()); c=next(iter(d["output"]["cards"]),{})
        archive.append([d["version"],d["output"]["status"],c.get("verdict"),len(c.get("evidence",[])),len(c.get("trace",[]))])
    if archive:
        chunks+=["<h2>Архив живого поиска</h2><p>Один реальный случай о ключевой ставке. Запросы Яндекса зафиксированы, страницы взяты из локальных снимков.</p>",
                 "<p>Исходная версия дождалась сообщения на cbr.ru. sgr1 ошибочно засчитал цитирование заявления ЦБ на сайте РИА как прямое свидетельство. Обе версии вернули правильный вердикт.</p>",
                 table(["Версия","Статус","Вердикт","Цитаты","Раунды"],archive)]
    live = [json.loads(f.read_bytes()) for f in sorted((OUT/"live").glob("*.json"))]
    if live:
        chunks += ["<h2>Проверка поиска в Яндексе</h2><p>Первый запрос с оператором site: для каждого варианта. Проверена первая пятёрка и чтение до двух страниц. Критерий совпадения - URL размеченного первоисточника.</p>",
                   table(["Кейс","Версия","Запрос","Статус","Эталон в топ-5","Эталон прочитан"],
                         [[d["case"],d["version"],d["query"],d["status"],
                           *([d.get("target_in_top5"), d.get("target_read")] if d["status"] in {"ok","empty","filtered"} else ["нет выдачи","-"])] for d in live])]
    css="body{font:16px/1.5 'Segoe UI',sans-serif;color:#19332f;background:#f7f9f6;max-width:1060px;margin:auto;padding:32px}h1,h2{font-family:Georgia,serif}h1{font-size:42px}a{color:#006e63}table{border-collapse:collapse;width:100%;margin:1em 0;background:white}td,th{border-bottom:1px solid #d5ded8;padding:8px;text-align:left}details{padding:9px 0;border-bottom:1px solid #d5ded8}summary{cursor:pointer}h2{margin-top:2em}"
    css += ".result{background:#e2eee8;border-left:5px solid #177359;padding:18px 24px;margin:2em 0}.result strong{font-size:1.3em}blockquote{margin:1em 0;padding:1em;background:#edf3ef}footer{font-size:.85em;color:#43554e;overflow-wrap:anywhere}.trace{margin-left:1em}td{overflow-wrap:anywhere}table{table-layout:auto}@media(max-width:650px){body{padding:14px}td,th{font-size:13px;padding:4px}table{display:block;overflow-x:auto}}"
    (REPORT/"index.html").write_text('<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Оценка промптов</title><style>'+css+'</style><main>'+''.join(chunks)+'</main></html>',encoding="utf-8")
    with ZipFile(REPORT/"experiments.zip","w",ZIP_DEFLATED) as z:
        original=OUT/"production_snapshot"
        for f in original.rglob("*"):
            if f.is_file(): z.write(f,f.relative_to(original))
        for f in sorted((ROOT/"fact_agent").glob("*.py")):
            z.write(f,"selected_agent/fact_agent/"+f.name)
        for folder in ["runs","isolated","archive","live"]:
            for f in sorted((OUT/folder).rglob("*.json")):z.write(f,f.relative_to(OUT))
        for f in sorted(HERE.glob("*")):
            if f.suffix in {".json",".py",".md"}:z.write(f,"evals/prompt_quality/"+f.name)
        for name in ["protocol.md","ground-truth.json","metrics.json","results.md","selection.json"]:
            z.write(REPORT/name,name)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("selected")
    main(p.parse_args().selected)
