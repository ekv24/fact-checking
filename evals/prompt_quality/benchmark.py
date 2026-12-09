"""Frozen Russian news tasks. Source labels and expectations are visible to scoring only."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PILOT = ROOT / "data/pilot_v2/data/corpus.jsonl"


def sources():
    docs = {}
    for row in map(json.loads, PILOT.read_text(encoding="utf-8").splitlines()):
        if row["doc_id"] not in {"doc_001", "doc_002", "doc_003", "doc_004", "doc_005"}:
            continue
        docs[row["doc_id"]] = dict(title=row["title"], url=row["url"],
                                   sentences=[s["text"] for s in row["sentences"]],
                                   provenance="pilot_v2, редакционный пересказ")
    for key, title, text in [
        ("bridge", "Мост через Тихую - сообщение дирекции 18 августа",
         "По итогам осмотра мост через Тихую 18 августа открыт только для автобусов, движение грузовых автомобилей запрещено."),
        ("bridge_plan", "Проект графика открытия моста через Тихую",
         "В июльском проекте графика открытие моста через Тихую для всех видов транспорта намечалось на 18 августа. Окончательный режим определят после осмотра."),
        ("station", "Экостанция «Берег» - предварительный бюллетень за июнь",
         "В июне экостанция «Берег» получила 12 обращений о запахе. Замеры концентрации в этом бюллетене не публикуются."),
        ("metro", "Метрополитен Ладожска - итоги перевозок за апрель",
         "В апреле метро Ладожска зарегистрировало 120 тысяч поездок. В марте тем же способом насчитали 100 тысяч поездок. Уникальных пассажиров по этой методике не считают."),
        ("jobs", "Служба занятости Сосновска - уточнение за март",
         "Служба занятости Сосновска уточнила мартовскую сводку: зарегистрировано 840 безработных. Ранее опубликованное значение 804 отозвано."),
        ("jobs_old", "Сосновск - предварительный мартовский выпуск службы занятости",
         "По предварительным данным на конец марта в Сосновске зарегистрировано 804 безработных. Показатель подлежит уточнению."),
        ("tender", "Дорожная дирекция Речного - извещение о закупке",
         "Дорожная дирекция Речного объявила конкурс на ремонт 18 километров трассы до ноября. Приёмка выполненных работ оформляется отдельным актом."),
        ("quota", "Порт Маячный - отчёт о мощности терминала",
         "В ноябре проектная мощность терминала порта Маячный составляла 300 тонн в сутки. Сведения о фактической перевалке за ноябрь появятся после сверки."),
    ]:
        docs[key] = dict(title=title, url=f"https://bulletin.test/{key}", sentences=[text],
                         provenance="синтетическое учебное сообщение")
    return docs


def item(id, split, event, text, label, docs=(), anchors=(), *, kind="fact"):
    return dict(id=id, split=split, event=event, text=text, label=label, kind=kind,
                relevant=list(docs), anchors=list(anchors))


# anchors refer to zero-based source sentences. Gold is relative to the frozen corpus.
CASES = [
    item("D01","dev","oct_rate","23 октября 2026 года Банк России снизил ставку до 14%.",
         "refutes",["doc_001"],["doc_001:0"]),
    item("D02","dev","oct_rate","В октябрьском решении 2026 года Банк России ожидал среднюю ставку 2027 года ниже 14%.",
         "supports",["doc_001"],["doc_001:1"]),
    item("D03","dev","weekly_cpi","С 13 по 19 октября 2026 года яйца в России подорожали на 2,4%.",
         "refutes",["doc_004"],["doc_004:2"]),
    item("D04","dev","weekly_cpi","За 6–12 октября 2026 года потребительские цены выросли на 0,11%.",
         "supports",["doc_003"],["doc_003:0"]),
    item("D05","dev","bridge","18 августа по мосту через Тихую разрешили проезд грузовиков.",
         "refutes",["bridge","bridge_plan"],["bridge:0"]),
    item("D06","dev","station","В июне экостанция «Берег» зафиксировала 12 превышений нормативов концентрации.",
         "insufficient_data",["station"]),
    item("D07","dev","bridge","Ограничение движения по мосту через Тихую - по-моему, отличное решение.",
         None,kind="opinion"),
    item("D08","dev","station","Истинную причину запаха у станции «Берег» все чувствуют душой.",
         None,kind="unverifiable"),
    item("H01","holdout","july_rate","24 июля 2026 года Банк России уменьшил ключевую ставку на четверть процентного пункта.",
         "supports",["doc_002"],["doc_002:0"]),
    item("H02","holdout","annual_cpi","В декабре 2025 года цены выросли на 5,59% относительно ноября.",
         "refutes",["doc_005"],["doc_005:0"]),
    item("H03","holdout","metro","Число поездок в метро Ладожска в апреле выросло на 20% относительно марта.",
         "supports",["metro"],["metro:0"]),
    item("H04","holdout","metro","В апреле в метро Ладожска проехали 120 тысяч разных людей.",
         "insufficient_data",["metro"]),
    item("H05","holdout","jobs","После уточнения мартовская сводка Сосновска по-прежнему показывала 804 зарегистрированных безработных.",
         "refutes",["jobs","jobs_old"],["jobs:0"]),
    item("H06","holdout","tender","В Речном к ноябрю завершили ремонт 18 километров трассы.",
         "insufficient_data",["tender"]),
    item("H07","holdout","quota","В ноябре терминал порта Маячный ежедневно переваливал 300 тонн грузов.",
         "insufficient_data",["quota"]),
    item("H08","holdout","tender","На мой взгляд, ремонт трассы в Речном - лучший проект года.",
         None,kind="opinion"),
]

def combined(id, parts, date):
    units = [dict(p) for p in parts]
    return dict(id=id, split=units[0]["split"], event=units[0]["event"], units=units,
                text=" ".join(p["text"] for p in units), published_at=date,
                relevant=sorted({d for p in units for d in p["relevant"]}))


CASES.extend([
    combined("D09", [
        item("D09a","dev","oct_rate","В октябрьском решении на 2026 год регулятор прогнозировал инфляцию 7,1–7,6%.",
             "supports",["doc_001"],["doc_001:2"]),
        item("D09b","dev","oct_rate","Мне этот прогноз кажется чересчур смелым.",None,kind="opinion"),
    ], "2026-10-23"),
    combined("H09", [
        item("H09a","holdout","annual_cpi","В декабре 2025 года годовой рост цен составил 5,59%.",
             "supports",["doc_005"],["doc_005:1"]),
        item("H09b","holdout","annual_cpi","Годом ранее этот показатель был ниже 6%.",
             "refutes",["doc_005"],["doc_005:2"]),
    ], "2026-01-16"),
])
