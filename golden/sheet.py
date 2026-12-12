"""Таблица разметки: выгрузка черновика в CSV и сборка заданий из заполненной таблицы.

Одна строка — один тезис. Несколько доказательств пишутся через « || » в одинаковом порядке
в evidence_url, evidence_quote и evidence_stance.
"""
import csv
from hashlib import sha1

from pydantic import ValidationError

from .schema import Annotation, Evidence, GoldClaim, Source, Task

COLUMNS = ["task_id", "event_group", "published_at", "source_url", "claim_no", "quote", "kind", "label",
           "evidence_url", "evidence_quote", "evidence_stance", "origin", "labeled_by", "checked_by", "note"]
SEP = " || "
TEST_SHARE = 3  # из 10 корзин хеша event_group


def split_for(event_group):
    """Детерминированное разбиение по событию: одно событие не попадает в dev и test одновременно."""
    return "test" if int(sha1(event_group.encode()).hexdigest(), 16) % 10 < TEST_SHARE else "dev"


def draft_rows(news, claims):
    """claims — тезисы из LLM (quote, kind). Метку, событие и доказательства заполняет разметчик."""
    return [{"task_id": news["id"], "event_group": "", "published_at": news.get("published_at") or "",
             "source_url": news["url"], "claim_no": number, "quote": claim["quote"], "kind": claim["kind"],
             "label": "", "evidence_url": "", "evidence_quote": "", "evidence_stance": "", "origin": "natural",
             "labeled_by": "", "checked_by": "", "note": ""} for number, claim in enumerate(claims, 1)]


def write_sheet(path, rows):
    with open(path, "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def read_sheet(path):
    with open(path, encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def parts(value):
    return [v.strip() for v in value.split(SEP.strip())] if value.strip() else []


def build_claim(row, text, cursor):
    start = text.find(row["quote"], cursor)
    if start < 0:
        start = text.find(row["quote"])
    if start < 0:
        raise ValueError("quote не найден в тексте новости дословно")
    label = row["label"].strip() or None
    urls, quotes, stances = parts(row["evidence_url"]), parts(row["evidence_quote"]), parts(row["evidence_stance"])
    if not len(urls) == len(quotes) == len(stances):
        raise ValueError("разное число url, цитат и позиций в доказательствах")
    evidence = [Evidence(url=u, quote=q, stance=s) for u, q, s in zip(urls, quotes, stances)]
    claim = GoldClaim(quote=row["quote"], span=(start, start + len(row["quote"])), kind=row["kind"],
                      label=label, origin=row["origin"] or "natural", evidence=evidence, note=row["note"] or None)
    return claim, start + len(row["quote"])


def build_tasks(rows, news_by_id):
    """Собирает размеченные задания. Новость попадает в набор, только если размечены все её тезисы."""
    grouped = {}
    for number, row in enumerate(rows, 2):
        grouped.setdefault(row["task_id"], []).append((number, row))
    tasks, problems = [], []
    for task_id, items in grouped.items():
        news = news_by_id.get(task_id)
        if news is None:
            problems.append(f"строка {items[0][0]}: нет сырой новости {task_id}")
            continue
        items = [(n, r) for n, r in items if r["label"].strip().lower() != "skip"]
        first = items[0][1] if items else {}
        if not items or any(r["kind"] == "fact" and not r["label"].strip() for _, r in items) \
                or not first["event_group"].strip():
            continue  # ещё не размечено
        claims, cursor = [], 0
        try:
            for number, row in items:
                try:
                    claim, cursor = build_claim(row, news["text"], cursor)
                except (ValueError, ValidationError) as exc:
                    raise ValueError(f"строка {number}: {exc}") from exc
                claims.append(claim)
            reviews = []
            for _, row in items:
                reviewers = parts(row["checked_by"].replace(",", SEP))
                author = (row["labeled_by"] or first["labeled_by"]).strip().casefold()
                reviews.append({name for name in reviewers if name and name.casefold() != author})
            checked = sorted(set.union(*reviews)) if all(reviews) else []
            group = first["event_group"].strip()
            tasks.append(Task(
                id=task_id.lower(), split=split_for(group), event_group=group, text=news["text"],
                published_at=first["published_at"] or news.get("published_at"),
                source=Source(kind=news["kind"], url=news["url"], outlet=news.get("outlet")), claims=claims,
                annotation=Annotation(status="checked" if checked else "labeled",
                                      labeled_by=first["labeled_by"] or None, checked_by=checked)))
        except (ValueError, ValidationError) as exc:
            problems.append(f"{task_id}: {exc}")
    return tasks, problems
