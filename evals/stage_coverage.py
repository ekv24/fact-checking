"""Аудит разметки Golden v2 без запуска агента, внешних запросов и ключей.

python -m evals.stage_coverage --ref origin/review/golden-eval-v2-artifacts
python -m evals.stage_coverage --data-dir data/golden/v2 --json
"""
import argparse
from collections import Counter
import csv
import io
import json
from pathlib import Path
import subprocess
from urllib.parse import urlsplit


ROOT = Path(__file__).resolve().parents[1]
DATA = Path("data/golden/v2")
REVIEW = "review/fact-checking-review-62.csv"


def read_file(path: Path, ref: str | None) -> str:
    if not ref:
        return path.read_text(encoding="utf-8-sig")
    result = subprocess.run(
        ["git", "-C", str(ROOT), "cat-file", "blob", "--", f"{ref}:{path.as_posix()}"],
        capture_output=True,
    )
    if result.returncode:
        raise FileNotFoundError(f"{ref}:{path}")
    return result.stdout.decode("utf-8-sig")


def summarize(tasks, scopes, sources):
    claims = [c for t in tasks for c in t["claims"]]
    facts = [c for c in claims if c["kind"] == "fact"]
    evidence = [e for c in facts for e in c["evidence"]]
    urls = [e["url"] for e in evidence]
    full_posts = [t for t in tasks if scopes[t["id"]] == "full_post"]
    return {
        "tasks": len(tasks),
        "event_groups": len({t["event_group"] for t in tasks}),
        "scope": Counter(scopes[t["id"]] for t in tasks),
        "claims": len(claims),
        "kinds": Counter(c["kind"] for c in claims),
        "verdicts": Counter(c["label"] for c in facts),
        "natural_fact_verdicts": Counter(c["label"] for c in facts if c["origin"] == "natural"),
        "multi_claim_tasks": sum(len(t["claims"]) > 1 for t in tasks),
        "mixed_kind_tasks": sum(len({c["kind"] for c in t["claims"]}) > 1 for t in tasks),
        "full_post_tasks": len(full_posts),
        "full_post_kinds": Counter(c["kind"] for t in full_posts for c in t["claims"]),
        "whole_input_claims": sum(c["quote"] == t["text"] for t in tasks for c in t["claims"]),
        "facts_with_evidence": sum(bool(c["evidence"]) for c in facts),
        "facts_with_multiple_urls": sum(len({e["url"] for e in c["evidence"]}) > 1 for c in facts),
        "references": len(evidence),
        "distinct_urls": len(set(urls)),
        "domains": Counter(urlsplit(url).hostname.removeprefix("www.") for url in urls),
        "reference_retrieval": Counter(sources[url]["retrieval"] for url in urls),
        "input_url_is_evidence": sum(e["url"] == t["source"]["url"] for t in tasks
                                     for c in t["claims"] for e in c["evidence"]),
        "quotes_in_saved_excerpts": sum(e["quote"] in sources[e["url"]]["excerpts"] for e in evidence),
        "checked_tasks": sum(t["annotation"]["status"] == "checked" and bool(t["annotation"]["checked_by"])
                             for t in tasks),
    }


def audit(data_dir=DATA, ref=None):
    # Pin a single commit for the entire report. Nothing is checked out.
    if ref:
        ref = subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "--verify", "--end-of-options", ref + "^{commit}"],
            text=True,
        ).strip()

    def rows(name):
        return [json.loads(line) for line in read_file(data_dir / name, ref).splitlines() if line.strip()]

    tasks, live = rows("tasks.jsonl"), rows("live.jsonl")
    scopes = {r["id"]: r["provenance"]["scope"] for r in rows("annotations.jsonl")}
    sources = {r["url"]: r for r in rows("sources.jsonl")}
    by_id = {t["id"]: t for t in tasks}
    if len(by_id) != len(tasks) or len({t["id"] for t in live}) != len(live):
        raise ValueError("Повторяющийся ID задания")
    if any(by_id.get(t["id"]) != t for t in live):
        raise ValueError("live.jsonl не совпадает с соответствующими строками tasks.jsonl")
    for t in tasks:
        for c in t["claims"]:
            start, end = c["span"]
            if not (0 <= start < end <= len(t["text"]) and t["text"][start:end] == c["quote"]):
                raise ValueError(f"Некорректные границы тезиса в задании {t['id']}")

    review_file = REVIEW
    try:
        raw = read_file(data_dir / review_file, ref)
    except FileNotFoundError:
        # PR #6 only contains the earlier, smaller template.
        review_file = "review_60.template.csv"
        raw = read_file(data_dir / review_file, ref)
    review = list(csv.DictReader(io.StringIO(raw)))
    keys = {(t["id"], c["span"][0], c["quote"]) for t in tasks for c in t["claims"]}
    selected = {(r["id"], int(r["span_start"]), r["quote"]) for r in review}
    if len(selected) != len(review) or not selected <= keys:
        raise ValueError("Повторяющиеся или неизвестные тезисы в таблице ревью")
    report = {
        "commit": ref,
        "review": {
            "file": review_file,
            "rows": len(review),
            "kinds": Counter(r["kind"] for r in review),
            "verdicts": Counter(r["label"] for r in review if r["kind"] == "fact"),
            "decisions_with_reviewer_and_date": sum(
                all(r[k].strip() for k in ("reviewer", "reviewed_on", "decision")) for r in review
            ),
        },
        "source_urls": len(sources),
        "link_check": Counter(r["outcome"] for r in rows("link_check.jsonl")),
    }
    for name, dataset in [("tasks", tasks), ("live", live)]:
        report[name] = {
            split: summarize([t for t in dataset if split == "all" or t["split"] == split], scopes, sources)
            for split in ("all", "dev", "test")
        }
    return report


def format_report(report):
    lines = ["Golden v2. Покрытие разметки до запуска агента", "",
             "| Набор | Задания | Тезисы | Факты | Мнения | Непроверяемые | За | Против | Мало данных "
             "| Полные посты | Несколько тезисов | Разные типы | Тезис = вход | Ссылки | Уникальные URL |",
             "|---|" + "---:|" * 14]
    for name in ("tasks", "live"):
        for split, s in report[name].items():
            k, v = s["kinds"], s["verdicts"]
            cells = [f"{name} {split}", s["tasks"], s["claims"], k["fact"], k["opinion"], k["unverifiable"],
                     v["supports"], v["refutes"], v["insufficient_data"], s["full_post_tasks"],
                     s["multi_claim_tasks"], s["mixed_kind_tasks"], s["whole_input_claims"],
                     s["references"], s["distinct_urls"]]
            lines.append("| " + " | ".join(map(str, cells)) + " |")
    a, r = report["tasks"]["all"], report["review"]
    lines += ["", f"Таблица {r['file']} содержит {r['rows']} из {a['claims']} тезисов. "
              f"Решений с именем проверяющего и датой — {r['decisions_with_reviewer_and_date']}.",
              f"Заданий со статусом checked и указанным проверяющим — {a['checked_tasks']}.",
              "Разметка в полных постах — " + ", ".join(f"{k} ({v})" for k, v in a["full_post_kinds"].items()),
              "Вердикты по естественным фактам — "
              + ", ".join(f"{k} ({v})" for k, v in a["natural_fact_verdicts"].items()),
              f"Тезисов с несколькими эталонными URL — {a['facts_with_multiple_urls']}.",
              f"В реестре выдержок есть {a['quotes_in_saved_excerpts']} из {a['references']} цитат.",
              "Проверка URL при сборе — " + ", ".join(f"{k} ({v})" for k, v in report["link_check"].items()),
              "На каждый домен считаются вхождения ссылок в доказательства, www объединён с основным доменом."]
    for name, split in [("tasks", "all"), ("live", "all"), ("live", "test")]:
        domains = report[name][split]["domains"]
        lines.append(f"- {name} {split} — " + ", ".join(f"{h} ({n})" for h, n in domains.most_common()))
    lines += ["", "Границы, типы и вердикты можно сравнивать с разметкой. Совпадение URL показывает, "
              "найден ли известный источник. Для оценки полноты поиска и критика нужна разметка кандидатов "
              "по каждому запросу. Для проверки HTML-парсера нужны снимки страниц и позиции цитат. "
              "Статусы link_check относятся к сбору данных."]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--data-dir", type=Path, default=DATA, help="Каталог с файлами Golden v2")
    source.add_argument("--ref", help="Локальная ссылка Git на коммит с data/golden/v2")
    parser.add_argument("--json", action="store_true", help="Вывести подробные счётчики JSON")
    args = parser.parse_args()
    try:
        report = audit(args.data_dir, args.ref)
    except (OSError, KeyError, ValueError, subprocess.CalledProcessError) as error:
        parser.error(str(error))
    print(json.dumps(report, ensure_ascii=False, indent=2) if args.json else format_report(report))


if __name__ == "__main__":
    main()
