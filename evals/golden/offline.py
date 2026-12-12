"""Offline baseline and exact-input replay of a previously recorded agent response."""
import json
from collections import Counter

from evals.golden.score import score_task, summarize
from golden.io import load_tasks
from golden.release import DATA


def evaluate():
    tasks = load_tasks(DATA / "tasks.jsonl")
    counts = Counter(c.label for t in tasks if t.split == "dev" for c in t.claims if c.kind == "fact")
    most_frequent = counts.most_common(1)[0][0]
    rows = []
    extras = 0
    test = [task for task in tasks if task.split == "test"]
    for task in test:
        prediction = {"cards": [{"span": [0, len(task.text)], "kind": "fact", "verdict": most_frequent,
                                 "status": "completed", "evidence": []}]}
        scored, extra = score_task(task, prediction)
        rows.extend(scored)
        extras += extra
    archive = json.loads((DATA / "archive_sample.json").read_text(encoding="utf-8"))
    task = next(t for t in tasks if t.id == "pv2_001")
    if task.text != archive["input_text"] or task.published_at != archive["published_at"]:
        raise ValueError("Archived response was generated for another input.")
    archival, extra = score_task(task, archive["agent_output"])
    return {"test_tasks": len(test), "baseline_prediction": most_frequent, "baseline_test": summarize(rows, extras),
            "archive_replay": {"id": task.id, "model": archive["model"], "metrics": summarize(archival, extra)}}


if __name__ == "__main__":
    print(json.dumps(evaluate(), ensure_ascii=False, indent=2))
