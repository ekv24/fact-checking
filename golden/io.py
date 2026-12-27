import json
from pathlib import Path

from .schema import Task


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            if hasattr(row, "model_dump"):
                row = row.model_dump(mode="json", exclude_none=False)
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_tasks(path):
    return [Task.model_validate(row) for row in read_jsonl(path)]
