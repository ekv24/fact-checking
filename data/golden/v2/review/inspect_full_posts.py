"""Report extraction for the three full posts in the PR #7 live test.

From the repo root, after running the project's live benchmark:
  python /path/to/inspect_full_posts.py --run-dir .scratch/golden-runs/v2-live-test
No credentials are read by this script.
"""
import argparse
import json
from pathlib import Path

IDS = ("tg_1991", "tg_3982", "tg_401928")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/golden/v2/live.jsonl"))
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    with args.dataset.open(encoding="utf-8-sig") as src:
        tasks = {item["id"]: item for line in src if line.strip()
                 for item in [json.loads(line)] if item["split"] == "test"}
    output = []
    for case_id in IDS:
        task = tasks[case_id]
        gold = task["claims"]
        path = args.run_dir / f"{case_id}.json"
        row = {"id": case_id, "text": task["text"], "gold": [
            {"text": g["quote"], "span": g["span"], "label": g["label"]} for g in gold
        ]}
        if not path.is_file():
            output.append(dict(row, status="no_agent_output"))
            continue
        response = json.loads(path.read_text(encoding="utf-8"))
        all_cards = response.get("cards", [])
        cards = [c for c in all_cards if c.get("span")]
        used = set()
        matches = []
        for g in gold:
            a, b = g["span"]
            overlap, chosen = max(
                ((max(0, min(b, c["span"][1]) - max(a, c["span"][0])), i)
                 for i, c in enumerate(cards) if i not in used),
                default=(0, None))
            if not overlap:
                matches.append({"gold_span": g["span"], "status": "missed"})
                continue
            used.add(chosen)
            card = cards[chosen]
            x, y = card["span"]
            matches.append({"gold_span": g["span"], "agent_span": [x, y],
                            "agent_text": task["text"][x:y],
                            "verdict": card.get("verdict"), "kind": card.get("kind"),
                            "card_status": card.get("status"),
                            "overlap_chars": overlap, "exact_span": [x, y] == g["span"]})
        output.append(dict(row, status="scored", agent_status=response.get("status"),
                           matches=matches,
                           unmatched_cards=[c for i, c in enumerate(cards) if i not in used],
                           cards_without_span=[c for c in all_cards if not c.get("span")]))
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

