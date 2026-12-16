"""Integrity checks for the fixed, fictional Contrast supplement to Golden v2."""
from collections import Counter, defaultdict
from datetime import date
from hashlib import sha1
import json
from pathlib import Path
import unittest
from urllib.parse import urlsplit


DATA = Path(__file__).resolve().parents[1] / "data/golden/v2/contrast"


def load(name):
    return [json.loads(line) for line in (DATA / name).read_text(encoding="utf-8").splitlines()]


class ContrastDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tasks = load("tasks.jsonl")
        cls.sources = load("sources.jsonl")
        cls.by_task = defaultdict(list)
        for doc in cls.sources:
            cls.by_task[doc["task_id"]].append(doc)

    def assert_excerpt(self, text, row):
        left, right = row["span"]
        self.assertTrue(0 <= left < right <= len(text))
        self.assertEqual(text[left:right], row["quote"])

    def test_population_and_event_split(self):
        self.assertEqual(len(self.tasks), 20)
        self.assertEqual(Counter(t["split"] for t in self.tasks), {"dev": 8, "test": 12})
        self.assertEqual(len({t["id"] for t in self.tasks}), 20)
        self.assertEqual(len({t["event_group"] for t in self.tasks}), 20)
        self.assertEqual({t["id"] for t in self.tasks}, set(self.by_task))
        labels = Counter()
        for t in self.tasks:
            with self.subTest(task=t["id"]):
                # Same hash buckets as golden.sheet.split_for at f3ef8b0.
                bucket = int(sha1(t["event_group"].encode()).hexdigest(), 16) % 10
                self.assertEqual(t["split"], "test" if bucket < 3 else "dev")
                self.assertEqual(t["annotation"]["status"], "labeled")
                self.assertEqual(t["annotation"]["labeled_by"], "llm:Codex")
                self.assertEqual(t["annotation"]["checked_by"], [])
                self.assertEqual(t["source"]["kind"], "constructed")
                self.assertIsNone(t["source"]["url"])
                self.assertIn("fact", [c["kind"] for c in t["claims"]])
                self.assertEqual(" ".join(c["quote"] for c in t["claims"]), t["text"])
                for claim in t["claims"]:
                    self.assert_excerpt(t["text"], claim)
                    self.assertEqual(claim["origin"], "constructed")
                    self.assertEqual(claim["kind"] == "fact", claim["label"] is not None)
                    labels[claim["label"] or claim["kind"]] += 1
        self.assertEqual(labels, dict(supports=8, refutes=10, insufficient_data=6, opinion=7, unverifiable=7))

    def test_source_provenance_and_judgment_coverage(self):
        self.assertEqual(len(self.sources), 60)
        self.assertEqual(len({d["url"] for d in self.sources}), 60)
        self.assertEqual(len({d["id"] for d in self.sources}), 60)
        decisions = Counter()
        for task in self.tasks:
            docs = self.by_task[task["id"]]
            self.assertEqual(len(docs), 3)
            self.assertGreaterEqual(len({d["origin_group"] for d in docs}), 2)
            indices = [i for i, c in enumerate(task["claims"]) if c["kind"] == "fact"]
            for doc in docs:
                with self.subTest(doc=doc["id"]):
                    self.assertTrue(doc["synthetic"])
                    self.assertTrue(urlsplit(doc["url"]).hostname.endswith(".example"))
                    self.assertLessEqual(date.fromisoformat(doc["published_at"]), date.fromisoformat(task["published_at"]))
                    self.assertEqual(doc["split"], task["split"])
                    self.assertEqual(doc["event_group"], task["event_group"])
                    self.assertIn(doc["origin_group"], {d["id"] for d in docs})
                    self.assertEqual([j["claim_index"] for j in doc["judgments"]], indices)
                    for j in doc["judgments"]:
                        self.assert_excerpt(doc["text"], j)
                        decisions[j["decision"]] += 1
                        self.assertTrue(j["reason"])
                        self.assertIn(j["stance"], {"supports", "refutes", "context"})
                        self.assertEqual(j["covers_conditions"], j["stance"] != "context")
                        if j["decision"] != "keep":
                            self.assertEqual(j["stance"], "context")
        self.assertEqual(decisions, dict(keep=54, reject=16, uncertain=2))

    def test_verdict_and_evidence_follow_direct_sources(self):
        conflicts = 0
        for t in self.tasks:
            for i, claim in enumerate(t["claims"]):
                with self.subTest(task=t["id"], claim=i):
                    if claim["kind"] != "fact":
                        self.assertEqual(claim["evidence"], [])
                        continue
                    decisive = [(d, j) for d in self.by_task[t["id"]] for j in d["judgments"]
                                if j["claim_index"] == i and j["direct"] and j["covers_conditions"]]
                    positions = {j["stance"] for d, j in decisive}
                    if len(positions) == 1:
                        self.assertEqual(claim["label"], next(iter(positions)))
                        self.assertCountEqual(
                            claim["evidence"],
                            [dict(url=d["url"], publisher=d["publisher"], quote=j["quote"], stance=j["stance"])
                             for d, j in decisive],
                        )
                    else:
                        self.assertEqual(claim["label"], "insufficient_data")
                        self.assertEqual(claim["evidence"], [])
                        if len(positions) == 2:
                            self.assertGreaterEqual(len({d["origin_group"] for d, j in decisive}), 2)
                            conflicts += 1
        self.assertEqual(conflicts, 2)
