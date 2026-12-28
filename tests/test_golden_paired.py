import json
from pathlib import Path
import tempfile
import unittest

from evals.golden.paired import compact, compare
from golden.io import load_tasks
from golden.release import DATA


class PairedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tasks = [t for t in load_tasks(DATA / "live.jsonl") if t.split == "test"]
        cls.task = next(t for t in tasks if len(t.claims) == 2 and
                        all(c.label == "supports" for c in t.claims))

    def test_requires_exact_set_of_tasks(self):
        row = dict(id=self.task.id, before=[], after=[])
        for rows in ([], [row, row], [dict(row, id="unknown")]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                compare([self.task], rows)

    def test_missing_and_incomplete_stay_in_denominator(self):
        a, b = [dict(span=c.span, kind="fact", status="completed", verdict=c.label)
                for c in self.task.claims]
        row = dict(id=self.task.id, before=[a], after=[dict(a, status="incomplete", verdict=None), b])
        metrics = compare([self.task], [row])
        self.assertEqual(metrics["before"]["correct"], 1)
        self.assertEqual(metrics["after"]["accuracy"]["value"], .5)
        self.assertEqual(metrics["after"]["delta_accuracy"]["ci"], [0, 0])
        self.assertEqual((metrics["corrected"], metrics["regressed"]), (1, 1))

    def test_only_completed_facts_may_carry_verdicts(self):
        for kind, status in (("fact", "incomplete"), ("opinion", "completed")):
            card = dict(span=self.task.claims[0].span, kind=kind, status=status, verdict="supports")
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                compare([self.task], [dict(id=self.task.id, before=[card], after=[])])

    def test_bad_quote_has_no_span_and_cannot_earn_credit(self):
        card = dict(span=None, kind="fact", status="incomplete", verdict=None)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / f"{self.task.id}.json"
            path.write_text(json.dumps({"cards": [dict(card, quote="other")]}))
            after = compact(self.task, path.parent)
            self.assertEqual(after, [card])
            row = dict(id=self.task.id, before=[], after=after)
            self.assertEqual(compare([self.task], [row])["after"]["correct"], 0)
            path.write_text(json.dumps({"cards": [dict(card, status="completed")]}))
            with self.assertRaises(ValueError):
                compact(self.task, path.parent)
