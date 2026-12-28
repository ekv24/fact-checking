"""Regression checks for the published Golden v2 snapshot, without network access."""
import csv
import json
import unittest

from evals.golden.offline import baseline, evaluate
from golden.io import load_tasks
from golden.release import DATA


def read_csv(name):
    with (DATA / 'review' / name).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


class GoldenReleaseTests(unittest.TestCase):
    def test_split_and_live_subset(self):
        tasks = load_tasks(DATA / 'tasks.jsonl')
        live = load_tasks(DATA / 'live.jsonl')
        index = {t.id: t for t in tasks}
        self.assertEqual((len(tasks), len(index), len(live), len({t.id for t in live})),
                         (300, 300, 255, 255))
        self.assertEqual(sum(len(t.claims) for t in tasks), 305)
        self.assertTrue(all(index[t.id] == t for t in live))
        dev = {t.event_group for t in tasks if t.split == 'dev'}
        test = {t.event_group for t in tasks if t.split == 'test'}
        self.assertTrue(dev.isdisjoint(test))
        self.assertEqual(len(dev | test), 168)

    def test_frozen_web_baseline(self):
        actual = baseline(load_tasks(DATA / 'live.jsonl'))
        expected = json.loads((DATA / 'review' / 'fact-checking-baseline-live-test.json')
                              .read_text(encoding='utf-8'))
        self.assertEqual(actual['test_tasks'], expected.pop('tasks'))
        self.assertEqual(actual['baseline_prediction'], expected.pop('baseline'))
        self.assertEqual(actual['baseline_test'], expected)

    def test_full_baseline_and_archive(self):
        self.assertEqual(evaluate(), json.loads((DATA / 'offline_metrics.json').read_text(encoding='utf-8')))

    def test_review_alignment(self):
        sample = read_csv('fact-checking-review-62.csv')
        checks = read_csv('ai-review-62.csv')
        blind = read_csv('blind-review-62.csv')
        self.assertEqual(len({(r['id'], r['span_start']) for r in sample}), 62)
        self.assertEqual(sum(r['label'] == 'insufficient_data' for r in sample), 6)
        claims = {(t.id, c.span[0]): (t.text, c.quote, c.label or c.kind)
                  for t in load_tasks(DATA / 'tasks.jsonl') for c in t.claims}
        for i, (s, c, b) in enumerate(zip(sample, checks, blind, strict=True), 1):
            self.assertEqual((s['id'], s['span_start']), (c['id'], c['span_start']))
            self.assertEqual(claims[s['id'], int(s['span_start'])],
                             (b['text'], b['claim'], c['model_label']))
            self.assertEqual(c['claim'], b['claim'])
            self.assertTrue(c['rationale'].strip())
            self.assertEqual(b['row'], str(i))
            self.assertFalse(any(b[k] for k in ('reviewer', 'reviewed_on', 'independent_label', 'reason')))
