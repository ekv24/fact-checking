import json
from pathlib import Path
import tempfile
import unittest

from evals.round_budget import analyze, replay


URL = "https://example.org/page"
EVIDENCE = dict(candidate_id=URL, stance="supports", quote="XYZ", span=[101, 104],
                direct=True, covers_conditions=True, url=URL)
QUERY = dict(operation="search", branch="yandex", status="ok", cache="miss",
             matched=[URL], hits=[{"url": URL}])
READ = dict(operation="read", branch="yandex", status="ok", candidate_id=URL, url=URL,
            excerpt_text=".XYZ.", excerpt={"excerpt_span": [100, 105]})
ERROR = dict(operation="read", branch="yandex", status="read_error", url=URL)
KEEP = dict(candidate_id=URL, decision="keep")
NEI = "insufficient_data"


def block(n, *steps, critic=()):
    return dict(round=n, steps=steps, critic=critic)


def card(*blocks, verdict="supports", evidence=(EVIDENCE,)):
    return dict(kind="fact", quote="XYZ", span=[0, 3], trace=blocks, evidence=evidence,
                status="completed" if verdict else "incomplete", verdict=verdict)


class BudgetTests(unittest.TestCase):
    def test_same_url_another_window_and_ambiguous_round(self):
        old = dict(READ, excerpt={"excerpt_span": [50, 55]})
        first = block(1, QUERY, old, critic=[KEEP])
        second = block(2, QUERY, READ, critic=[KEEP])
        self.assertEqual(replay(card(first, second)), [NEI, "supports", "supports"])
        with self.assertRaisesRegex(ValueError, "2 rounds"):
            replay(card(block(1, QUERY, READ, critic=[KEEP]), second))
        with self.assertRaisesRegex(ValueError, "0 rounds"):
            replay(card(first))

    def test_read_failures_use_earlier_context_and_retry_when_nothing_read(self):
        denied = block(1, QUERY, ERROR)
        success = block(2, QUERY, READ, critic=[KEEP])
        self.assertEqual(replay(card(denied, success)), [None, "supports", "supports"])
        empty = block(2, dict(QUERY, status="empty"))
        self.assertEqual(replay(card(denied, empty, verdict=None, evidence=[])), [None] * 3)
        context = block(1, QUERY, READ, critic=[KEEP])
        self.assertEqual(replay(card(context, block(2, QUERY, ERROR), verdict=NEI,
                                     evidence=[dict(EVIDENCE, stance="context")])), [NEI] * 3)

    def test_technical_issue_and_full_replay_guard(self):
        no_critic = block(1, QUERY, READ)
        self.assertEqual(replay(card(no_critic, verdict=None, evidence=[])), [None] * 3)
        rate_limited = block(1, dict(QUERY, status="http_429"), READ, critic=[KEEP])
        self.assertEqual(replay(card(rate_limited, verdict=None)), [None] * 3)
        with self.assertRaisesRegex(ValueError, "Full replay"):
            replay(card(block(1, QUERY, READ, critic=[KEEP]), verdict=NEI))

    def test_meter_prefix_includes_cache_hits_but_charges_only_posts(self):
        example = card(block(1, QUERY, ERROR), block(2, dict(QUERY, cache="hit"), READ, critic=[KEEP]))
        inputs = [dict(id="demo", text="XYZ", event_group="event",
                       claims=[dict(kind="fact", span=[0, 3], evidence=[EVIDENCE], label="supports")])]
        stages = ("Extraction", "WebQueryPlan", "yandex", "WebQueryPlan", "Critique", "EvidenceBatch")
        calls = [dict(task_id="demo", api="yandex") if s == "yandex" else
                 dict(task_id="demo", api="llm", stage=s, rub=.1) for s in stages]
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for name, obj in (("calls", calls), ("demo", {"cards": [example]}),
                              ("manifest", dict(ids=["demo"], max_rounds=3))):
                (root / f"{name}.json").write_text(json.dumps(obj))
            metrics = analyze(inputs, root, search_rub=.5)
            first, second, _ = metrics["rounds"]
            self.assertEqual(first["cumulative"]["total_rub"], .7)
            self.assertEqual(second["cumulative"]["total_rub"], 1.)
            self.assertEqual(second["cumulative"]["queries"], 2)
            self.assertEqual(second["cumulative"]["posts"], 1)
            self.assertEqual(second["gained"], 1)
            self.assertEqual(second["new_gold_reads"], 1)
            self.assertEqual([q["new_gold_hits"] for q in metrics["queries"]], [1, 0])
