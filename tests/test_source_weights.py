from collections import Counter
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from evals.source_weights import (
    NO, UNKNOWN, YES, Observation, collect_votes, equal_rule, experiment, fit, graph, predict, synthetic,
)


def evidence(owner="a", **kwargs):
    return dict({"url": f"https://{owner}.example/page", "quote": f"Текст {owner}", "stance": YES,
                 "direct": True, "covers_conditions": True}, **kwargs)


class VoteTests(unittest.TestCase):
    def test_indirect_partial_and_context_are_missing(self):
        items = [evidence(direct=False), evidence(forwarded=True), evidence(covers_conditions=False),
                 evidence(stance="context"), evidence(quote="")]
        counts = Counter()
        self.assertEqual(collect_votes(items, counts), {})
        self.assertEqual(counts["indirect"], 2)
        self.assertEqual(counts["partial_conditions"], 1)
        self.assertEqual(equal_rule({}), UNKNOWN)

    def test_single_publisher_aliases_conflicts_and_repeats(self):
        items = [evidence(url="https://cbr.ru/1"), evidence(url="https://www.cbr.ru/2", quote="Другая статья"),
                 evidence(url="https://t.me/centralbank_russia/7", quote="Пост")]
        self.assertEqual(collect_votes(items), {"cbr.ru": YES})
        items.append(evidence(url="https://cbr.ru/3", quote="Возражение", stance=NO))
        counts = Counter()
        self.assertEqual(collect_votes(items, counts), {})
        self.assertEqual(counts["conflicting_groups"], 1)

    def test_shared_origins_and_identical_quotes_do_not_establish_a_new_source(self):
        items = [evidence("a", origin_group="X"), evidence("b", origin_group="X"),
                 evidence("c", quote="ТЕКСТ  b")]
        votes = collect_votes(items)
        self.assertEqual(len(votes), 1)
        self.assertEqual(equal_rule(votes), YES)
        self.assertIn("no_named_votes", fit([Observation("dev", "event", votes)])["reasons"])
        explicit = [dict(e, observer_id="a.example") for e in items]
        self.assertEqual(collect_votes(explicit), {"a.example": YES})

    def test_strict_threshold_four_of_five_and_five_of_six(self):
        votes = dict.fromkeys("abcd", YES)
        votes["e"] = NO
        self.assertEqual(equal_rule(votes), UNKNOWN)
        votes["f"] = YES
        self.assertEqual(equal_rule(votes), YES)
        self.assertEqual(equal_rule({"g": NO}), NO)


class WeightTests(unittest.TestCase):
    def test_sparse_matrix_runs_diagnostic_but_blocks_decisions(self):
        rows = [Observation("dev", "first", {"a": YES}), Observation("dev", "second", {})]
        model = fit(rows)
        self.assertFalse(model["usable"])
        self.assertEqual(model["fitted_claims"], 1)
        self.assertGreater(model["diagnostic"]["smoothing_3_1"]["max_shift"], 0.15)
        self.assertEqual(predict(model, {"a": YES})["reason"], "model_disabled")
        self.assertEqual(predict(model, {})["verdict"], UNKNOWN)
        self.assertIsNone(fit([])["diagnostic"])

    def test_repeated_event_is_one_graph_overlap(self):
        rows = [Observation("dev", "same", {"a": YES, "b": NO})] * 40
        result = graph(rows, minimum=2)
        self.assertEqual(result["edges"][0]["events"], 1)
        self.assertEqual(result["edges"][0]["claims"], 40)
        self.assertEqual(result["components"], [["a"], ["b"]])
        self.assertFalse(fit(rows)["usable"])

    def test_anchors_and_connectivity_are_required(self):
        rows = [Observation("dev", str(i), dict.fromkeys("abc", YES if i % 2 else NO)) for i in range(50)]
        self.assertIn("insufficient_independent_anchors", fit(rows)["reasons"])
        islands = [Observation("dev", f"{i}_{group}", dict.fromkeys(group, label), label)
                   for i, label in enumerate([YES, NO] * 20) for group in ("abc", "def")]
        self.assertIn("disconnected_overlap_graph", fit(islands)["reasons"])
        with self.assertRaises(ValueError):
            fit([Observation("test", "event", {"a": YES})])

    def test_synthetic_holdout_and_posterior_sensitivity(self):
        result = synthetic()
        model = result["model"]
        self.assertTrue(model["usable"])
        matrix = model["diagnostic"]["smoothing_1_1"]["matrix"]
        for name, (sensitivity, specificity) in result["true_sensitivity_specificity"].items():
            self.assertAlmostEqual(matrix[name][0], sensitivity, delta=0.1)
            self.assertAlmostEqual(1 - matrix[name][1], specificity, delta=0.1)
        rules = result["test"]["rules"]
        self.assertEqual(rules["grouped_20_copies_gt80"], rules["equal_gt80"])
        self.assertGreater(rules["naive_20_copies_gt80"]["changed_from_direct"], 0)
        self.assertGreater(rules["ds_with_equal_fallback"]["bootstrap95"]["accuracy_delta_vs_direct"][0], 0)
        self.assertEqual(predict(model, {"c": NO})["reason"], "too_few_votes")
        self.assertEqual(predict(model, {"c": NO, "new": YES})["reason"], "unknown_or_rare_source")
        self.assertEqual(predict(model, {"c": NO, "d": NO, "a": YES})["verdict"], NO)


class SplitTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def save(self, split, label, event):
        task = {"id": split, "split": split, "event_group": event, "text": "Выросло",
                "claims": [{"kind": "fact", "label": label, "span": [0, 7]}],
                "annotation": {"status": "labeled", "checked_by": []}}
        data = self.root / f"{split}.jsonl"
        data.write_text(json.dumps(task), encoding="utf-8")
        steps = [{"branch": "yandex", "operation": "read", "status": "ok", "url": f"https://{s}.example/1"}
                 for s in ("a", "b")]
        card = {"kind": "fact", "span": [0, 7], "verdict": UNKNOWN, "status": "completed",
                "evidence": [evidence("a"), evidence("b", stance=NO, direct=False)],
                "trace": [{"round": 1, "steps": steps}]}
        (self.root / f"{split}.json").write_text(json.dumps({"cards": [card]}), encoding="utf-8")
        return data

    def test_separate_read_and_vote_graphs_and_no_label_leakage(self):
        dev = self.save("dev", YES, "a")
        test = self.save("test", NO, "b")
        result = experiment(dev, self.root, test, self.root)
        self.assertEqual(result["test"]["web_read_graph"]["sources_per_claim"]["2"]["n"], 1)
        self.assertEqual(result["test"]["coverage"]["1"]["n"], 1)
        self.assertEqual(result["test"]["rules"]["equal_gt80"]["accuracy"]["rate"], 0)
        p = result["test"]["predictions"][0]
        self.assertEqual((p["task_id"], p["claim_no"], p["label"]), ("test", 0, NO))
        self.assertEqual((p["direct_evidence_v1"], p["equal_gt80"]), (UNKNOWN, YES))
        self.assertIsNone(p["ds_with_equal_fallback"])
        self.assertNotIn("ds_with_equal_fallback", result["test"]["rules"])
        self.save("test", YES, "b")
        again = experiment(dev, self.root, test, self.root)
        self.assertEqual(again["model"], result["model"])
        self.assertEqual(again["test"]["rules"]["equal_gt80"]["accuracy"]["rate"], 1)

    def test_dev_only_never_loads_test_and_shared_events_are_rejected(self):
        dev = self.save("dev", YES, "a")
        test = self.save("test", NO, "a")
        with patch("evals.source_weights.fit", side_effect=ValueError("before test")):
            with self.assertRaisesRegex(ValueError, "before test"):
                experiment(dev, self.root, self.root / "no-such-test.jsonl", self.root)
        self.assertNotIn("test", experiment(dev, self.root))
        with self.assertRaisesRegex(ValueError, "пересекаются"):
            experiment(dev, self.root, test, self.root)
