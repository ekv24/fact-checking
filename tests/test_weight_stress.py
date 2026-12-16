from copy import deepcopy
import unittest

from evals.source_weights import NO, UNKNOWN, YES
from evals.weight_stress import copy_first, majority, stress, tail_stats


class WeightStressTests(unittest.TestCase):
    def test_vote_order_missing_and_ties(self):
        self.assertEqual(copy_first({}), {})
        self.assertEqual(copy_first({"b": NO, "a": YES}), {"b": NO, "a": NO})
        self.assertEqual(majority({}), UNKNOWN)
        self.assertEqual(majority({"a": YES, "b": NO}), UNKNOWN)
        self.assertEqual(majority({"a": YES, "b": YES, "c": NO}), YES)

    def test_signed_gap_in_percentage_points(self):
        tails = tail_stats([(0.999, NO), (0.001, NO)])
        self.assertEqual(tails["error"]["rate"], 0.5)
        self.assertEqual(tails["overconfidence_pp"], 49.9)
        self.assertIsNone(tail_stats([])["overconfidence_pp"])

    def test_fixed_model_and_false_unanimity(self):
        model = dict(usable=True, limits={"min_known_votes": 2, "lower": 0.2, "upper": 0.8},
                     eligible_sources=["a", "b", "c"], diagnostic={"smoothing_1_1": {
                         "prevalence": 0.5, "matrix": {s: [0.95, 0.05] for s in "abc"}}})
        row = dict(event_group="held-out", label=NO, votes={"a": YES, "b": NO, "c": NO},
                   ds_with_equal_fallback=NO, equal_gt80=UNKNOWN)
        data = {"synthetic": True, "model": model, "dev": {"predictions": [{"event_group": "train"}]},
                "test": {"predictions": [row]}}
        original = deepcopy(data)
        result = stress(data)
        self.assertEqual(data, original)
        self.assertEqual(result["original"]["rules"]["majority"]["accuracy"]["n"], 1)
        self.assertEqual(result["original"]["em_extremes"]["combined"]["n"], 0)
        self.assertEqual(result["hidden_copying"]["changed_votes"], 2)
        self.assertEqual(result["hidden_copying"]["em_extremes"]["combined"]["error"]["n"], 1)
        for rule in result["hidden_copying"]["rules"].values():
            self.assertEqual(rule["false_decisive"], 1)
        with self.assertRaises(ValueError):
            stress(dict(data, synthetic=False))
        with self.assertRaises(ValueError):
            stress(dict(data, dev=data["test"]))
