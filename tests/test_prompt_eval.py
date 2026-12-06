import unittest

from evals.prompt_quality.benchmark import CASES, sources
from evals.prompt_quality.score import score


class PromptEvalTests(unittest.TestCase):
    def test_gold_and_splits_consistent(self):
        docs = sources()
        dev = {c["event"] for c in CASES if c["split"]=="dev"}
        test = {c["event"] for c in CASES if c["split"]=="holdout"}
        self.assertFalse(dev & test)
        for case in CASES:
            for unit in case.get("units",[case]):
                for anchor in unit["anchors"]:
                    key, n = anchor.split(":")
                    self.assertIn(key,unit["relevant"])
                    self.assertTrue(docs[key]["sentences"][int(n)])

    def test_missing_and_extra_cards_count_against_task_accuracy(self):
        case=next(c for c in CASES if c["id"]=="H08")
        incomplete={"cards":[],"status":"incomplete"}
        self.assertFalse(score(case,incomplete)["exact_card"])
        card={"status":"completed","kind":"opinion","verdict":None,"span":[0,len(case["text"])],
              "trace":[],"evidence":[]}
        self.assertTrue(score(case,{"cards":[card],"status":"completed"})["exact_card"])
        self.assertFalse(score(case,{"cards":[card,card],"status":"completed"})["exact_card"])
