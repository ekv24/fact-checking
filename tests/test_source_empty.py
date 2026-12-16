import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from evals.source_empty import evaluate, predict
from evals.stage_score import score


TEXT = "По данным example.org, назначена встреча."


def targeted(status="empty", **kwargs):
    return dict(branch="yandex", operation="search", query="site:example.org встреча", status=status, **kwargs)


def card(*steps, **kwargs):
    trace = [{"round": i, "steps": [s]} for i, s in enumerate(steps, 1)]
    return {"span": [0, len(TEXT)], "quote": TEXT, "kind": "fact", "status": "completed",
            "verdict": "insufficient_data", "trace": trace, "evidence": [], **kwargs}


def task(key, label):
    return {"id": key, "split": "dev", "event_group": key, "text": TEXT,
            "claims": [{"kind": "fact", "span": [0, len(TEXT)], "label": label, "evidence": []}]}


class EmptyRuleTests(unittest.TestCase):
    def test_multiple_empty_queries_do_not_mutate_card(self):
        source = card(targeted(), targeted(returned=0, matched=[], hits=[]))
        original = copy.deepcopy(source)
        row = predict(source)
        self.assertEqual(source, original)
        self.assertTrue(row["signal"])
        self.assertEqual((row["baseline"], row["counterfactual"]), ("insufficient_data", "refutes"))
        self.assertEqual(row["sources"][0]["attempt_indices"], [0, 1])
        self.assertEqual([x["round"] for x in row["attempts"]], [1, 2])

    def test_failures_hits_and_unrelated_queries_are_not_empty(self):
        host = "https://example.org/a"
        generic = {"branch": "yandex", "operation": "search", "query": "встреча", "status": "empty"}
        cases = [
            card(generic),
            card(targeted(), targeted("http_403")),
            card(targeted(), targeted("filtered", hits=[{"url": "https://another.example/"}])),
            card(targeted(), dict(generic, status="ok", matched=[host])),
            card(targeted(), dict(branch="yandex", operation="read", status="read_error", url=host)),
            card(targeted(), evidence=[{"url": host}]),
            card(targeted(), status="incomplete", verdict=None),
            card(targeted(), kind="opinion", verdict=None),
            card(targeted(), quote="По данным банка назначена встреча."),
            card(targeted(), quote="Другой домен example.org.ru"),
            card(),
        ]
        for case in cases:
            with self.subTest(case=case):
                result = predict(case)
                self.assertFalse(result["signal"])
                self.assertEqual(result["baseline"], result["counterfactual"])

    def test_any_one_source_can_trigger_and_telegram_is_channel_specific(self):
        tg = dict(branch="telegram", channel="city_news", query="встреча", status="empty", matched=[])
        text = "На example.org и в канале @city_news опубликовано сообщение."
        row = predict(card(targeted("ok", matched=["https://example.org/a"]), tg, quote=text))
        self.assertTrue(row["signal"])
        self.assertEqual(row["empty_sources"], ["@city_news"])
        for other in (dict(tg, channel="city_news2"), dict(tg, status="policy_blocked"),
                      dict(tg, skipped_forwards=1), dict(tg, status="ok", matched=["tg:1:2"])):
            self.assertFalse(predict(card(other, quote=text))["signal"])


class ScoreTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def save(self, key, cards):
        data = {"status": "completed", "cards": cards}
        (self.root / f"{key}.json").write_text(json.dumps(data), encoding="utf-8")

    def test_matched_cards_and_loss_accounting_agree_with_stage_score(self):
        tasks = [task("gain", "refutes"), task("loss", "supports"), task("both_wrong", "supports"),
                 task("already", "refutes"), task("interrupted", "supports"),
                 task("missing", "supports"), task("not_run", "refutes")]
        self.save("gain", [card(targeted())])
        self.save("loss", [card(targeted(), verdict="supports")])
        self.save("both_wrong", [card(targeted())])
        self.save("already", [card(targeted(), verdict="refutes")])
        self.save("interrupted", [card(targeted(), verdict=None, status="incomplete")])
        self.save("missing", [])
        result = evaluate(tasks, self.root)
        other = score(tasks, self.root)
        self.assertEqual(result["tasks"]["missing_ids"], ["not_run"])
        self.assertEqual(result["baseline"]["confusion"], other["fact_verdict"]["confusion"])
        self.assertEqual(result["counterfactual"]["accuracy"]["total"], 6)
        signals = result["signals"]
        self.assertEqual(signals["gold_facts"]["n"], 4)
        self.assertEqual(signals["precision_for_refutes"]["rate"], 0.5)
        self.assertEqual(signals["already_refutes"], 1)
        self.assertEqual(signals["changed_facts"]["n"], 3)
        self.assertEqual((signals["improved"], signals["regressed"], signals["wrong_to_wrong"]), (1, 1, 1))
        self.assertEqual(result["named_attempt_status"], {"empty": 5})

    def test_one_card_cannot_credit_two_claims_and_extras_are_separate(self):
        item = task("several", "refutes")
        item["claims"].append(dict(item["claims"][0], kind="opinion", label=None))
        self.save("several", [card(targeted()), card(targeted(), span=None)])
        out = evaluate([item], self.root)
        self.assertEqual([(r["gold_index"], r["card_index"]) for r in out["rows"]],
                         [(0, 0), (1, None), (None, 1)])
        self.assertEqual(out["signals"]["outside_gold_facts"], {"extra": 1})
        self.assertEqual(out["counterfactual"]["accuracy"]["n"], 1)

    def test_no_signals_do_not_give_zero_precision(self):
        self.save("quiet", [card()])
        report = evaluate([task("quiet", "refutes")], self.root)
        self.assertEqual(report["signals"]["gold_facts"]["rate"], 0)
        self.assertIsNone(report["signals"]["precision_for_refutes"]["rate"])
        self.assertEqual(report["baseline"], report["counterfactual"])
