import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import AsyncMock

from evals.contrast import Corpus, load_tasks, replay_card
from evals.contrast_score import compare, read_rows
from fact_agent.contracts import EvidenceBatch, Passage
from fact_agent.pipeline import assess


ROOT = Path(__file__).resolve().parents[1] / "data/golden/v2"


class FixedCorpusTests(unittest.TestCase):
    def test_invalid_or_duplicate_ids_fail_before_dispatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"tasks.jsonl"
            for ids in [[], ["../secret"], ["a", "a"]]:
                path.write_text("\n".join(json.dumps(dict(id=k)) for k in ids))
                with self.assertRaises(ValueError):
                    load_tasks(path)

    def test_supplements_are_disjoint_and_bounded(self):
        items = [t for folder in ("public_claims", "contrast")
                 for t in read_rows(ROOT / folder / "tasks.jsonl")]
        self.assertEqual(len(items), 30)
        self.assertLessEqual(sum(len(t["claims"]) for t in items), 50)
        self.assertEqual(len(set(t["id"] for t in items)), len(items))
        dev = {t["event_group"] for t in items if t["split"] == "dev"}
        self.assertFalse(dev & {t["event_group"] for t in items if t["split"] == "test"})

    def test_public_evidence_has_exact_offsets_and_no_implicit_human_review(self):
        tasks = read_rows(ROOT / "public_claims/tasks.jsonl")
        docs = read_rows(ROOT / "public_claims/sources.jsonl")
        for task in tasks:
            self.assertEqual(task["annotation"]["status"], "labeled")
            self.assertFalse(task["annotation"]["checked_by"])
            claim, = task["claims"]
            self.assertEqual(task["text"][slice(*claim["span"])], claim["quote"])
            subset = [d for d in docs if d["task_id"] == task["id"]]
            self.assertEqual(len({d["publisher"] for d in subset}), 2)
            for doc in subset:
                self.assertEqual(doc["split"], task["split"])
                self.assertFalse(doc["synthetic"])
                j, = doc["judgments"]
                self.assertEqual(j["stance"], claim["label"])
                self.assertEqual(doc["text"][slice(*j["span"])], j["quote"])
                self.assertEqual(doc["url"] in {e["url"] for e in claim["evidence"]}, j["direct"])

    def test_pipeline_sees_no_labels_or_group_ids(self):
        for folder in ("contrast", "public_claims"):
            rows = read_rows(ROOT / folder / "sources.jsonl")
            model_docs = Corpus(rows).docs
            for doc, row in zip(model_docs, rows, strict=True):
                values = doc.model_dump(exclude={"source_id", "id", "url", "published_at", "text"})
                self.assertFalse(set(values) & {"judgments", "task_id", "origin_group", "label", "claim_index"})
                self.assertEqual(doc.text, row["text"])

    def test_changed_extraction_invalidates_paired_comparison(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d/"a").mkdir()
            (d/"b").mkdir()
            for variant, kind in [("a","fact"),("b","opinion")]:
                (d/variant/"id.json").write_text(json.dumps({"cards":[dict(kind=kind,span=[0,5])]}))
            with self.assertRaisesRegex(ValueError,"extractions"):
                compare([dict(id="id",event_group="event",claims=[dict(span=[0,5])])],d/"a",d/"b")


class ScopeTests(unittest.IsolatedAsyncioTestCase):
    def test_value_disagreement_does_not_remove_scope(self):
        fields = list(Passage.model_json_schema()["properties"])
        self.assertLess(fields.index("covers_conditions"), fields.index("stance"))
        vote = dict(direct=True, stance="refutes", covers_conditions=True)
        self.assertEqual(assess([vote])[0], "refutes")
        for field in ("direct", "covers_conditions"):
            self.assertEqual(assess([dict(vote, **{field:False})])[0], "insufficient_data")

    async def test_replay_preserves_original_windows_and_stops_on_direct_refutation(self):
        url = "https://agency.example/may"
        text = "В мае открылось 50 школ."
        block = dict(round=1,steps=[dict(operation="read",status="ok",candidate_id=url,
                     excerpt_text=text,excerpt={"excerpt_span":[7,len(text)+7]})],
                     critic=[dict(candidate_id=url,decision="keep",reason="Тот же месяц")])
        news = "В мае открылось 70 школ."
        card = dict(kind="fact",text=news,quote=news,slots=["май","70 школ"],status="completed",
                    trace=[block,dict(block,round=2)],evidence=[],gap="missing_direct_evidence")
        model = AsyncMock()
        model.ask.return_value = EvidenceBatch(passages=[
            dict(candidate_id="D1",quote=text,stance="refutes",direct=True,covers_conditions=True,
                 rationale="Период совпадает, число другое.")])
        await replay_card(card,None,model)
        model.ask.assert_awaited_once()
        self.assertEqual(card["verdict"],"refutes")
        self.assertEqual(card["evidence"][0]["span"],[7,len(text)+7])
        self.assertEqual(len(card["trace"]),1)
