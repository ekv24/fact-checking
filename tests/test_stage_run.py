import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import AsyncMock, patch

from evals.stage_run import evaluate, select_tasks


class StageRunTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.task = {"id": "sample", "text": "Мнение.", "split": "dev", "annotation": {"status": "labeled"},
                     "claims": [{"span": [0, 7], "kind": "opinion", "label": None, "evidence": []}]}

    def test_select_known_ids_only(self):
        raw = json.dumps(self.task)
        self.assertEqual(select_tasks(raw, "dev", ["sample"]), [self.task])
        for arg in (["sample", "sample"], ["not_in_dev"], ["../other"]):
            with self.assertRaises(ValueError):
                select_tasks(raw, "dev", arg)

    async def test_no_gold_in_inputs_no_repeated_calls_and_no_scores_for_empty_denominators(self):
        output = {"status": "completed", "langfuse_trace_id": "a" * 32,
                  "cards": [{"status": "completed", "span": [0, 7], "kind": "opinion",
                             "quote": "Мнение.", "trace": [], "verdict": None}]}
        with tempfile.TemporaryDirectory() as directory, patch.dict(
            os.environ, NEURALDEEP_API_KEY="fixture", YANDEX_API_KEY="fixture"
        ), patch("evals.stage_run.client") as client, patch(
            "evals.stage_run.run", new=AsyncMock(return_value=output)
        ) as agent:
            for _ in range(2):
                await evaluate([self.task], Path(directory), ["example.test"])
            agent.assert_awaited_once()
            self.assertEqual(agent.await_args.args[0], self.task["text"])
            self.assertEqual(agent.await_args.kwargs, {"published_at": None, "task_id": "sample",
                                                       "capture_excerpts": True})
            scores = client.return_value.create_score.call_args_list
            self.assertEqual([(c.kwargs["name"], c.kwargs["value"]) for c in scores],
                             [("exact-span-recall", 1.0), ("kind-accuracy", 1.0)])
