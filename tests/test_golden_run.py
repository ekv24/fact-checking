"""Offline regression tests for Golden evaluation coverage and configuration."""
import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from evals.golden import run
from golden.io import load_tasks
from golden.release import DATA


class GoldenRunTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.tasks = [t for t in load_tasks(DATA / 'live.jsonl') if t.split == 'test']
        self.task = next(t for t in self.tasks
                         if len(t.claims) == 1 and t.claims[0].label == 'supports')
        self.out = self.root / 'trial'
        self.out.mkdir()
        self.path = self.out / f'{self.task.id}.json'
        self.path.write_text(json.dumps({'cards': [{
            'kind': 'fact', 'span': [0, len(self.task.text)], 'status': 'completed',
            'verdict': 'supports', 'evidence': [],
        }]}), encoding='utf-8')

    def test_partial_run_counts_all_facts_and_reports_coverage(self):
        args = ['run', str(DATA / 'live.jsonl'), '--name', 'trial', '--split', 'test', '--score-only']
        stderr = io.StringIO()
        with patch('sys.argv', args), patch.object(run, 'RUNS', self.root), \
                patch.object(run, 'REPORTS', self.root / 'reports'), patch.object(run, 'load_dotenv'), \
                redirect_stdout(io.StringIO()), redirect_stderr(stderr):
            run.main()
        report = self.root / 'reports' / 'trial'
        m = json.loads((report / 'metrics.json').read_text(encoding='utf-8'))
        self.assertIn('1 из 96', stderr.getvalue())
        self.assertEqual(m['coverage'], 'partial')
        self.assertEqual((m['tasks_selected'], m['tasks_scored'], m['tasks_without_run']), (96, 1, 95))
        self.assertEqual(set(m['missing_ids']), {t.id for t in self.tasks} - {self.task.id})
        self.assertEqual((m['facts'], m['verdict_accuracy']), (91, round(1 / 91, 3)))
        self.assertEqual(m['saved_only']['verdict_accuracy'], 1)
        with (report / 'claims.csv').open(encoding='utf-8-sig', newline='') as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 98)
        self.assertEqual(sum(r['status'] == 'missing' for r in rows), 97)

    def test_complete_selection_preserves_score(self):
        metrics = run.score([self.task], self.out, self.root)
        self.assertEqual(metrics['coverage'], 'complete')
        self.assertEqual(metrics['verdict_accuracy'], 1)
        self.assertNotIn('saved_only', metrics)

    def test_invalid_response_is_not_a_completed_run(self):
        self.path.write_text('{}', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, self.task.id):
            run.score([self.task], self.out, self.root)

    def test_folder_optional_but_api_keys_required(self):
        args = ['run', str(DATA / 'live.jsonl'), '--name', 'trial', '--limit', '1']
        keys = {'NEURALDEEP_API_KEY': 'test', 'YANDEX_API_KEY': 'test'}
        for missing in (None, *keys):
            env = {k: v for k, v in keys.items() if k != missing}
            with self.subTest(missing=missing), patch.dict('os.environ', env, clear=True), \
                    patch('sys.argv', args), patch.object(run, 'load_dotenv'), \
                    patch.object(run, 'run_agent') as agent, \
                    patch.object(run, 'score', return_value={'tasks_without_run': 0}), \
                    redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                if missing:
                    with self.assertRaises(SystemExit):
                        run.main()
                    agent.assert_not_awaited()
                else:
                    run.main()
                    agent.assert_awaited_once()

    def test_date_included_in_first_claim(self):
        for file in ('tasks.jsonl', 'live.jsonl'):
            t = next(t for t in load_tasks(DATA / file) if t.id == 'tg_3982')
            self.assertEqual([c.span for c in t.claims], [(0, 86), (87, 146)])
            self.assertTrue(t.claims[0].quote.startswith('27 ноября'))
            self.assertEqual(t.claims[0].quote, t.text[:86])
