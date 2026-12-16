from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from evals import service_health as health


class HttpProbeTests(unittest.TestCase):
    def test_validate_status_and_expected_content(self):
        valid = health.valid_body
        self.assertTrue(valid("langfuse_health", "application/json", b'{"status":"OK"}'))
        for body in (b'{"status":"unhealthy"}', b'[]', b'bad json', b''):
            self.assertFalse(valid("langfuse_health", "application/json", body))
        self.assertTrue(valid("sverka_health", "text/plain", b'ok\n'))
        self.assertFalse(valid("sverka_health", "text/html", b'ok'))
        self.assertTrue(valid("sverka_html", "text/html", b'<html><title>Streamlit</title><div id="root">'))
        self.assertTrue(valid("langfuse_html", "text/html", b'<html>Langfuse __NEXT_DATA__'))
        self.assertFalse(valid("langfuse_html", "text/html", b'<html>Access denied'))

    @patch.object(health, "HTTPConnection")
    def test_get_only_and_redirect_is_not_followed(self, connection):
        client = connection.return_value
        response = client.getresponse.return_value
        response.status = 302
        response.read.return_value = b'sensitive information'
        row = health.probe("sverka_html")
        connection.assert_called_once_with("127.0.0.1", 8501, timeout=4)
        client.request.assert_called_once_with("GET", "/sverka/")
        self.assertEqual(row["error"], "http_error")
        client.close.assert_called_once()
        self.assertNotIn("sensitive", str(row))

    @patch.object(health, "HTTPConnection")
    def test_timeout_does_not_expose_details(self, connection):
        connection.return_value.getresponse.side_effect = TimeoutError("sensitive information")
        row = health.probe("langfuse_html")
        self.assertIsNone(row["status"])
        self.assertEqual(row["error"], "timeout")
        self.assertNotIn("sensitive", str(row))
        connection.return_value.close.assert_called_once()

    def test_nearest_rank_includes_error_attempts(self):
        rows = [{"status": 200, "ms": i, "error": None} for i in range(1, 20)]
        rows.append({"status": None, "ms": 4001, "error": "timeout"})
        stats = health.summarize(rows)
        self.assertEqual((stats["passed"], stats["errors"]), (19, 1))
        self.assertEqual((stats["p50_ms"], stats["p95_ms"], stats["max_ms"]), (10, 19, 4001))
        self.assertEqual(stats["http_statuses"], {"200": 19})
        self.assertIsNone(health.summarize([])["p95_ms"])

    @patch.object(health, "local_listener", return_value={})
    @patch.object(health, "docker_snapshot", side_effect=subprocess.TimeoutExpired("docker", 30))
    def test_report_preserves_http_measurement_when_docker_fails(self, _snapshot, _listener):
        rows = [{"endpoint": "sverka_html", "round": i, "at": f"2026-12-16T17:00:0{i * 5}+00:00",
                 "status": 200, "ms": 10, "error": None, "phase": "steady"} for i in (0, 1)]
        rows.append(dict(rows[0], phase="burst", ms=200))
        data = health.report(rows)
        self.assertEqual(data["docker_check_error"], "TimeoutExpired")
        self.assertEqual(data["http_total"]["attempts"], 3)
        self.assertEqual(data["steady"]["seconds"], 5.01)
        self.assertEqual(data["steady"]["start_msk"], "2026-12-16T20:00:00+03:00")
        self.assertEqual(data["burst"]["total"]["max_ms"], 200)
        self.assertEqual(data["steady"]["endpoints"]["sverka_html"]["attempts"], 2)


class DockerHealthTests(unittest.TestCase):
    @patch.object(health.subprocess, "check_output",
                  side_effect=["p123\nf8\nn127.0.0.1:8501\n", "Tue Dec 15 16:31:56 2026\n"])
    def test_listener_reports_moscow_time_and_local_binding(self, _ps):
        state = health.local_listener(8501)
        self.assertTrue(state["ipv4_loopback_only"])
        self.assertEqual(state["started_msk"], "2026-12-15T19:31:56+03:00")

    def test_log_counters_are_category_only(self):
        counts = health.log_counts(["info retry after failed request", "ERROR Failed to fetch release",
                                    "WARNING memory overcommit", "FATAL ERROR: heap limit reached",
                                    "ERROR sensitive information", "  at module.run()"])
        self.assertEqual(counts["errors"], 3)
        self.assertEqual(counts["error_kinds"], {"release_lookup": 1, "memory": 1, "other": 1})
        self.assertEqual(counts["warning_kinds"], {"memory": 1})
        self.assertNotIn("sensitive", json.dumps(counts))

    @patch.object(health, "docker")
    def test_scoped_inspection_and_partial_stack(self, docker):
        docker.side_effect = [
            ["abcdef123456"],
            ["redis abcdef1234567 running 2026-12-15T16:30:45.123456789Z healthy 0 0 false"],
            [json.dumps({"ID": "abcdef123456", "CPUPerc": "1%", "MemUsage": "10MiB / 256MiB"})],
            [json.dumps({"Type": "Images", "Size": "3GB"})],
        ]
        snapshot = health.docker_snapshot()
        self.assertIn("label=com.docker.compose.project=sverka-langfuse", docker.call_args_list[0].args)
        self.assertIn("langfuse-web", snapshot["missing"])
        redis = snapshot["services"]["redis"]
        self.assertEqual(redis["started_msk"], "2026-12-15T19:30:45.123456+03:00")
        self.assertEqual(redis["cpu"], "1%")
        self.assertFalse(redis["oom_killed"])
        self.assertEqual(snapshot["disk_usage_docker_vm"]["Images"], "3GB")

    @patch.object(health, "docker", return_value=[])
    def test_first_hour_begins_at_latest_start_and_today_at_midnight(self, _docker):
        snapshot = {"at_msk": "2026-12-16T20:00:00+03:00", "missing": [], "services": {
            name: {"started_msk": f"2026-12-15T19:{minute}:00+03:00", "status": "running", "id": name}
            for name, minute in (("web", "30"), ("worker", "32"))
        }}
        windows = health.log_windows(snapshot)
        self.assertEqual(windows["today_msk"]["start_msk"], "2026-12-16T00:00:00+03:00")
        first = windows["first_hour_current_stack"]
        self.assertEqual(first["start_msk"], "2026-12-15T19:32:00+03:00")
        self.assertEqual(first["end_msk"], "2026-12-15T20:32:00+03:00")
        snapshot["missing"].append("redis")
        self.assertNotIn("first_hour_current_stack", health.log_windows(snapshot))

    @patch.object(health, "local_listener", return_value={})
    @patch.object(health, "docker_snapshot", return_value={"services": {}})
    @patch.object(health, "probe")
    def test_cli_writes_and_reuses_measurement(self, probe, _snapshot, _listener):
        probe.side_effect = lambda name: {"endpoint": name, "status": 200, "error": None,
                                          "at": "2026-12-16T20:00:00+03:00", "ms": 1}
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            out = Path(tmp) / "report.json"
            with patch("sys.argv", ["service_health", "--out", str(out), "--rounds", "1", "--burst", "2"]):
                health.main()
            with patch("sys.argv", ["service_health", "--out", str(out), "--from-samples",
                                    str(out.with_suffix(".jsonl"))]):
                health.main()
            self.assertEqual(probe.call_count, len(health.ENDPOINTS) * 3)
            report = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(report["http_total"]["attempts"], len(health.ENDPOINTS) * 3)
