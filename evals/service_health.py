"""Read-only local HTTP and Docker health measurements. Never exercises the model."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from http.client import HTTPException, HTTPConnection
import json
import math
import os
from pathlib import Path
import re
import subprocess
import time

MSK = timezone(timedelta(hours=3))
ENDPOINTS = {
    "sverka_html": (8501, "/sverka/"),
    "sverka_health": (8501, "/sverka/_stcore/health"),
    "langfuse_html": (3000, "/"),
    "langfuse_project_html": (3000, "/project/sverka/traces"),
    "langfuse_health": (3000, "/api/public/health?failIfDatabaseUnavailable=true"),
}


def now():
    return datetime.now(MSK).isoformat(timespec="milliseconds")


def valid_body(name, mime, body):
    if name == "sverka_health":
        return body.strip() == b"ok" and mime == "text/plain"
    if name == "langfuse_health":
        try:
            data = json.loads(body)
        except (ValueError, UnicodeError):
            return False
        return mime == "application/json" and isinstance(data, dict) and data.get("status") == "OK"
    content = body.lower()
    markers = (b'streamlit', b'id="root"') if name == "sverka_html" else (b'langfuse', b'__next_data__')
    return mime == "text/html" and b"<html" in content and all(m in content for m in markers)


def probe(name):
    port, path = ENDPOINTS[name]
    connection = HTTPConnection("127.0.0.1", port, timeout=4)
    row = {"endpoint": name, "at": now(), "status": None, "error": None}
    start = time.perf_counter()
    try:
        connection.request("GET", path)
        response = connection.getresponse()
        row["status"] = response.status
        body = response.read(1024 * 1024)
        if response.status != 200:
            row["error"] = "http_error"
        elif not valid_body(name, response.headers.get_content_type(), body):
            row["error"] = "unexpected_body"
    except TimeoutError:
        row["error"] = "timeout"
    except (OSError, HTTPException) as exc:
        row["error"] = type(exc).__name__
    finally:
        connection.close()
    row["ms"] = round(1000 * (time.perf_counter() - start), 3)
    return row


def collect(rounds, interval, burst, path):
    with path.open("x", encoding="utf-8") as file, ThreadPoolExecutor(max_workers=10) as pool:
        start = time.monotonic()
        for i in range(rounds + 1):
            if i < rounds:
                time.sleep(max(0, start + i * interval - time.monotonic()))
            mode = "steady" if i < rounds else "burst"
            names = list(ENDPOINTS) * (1 if mode == "steady" else burst)
            for row in pool.map(probe, names):
                file.write(json.dumps(dict(row, phase=mode, round=i + 1)) + "\n")
            file.flush()
            if i % 12 == 0 or mode == "burst":
                print(now(), mode, i + 1, flush=True)


def summarize(rows):
    """Report client-observed latency across all attempts, including errors."""
    values = sorted(r["ms"] for r in rows)

    def percentile(q):
        return values[math.ceil(q * len(values)) - 1] if values else None

    errors = Counter(r["error"] for r in rows if r["error"])
    return {
        "attempts": len(rows),
        "passed": len(rows) - sum(errors.values()),
        "errors": sum(errors.values()),
        "error_kinds": dict(errors),
        "http_statuses": dict(Counter(str(r["status"]) for r in rows if r["status"] is not None)),
        "p50_ms": percentile(0.50),
        "p95_ms": percentile(0.95),
        "max_ms": max(values, default=None),
    }


def phase_summary(rows, phase):
    group = [r for r in rows if r["phase"] == phase]
    if not group:
        return None
    by_round = {}
    for row in group:
        start = datetime.fromisoformat(row["at"])
        by_round[row["round"]] = min(start, by_round.get(row["round"], start))
    times = sorted(by_round.values())
    end = max(datetime.fromisoformat(r["at"]) + timedelta(milliseconds=r["ms"]) for r in group)
    intervals = [(b - a).total_seconds() for a, b in zip(times, times[1:])]
    return {
        "start_msk": times[0].astimezone(MSK).isoformat(),
        "end_msk": end.astimezone(MSK).isoformat(),
        "seconds": round((end - times[0]).total_seconds(), 3),
        "rounds": len(times),
        "max_round_interval_s": max(intervals, default=None),
        "total": summarize(group),
        "endpoints": {name: summarize([r for r in group if r["endpoint"] == name])
                      for name in ENDPOINTS},
    }


PROJECT = "sverka-langfuse"
SOCKET = Path.home() / ".colima" / "sverka" / "docker.sock"
SERVICES = ("langfuse-web", "langfuse-worker", "clickhouse", "postgres", "redis", "minio")


def docker(*args):
    """Read from the dedicated Colima socket only, including when another context is active."""
    result = subprocess.run(
        ["docker", "--host", "unix://" + str(SOCKET), *args],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=30, check=True,
    )
    return result.stdout.decode("utf-8", errors="replace").splitlines()


def docker_snapshot():
    """Fetch only aggregate resources and state. No environment or command strings."""
    template = ("{{index .Config.Labels \"com.docker.compose.service\"}} {{.Id}} {{.State.Status}} "
                "{{.State.StartedAt}} {{.State.Health.Status}} {{.State.Health.FailingStreak}} "
                "{{.RestartCount}} {{.State.OOMKilled}}")
    ids = docker("ps", "-aq", "--filter", "label=com.docker.compose.project=" + PROJECT)
    if not ids:
        return {"at_msk": now(), "services": {}, "missing": list(SERVICES)}
    states = docker("inspect", "--type", "container", "-f", template, *ids)
    snapshot = datetime.now(MSK)
    services = {}
    for line in states:
        name, uid, state, started, health, streak, restarts, oom = line.split()
        if name not in SERVICES:
            continue
        start = datetime.fromisoformat(started.replace("Z", "+00:00")).astimezone(MSK)
        services[name] = {
            "id": uid[:12],
            "status": state,
            "health": health,
            "started_msk": start.isoformat(),
            "uptime_seconds": int((snapshot - start).total_seconds()) if state == "running" else None,
            "failing_streak": int(streak),
            "restarts": int(restarts),
            "oom_killed": oom == "true",
        }
    for line in docker("stats", "--no-stream", "--format", "{{json .}}", *ids):
        stats = json.loads(line)
        for service in services.values():
            if stats["ID"].startswith(service["id"]):
                service.update(cpu=stats["CPUPerc"], memory=stats["MemUsage"])
    usage = [json.loads(line) for line in docker("system", "df", "--format", "{{json .}}")]
    return {
        "at_msk": snapshot.isoformat(),
        "services": services,
        "missing": sorted(set(SERVICES) - services.keys()),
        "disk_usage_docker_vm": {r["Type"]: r["Size"] for r in usage},
    }


LEVEL = re.compile(r"\b(error|fatal|panic|critical|warn|warning|info|debug)\b", re.I)


def classify_log(line):
    """Categorize explicit log levels only. Continuations are not additional errors."""
    severity = LEVEL.search(line)
    if not severity or severity[1].lower() in {"info", "debug"}:
        return None
    level = "warning" if severity[1].lower().startswith("warn") else "error"
    body = line[severity.end():].lower()
    categories = (
        ("memory", ("out of memory", "heap limit", "oomkill", "memory overcommit")),
        ("release_lookup", ("release",)),
        ("authentication", ("authentication", "unauthorized", "credentials")),
        ("database", ("clickhouse", "postgres", "prisma")),
        ("ingestion", ("ingest", "otlp", "propagation")),
        ("timeout", ("timeout", "timed out")),
        ("connectivity", ("connection", "connect", "fetch", "dns", "network")),
    )
    kind = next((name for name, keys in categories if any(t in body for t in keys)), "other")
    return level, kind


def log_counts(lines):
    counts = {"error": Counter(), "warning": Counter()}
    for line in lines:
        result = classify_log(line)
        if result:
            level, kind = result
            counts[level][kind] += 1
    return {"lines": len(lines), "errors": sum(counts["error"].values()),
            "warnings": sum(counts["warning"].values()),
            "error_kinds": dict(counts["error"]), "warning_kinds": dict(counts["warning"])}


def log_window(services, start, end):
    rows = {}
    for name, service in services.items():
        lines = docker("logs", "--timestamps", "--since", start.isoformat(), "--until", end.isoformat(),
                       service["id"])
        rows[name] = log_counts(lines)
    return {
        "start_msk": start.isoformat(), "end_msk": end.isoformat(), "services": rows,
        "errors": sum(row["errors"] for row in rows.values()),
        "warnings": sum(row["warnings"] for row in rows.values()),
    }


def log_windows(snapshot):
    services = snapshot["services"]
    if not services:
        return {}
    end = datetime.fromisoformat(snapshot["at_msk"])
    today = end.replace(hour=0, minute=0, second=0, microsecond=0)
    windows = {"today_msk": log_window(services, today, end)}
    if not snapshot["missing"] and all(s["status"] == "running" for s in services.values()):
        start = max(datetime.fromisoformat(s["started_msk"]) for s in services.values())
        windows["first_hour_current_stack"] = log_window(services, start, min(start + timedelta(hours=1), end))
    return windows


def local_listener(port):
    """Listener lifetime measures the host process, not end-to-end availability."""
    try:
        output = subprocess.check_output(
            ["lsof", "-nP", f"-iTCP:{port}", "-sTCP:LISTEN", "-Fpn"],
            text=True, timeout=5, stderr=subprocess.DEVNULL,
        ).splitlines()
        pids = [line[1:] for line in output if re.fullmatch("p[0-9]+", line)]
        if len(pids) != 1:
            return {"status": "unknown"}
        start = subprocess.check_output(
            ["ps", "-p", pids[0], "-o", "lstart="], text=True, timeout=5,
            stderr=subprocess.DEVNULL, env={**os.environ, "LC_ALL": "C", "TZ": "UTC"},
        )
        started = datetime.strptime(start.strip(), "%a %b %d %H:%M:%S %Y").replace(tzinfo=timezone.utc)
        return {
            "status": "listening",
            "ipv4_loopback_only": {line[1:] for line in output if line.startswith("n")} == {f"127.0.0.1:{port}"},
            "started_msk": started.astimezone(MSK).isoformat(),
            "uptime_seconds": int((datetime.now(MSK) - started).total_seconds()),
        }
    except (OSError, ValueError, subprocess.SubprocessError):
        return {"status": "unknown"}


def report(rows):
    result = {
        "generated_at": now(),
        "scope": "Local HTTP GET only. HTML is an unauthenticated shell. Health probes do not run the agent.",
        "not_checked": ["login", "Streamlit WebSocket", "NeuralDeep", "Yandex", "trace ingestion"],
        "targets": {name: f"http://127.0.0.1:{port}{path}" for name, (port, path) in ENDPOINTS.items()},
        "method": {
            "latency": "Nearest-rank milliseconds, all attempts. Fresh loopback connection per GET.",
            "success": "HTTP 200 plus expected MIME type and body markers or health value.",
            "timeout_seconds": 4,
            "max_concurrency": 10,
            "zones": "Europe/Moscow (UTC+03)",
            "history": ("Retained stdout and stderr log lines from current containers only. "
                        "A line with an explicit error or warning level counts once. "
                        "First hour starts at the most recent current service start. "
                        "Missing log lines and wall-clock uptime do not establish HTTP availability."),
        },
        "steady": phase_summary(rows, "steady"),
        "burst": phase_summary(rows, "burst"),
        "http_total": summarize(rows),
        "listeners": {"sverka": local_listener(8501), "colima_forwarder": local_listener(3000)},
    }
    try:
        snapshot = docker_snapshot()
        result["docker"] = snapshot
        result["docker_log_windows"] = log_windows(snapshot)
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        # Docker diagnostics may contain service logs. Emit only the failure category.
        result["docker_check_error"] = type(exc).__name__
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Summary path. Samples use .jsonl alongside it.")
    parser.add_argument("--rounds", type=int, default=103, help="Steady polls before the burst.")
    parser.add_argument("--interval", type=float, default=5.0, help="Seconds between steady polls.")
    parser.add_argument("--burst", type=int, default=4, help="Final requests per endpoint.")
    parser.add_argument("--from-samples", type=Path, help="Reuse a prior set of GET samples. Docker is checked now.")
    args = parser.parse_args()
    if not 1 <= args.rounds <= 120 or not 1 <= args.interval <= 60 or not 1 <= args.burst <= 4:
        parser.error("Use 1–120 rounds, intervals of 1–60 seconds and a burst of 1–4 per endpoint.")
    if args.out.suffix != ".json":
        parser.error("--out must be a .json file")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    samples = args.from_samples or args.out.with_suffix(".jsonl")
    if args.from_samples is None:
        if samples.exists():
            parser.error("Choose a fresh --out path or reuse the samples with --from-samples")
        collect(args.rounds, args.interval, args.burst, samples)
    rows = [json.loads(line) for line in samples.read_text(encoding="utf-8").splitlines()]
    if not rows:
        parser.error("Sample file is empty")
    data = report(rows)
    temp = args.out.with_suffix(".json.tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(args.out)
    print(args.out, data["http_total"]["passed"], "/", data["http_total"]["attempts"], "successful GETs")


if __name__ == "__main__":
    main()
