"""Read-only, local Langfuse audit of an existing Golden run. No raw fields leave this process.

python3 -m evals.trace_audit --runs .scratch/golden-runs/dev-smoke \
    --tasks .scratch/stage-eval/dec16/dev.jsonl --out .scratch/stage-eval/dec16/traces-dev.json
"""
import argparse
from base64 import b64encode
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from http.client import HTTPConnection, HTTPException
import json
from math import isclose
from pathlib import Path
import re
import sys

from evals.stage_score import score, web_steps
from fact_agent.langfuse_client import DEFAULT_URL, SECRETS


# Mirrors stage_run.send_scores without importing its network/LLM dependencies.
SIGNALS = {
    "exact-span-recall": ("extraction", "exact_span", "recall"),
    "kind-accuracy": ("kind", "accuracy"),
    "known-url-top5": ("known_sources", "raw_top5"),
    "known-quote-in-window": ("known_sources", "gold_quote_in_saved_window"),
    "html-anchor-given-snippet": ("web", "html_anchor_given_snippet"),
    "verdict-accuracy": ("fact_verdict", "accuracy"),
}
STAGES = {
    "TOOL": {"extract_claims", "generate_queries", "review_relevance", "extract_evidence",
             "search_yandex", "search_telegram", "verify_quotes", "assess_evidence", "read_page",
             "parse_pdf", "parse_html", "select_excerpt", "yandex_query", "review_signals"},
    "GENERATION": {"Extraction", "QueryPlan", "WebQueryPlan", "Critique", "EvidenceBatch"},
}
TOKENS = ("input", "output", "total")


def credentials():
    pairs = (line.split("=", 1) for line in Path(".env").read_text(encoding="utf-8").splitlines()
             if "=" in line and not line.lstrip().startswith("#"))
    config = {k.strip(): v.strip().strip("'\"") for k, v in pairs}
    if config.get("LANGFUSE_BASE_URL", DEFAULT_URL).rstrip("/") != "http://127.0.0.1:3000":
        raise ValueError("Only local Langfuse on 127.0.0.1:3000 is allowed")
    public, private = config["LANGFUSE_PUBLIC_KEY"], config["LANGFUSE_SECRET_KEY"]
    if not public or not private:
        raise ValueError("Missing credentials")
    basic = b64encode(f"{public}:{private}".encode()).decode()
    secrets = [config[k] for k in SECRETS if config.get(k) and k != "LANGFUSE_PUBLIC_KEY"]
    return "Basic " + basic, secrets + [basic]


def get_trace(trace_id, auth):
    # HTTPConnection ignores proxy variables and never follows redirects.
    conn = HTTPConnection("127.0.0.1", 3000, timeout=30)
    try:
        conn.request("GET", f"/api/public/traces/{trace_id}", headers={"Authorization": auth})
        response = conn.getresponse()
        if response.status != 200:
            return response.status, None
        return 200, json.loads(response.read())
    except (HTTPException, OSError, ValueError):
        return 0, None
    finally:
        conn.close()


def expected_scores(task, runs):
    metrics = score([task], runs)
    result = {}
    for name, path in SIGNALS.items():
        current = metrics
        for key in path:
            current = current[key]
        if current["total"]:
            result[name] = current["rate"]
    return result


def percentile(values, p):
    if not values:
        return None
    ordered = sorted(values)
    i = p * (len(values) - 1)
    j = int(i)
    return round(ordered[j] + (i - j) * (ordered[min(j + 1, len(ordered) - 1)] - ordered[j]), 3)


class Stats:
    def __init__(self):
        self.levels = Counter()
        self.latencies = []
        self.usage = Counter(dict.fromkeys(TOKENS, 0))
        self.usage_records = 0

    def add(self, item):
        level = item.get("level")
        self.levels[level if level in {"DEFAULT", "DEBUG", "WARNING", "ERROR"} else "OTHER"] += 1
        try:
            a, b = [datetime.fromisoformat(item[k].replace("Z", "+00:00")) for k in ("startTime", "endTime")]
            if b >= a:
                self.latencies.append((b - a).total_seconds() * 1000)
        except (AttributeError, ValueError, TypeError, KeyError):
            pass
        usage = item.get("usageDetails") or {}
        self.usage_records += bool(usage)
        for key in TOKENS:
            if isinstance(usage.get(key), int):
                self.usage[key] += usage[key]

    def summary(self):
        return dict(count=self.levels.total(), levels=self.levels, timed=len(self.latencies),
                    p50_ms=percentile(self.latencies, .50), p95_ms=percentile(self.latencies, .95),
                    usage_records=self.usage_records, usage=self.usage)


def compare_scores(expected, actual, totals, errors):
    for name in SIGNALS:
        values = [s.get("value") for s in actual if s["name"] == name]
        stats = totals[name]
        stats["expected"] += name in expected
        stats["observed"] += len(values)
        if name in expected:
            if not values:
                errors["score_missing"] += 1
            elif not (isinstance(values[0], (float, int))
                      and isclose(expected[name], values[0], abs_tol=1e-6)):
                errors["score_wrong_value"] += 1
            else:
                stats["matched"] += 1
        errors["score_extra"] += max(0, len(values) - int(name in expected))
    errors["score_extra"] += sum(s["name"] not in SIGNALS for s in actual)


def verify_trace(trace_id, trace, task, report, secrets, errors):
    observations = trace["observations"]
    text = json.dumps(trace, ensure_ascii=False)
    errors["traces_containing_secret"] += any(secret in text for secret in secrets)
    errors["trace_id_mismatch"] += trace.get("id") != trace_id
    errors["foreign_observations"] += sum(s.get("traceId") != trace_id for s in observations)
    errors["foreign_scores"] += sum(s.get("traceId") != trace_id for s in trace["scores"])
    roots = [s for s in observations if s.get("parentObservationId") is None]
    root = roots[0] if len(roots) == 1 else {}
    inputs = root.get("input") or {}
    errors["root_mismatch"] += (root.get("name") != "sverka" or root.get("type") != "AGENT"
                                or not isinstance(inputs, dict) or inputs.get("task_id") != task["id"]
                                or inputs.get("text") != task["text"])
    by_id = {obs["id"]: obs for obs in observations}
    errors["duplicate_observations"] += len(observations) - len(by_id)
    expected, actual = Counter(), Counter()
    for c in report["cards"]:
        for r, s in web_steps(c, "search"):
            expected[c["claim_id"], f"round_{r}", s["query"], s["status"]] += 1
    for obs in observations:
        node, seen, parents = obs, set(), []
        while node and node["id"] not in seen:
            seen.add(node["id"])
            parents.append(node.get("name"))
            node = by_id.get(node.get("parentObservationId"))
        if root.get("id") not in seen or node:
            errors["orphan_or_cyclic_observations"] += 1
        if obs["type"] == "TOOL" and obs["name"] == "yandex_query":
            claim = next((name for name in parents if str(name).startswith("claim_")), None)
            rnd = next((name for name in parents if str(name).startswith("round_")), None)
            raw_in, raw_out = obs.get("input"), obs.get("output")
            query = raw_in.get("query") if isinstance(raw_in, dict) else None
            out = raw_out if isinstance(raw_out, dict) else {}
            errors["query_output_mismatch"] += query != out.get("query")
            actual[claim, rnd, query, out.get("status")] += 1
    errors["missing_queries"] += (expected - actual).total()
    errors["extra_queries"] += (actual - expected).total()
    return expected.total(), actual.total()


def audit(runs, tasks_path):
    auth, secrets = credentials()
    manifest = json.loads((runs / "manifest.json").read_text(encoding="utf-8"))
    ids = manifest["ids"]
    tasks = [json.loads(line) for line in tasks_path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    index = {t["id"]: t for t in tasks if t["split"] == manifest["split"]}
    if (not ids or len(ids) != len(set(ids)) or len(index) != len(tasks)
            or any(not re.fullmatch(r"[a-z0-9_]+", k) or k not in index for k in ids)):
        raise ValueError("Invalid manifest or split")
    errors = Counter(dict.fromkeys((
        "missing_reports", "invalid_or_missing_trace_id", "unavailable_traces", "reused_trace_id",
        "trace_id_mismatch", "root_mismatch", "duplicate_observations", "orphan_or_cyclic_observations",
        "foreign_observations", "foreign_scores", "traces_containing_secret",
        "query_output_mismatch", "missing_queries", "extra_queries", "score_missing",
        "score_extra", "score_wrong_value",
    ), 0))
    http = Counter()
    stages = {k: defaultdict(Stats) for k in STAGES}
    totals = {k: Stats() for k in STAGES}
    signals = {k: Counter(expected=0, observed=0, matched=0) for k in SIGNALS}
    trace_ids, jobs = set(), []
    expected_queries = 0
    for key in ids:
        path = runs / f"{key}.json"
        if not path.is_file():
            errors["missing_reports"] += 1
            continue
        report = json.loads(path.read_text(encoding="utf-8-sig"))
        expected = expected_scores(index[key], runs)
        expected_queries += sum(1 for c in report["cards"] for _ in web_steps(c, "search"))
        trace_id = report.get("langfuse_trace_id")
        if not re.fullmatch(r"[a-f0-9]{32}", trace_id or ""):
            errors["invalid_or_missing_trace_id"] += 1
            compare_scores(expected, [], signals, errors)
            continue
        errors["reused_trace_id"] += trace_id in trace_ids
        trace_ids.add(trace_id)
        jobs.append((key, trace_id, expected, report))

    traces = observations = observed_queries = observed_scores = 0
    with ThreadPoolExecutor(max_workers=3) as pool:
        for (key, tid, expected, report), (status, trace) in zip(
                jobs, pool.map(lambda job: get_trace(job[1], auth), jobs), strict=True):
            http[status] += 1
            if trace is None:
                errors["unavailable_traces"] += 1
                compare_scores(expected, [], signals, errors)
                continue
            traces += 1
            observations += len(trace["observations"])
            observed_scores += len(trace["scores"])
            compare_scores(expected, trace["scores"], signals, errors)
            _, new = verify_trace(tid, trace, index[key], report, secrets, errors)
            observed_queries += new
            for obs in trace["observations"]:
                kind = obs["type"]
                if kind in STAGES:
                    name = obs["name"] if obs["name"] in STAGES[kind] else "OTHER"
                    stages[kind][name].add(obs)
                    totals[kind].add(obs)
    return {
        "tasks": len(ids), "reports": len(ids) - errors["missing_reports"], "traces": traces,
        "distinct_trace_ids": len(trace_ids), "observations": observations, "http": http,
        "queries": {"expected": expected_queries, "observed": observed_queries},
        "scores": {"observed": observed_scores,
                   **{k: sum(s[k] for s in signals.values()) for k in ("expected", "matched")}},
        "by_score": signals, "errors": errors, "error_count": errors.total(),
        "totals": {k: v.summary() for k, v in totals.items()},
        "stages": {k: {name: v.summary() for name, v in values.items()} for k, values in stages.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--tasks", type=Path, help="Defaults to <output directory>/<manifest split>.jsonl")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        split = json.loads((args.runs / "manifest.json").read_text(encoding="utf-8"))["split"]
        if split not in {"dev", "test"}:
            raise ValueError("Unknown split")
        result = audit(args.runs, args.tasks or args.out.parent / f"{split}.jsonl")
        args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    except (ValueError, KeyError, OSError, TypeError) as exc:
        # Never pass API payloads, identifiers, paths or key material to logs.
        print(f"Audit failed ({type(exc).__name__})", file=sys.stderr)
        return 2
    print(json.dumps({k: result[k] for k in ("tasks", "reports", "traces", "scores", "queries", "error_count")}))
    return 2 if result["error_count"] else 0


if __name__ == "__main__":
    sys.exit(main())
