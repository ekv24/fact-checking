"""Сводка по голден-сету для отчёта и проверки утечек между dev и test."""
from collections import Counter, defaultdict
from urllib.parse import urlsplit


def summarize(tasks, registry_hosts=None):
    active = [t for t in tasks if t.annotation.status != "excluded"]
    claims = [c for t in active for c in t.claims]
    groups = defaultdict(set)
    for task in active:
        groups[task.event_group].add(task.split)
    return {
        "tasks": len(active),
        "excluded_tasks": len(tasks) - len(active),
        "claims": len(claims),
        "by_split": dict(Counter(t.split for t in active)),
        "by_source": dict(Counter(t.source.kind for t in active)),
        "by_kind": dict(Counter(c.kind for c in claims)),
        "by_label": dict(Counter(c.label for c in claims if c.kind == "fact")),
        "by_origin": dict(Counter(c.origin for c in claims)),
        "by_status": dict(Counter(t.annotation.status for t in active)),
        "evidence_hosts": dict(Counter(urlsplit(e.url).hostname for c in claims for e in c.evidence)),
        "evidence_outside_registry": None if registry_hosts is None else sum(
            urlsplit(e.url).hostname not in registry_hosts for c in claims for e in c.evidence),
        "leaky_event_groups": sorted(g for g, splits in groups.items() if len(splits) > 1),
    }
