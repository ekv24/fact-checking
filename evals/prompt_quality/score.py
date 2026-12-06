import re
from .benchmark import sources

DOCS = sources()
BY_URL = {d["url"]: k for k,d in DOCS.items()}
# Required details inside a decisive quotation; positions refer to the fixtures.
DETAILS = {"doc_001:0":["сохран", "14"], "doc_001:1":["2027","12,5","13,5"],
           "doc_004:2":["яйц","2,3"], "doc_003:0":["0,11"],
           "bridge:0":["грузов","запрещ"], "doc_002:0":["25","базис"],
           "doc_005:0":["ноябр","100,32"], "metro:0":["120","100"],
           "jobs:0":["840","уточнил"],"doc_001:2":["прогноз","7,1","7,6"],
           "doc_005:1":["5,59","2024"],"doc_005:2":["9,52","2024"]}


def norm(text):
    return " ".join(text.lower().replace("ё","е").split())


def gold_quote(case, proof):
    if proof["stance"] != case["label"] or not proof["covers_conditions"] or not proof["direct"]:
        return False
    for anchor in case["anchors"]:
        key, pos = anchor.split(":")
        quote = norm(proof["quote"])
        sentence = norm(DOCS[key]["sentences"][int(pos)])
        if (proof["url"] == DOCS[key]["url"] and (quote in sentence or sentence in quote)
                and all(term in quote for term in DETAILS[anchor])):
            return True
    return False


def score_card(case, output):
    cards = output["cards"]
    card = cards[0] if cards else {}
    trace = [r for c in cards for r in c["trace"]]
    steps = [s for r in trace for s in r["steps"]]
    target = set(case["relevant"])
    fact = case["kind"] == "fact"
    decisions = [d for r in trace for d in r.get("critic", [])]
    def doc_keys(urls):
        return {BY_URL.get(url) for url in urls}
    routed = len(cards)==1 and card["kind"]==case["kind"] and card["span"] is not None
    correct = routed and output["status"]=="completed" and card["verdict"]==case["label"]
    evidence = [e for c in cards for e in c["evidence"]]
    decisive = [e for e in evidence if e["stance"] != "context" and e["covers_conditions"] and e["direct"]]
    hits = doc_keys(u for s in steps for u in s.get("matched", []))
    read = doc_keys(s["candidate_id"] for s in steps if s.get("operation")=="read" and s["status"]=="ok")
    kept = doc_keys(d["candidate_id"] for d in decisions if d["decision"]=="keep")
    labeled_reads = [(BY_URL.get(d["candidate_id"]) in target, d["decision"]=="keep") for d in decisions]
    quote_ok = any(gold_quote(case,e) for e in decisive)
    queries = [q["q"] for r in trace for q in r["plan"]["yandex"]]
    # Query formulation is scored through actual first-round retrieval plus site syntax.
    first_hits = doc_keys(u for s in trace[0]["steps"] for u in s.get("matched",[])) if trace else set()
    return dict(id=case["id"], expected=case["label"] or case["kind"], predicted=card.get("verdict") or card.get("kind"),
                status=output["status"], exact_card=int(correct),
                grounded_card=int(correct and (not case["anchors"] or quote_ok)), route=int(routed),
                plan_r1=int(bool(target & first_hits)) if fact else None,
                site_valid=int(any(re.search(r"\bsite:\S+",q) for q in queries)) if fact else None,
                retrieved=int(bool(target & hits)) if fact else None, read=int(bool(target & read)) if fact else None,
                kept=int(bool(target & kept)) if fact else None,
                critic_tp=sum(g and p for g,p in labeled_reads), critic_fp=sum(not g and p for g,p in labeled_reads),
                critic_fn=sum(g and not p for g,p in labeled_reads), critic_n=len(labeled_reads),
                gold_quote=int(quote_ok) if case["anchors"] else None,
                good_decisive=sum(gold_quote(case,e) for e in decisive), decisive=len(decisive),
                dangerous=int(not correct and card.get("verdict") in {"supports","refutes"}),
                rounds=len(trace), queries=len(queries))


def score(case, output):
    remaining = list(output["cards"])
    units = []
    for unit in case.get("units",[case]):
        a = case["text"].index(unit["text"])
        b = a + len(unit["text"])
        choices = []
        for i, card in enumerate(remaining):
            if card["span"] is None:
                continue
            start,end = card["span"]
            n = max(0,min(end,b)-max(start,a))
            if n/max(b-a,1)>=0.4 and n/max(end-start,1)>=0.6:
                choices.append((n,i))
        matches=[] if not choices else [remaining.pop(max(choices)[1])]
        units.append(score_card(unit,dict(cards=matches,status=matches[0]["status"] if matches else "missing")))
    complete = output["status"]=="completed" and not remaining
    return dict(id=case["id"], status=output["status"], units=units, extra_cards=len(remaining),
                exact_card=int(complete and all(u["exact_card"] for u in units)),
                grounded_card=int(complete and all(u["grounded_card"] for u in units)))
