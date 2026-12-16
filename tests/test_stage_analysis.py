import unittest

from evals.stage_analysis import Bootstrap, compare_windows, latency, source_path, shared_page_pairs


class AnalysisTests(unittest.TestCase):
    def test_clusters_keep_items_together(self):
        boot = Bootstrap(["same","same","other"])
        r = boot.ratio([("same",0,1), ("same",1,1), ("other",0,0)])
        self.assertEqual((r["ci"],r["contributing_groups"]), ([.5,.5],1))
        self.assertIsNone(boot.ratio([])["ci"])

    def test_paired_f1_three_classes_with_abstention_and_missing(self):
        data = [dict(event=str(i), gold=y, direct=p, variant=p, constant="supports") for i,(y,p) in
                enumerate([("supports","supports"), ("supports",None), ("refutes","supports"),
                           ("insufficient_data","insufficient_data")])]
        r = Bootstrap([c["event"] for c in data]).rules(data,["direct","variant","constant"])
        self.assertEqual(r["direct"]["precision"]["value"], .5)
        self.assertEqual(r["direct"]["macro_f1"]["value"], .5)
        self.assertEqual(r["variant"]["delta_f1"]["ci"], [0,0])
        self.assertEqual(r["constant"]["false_decisive"], 2)

    def test_window_verification_requires_offset_and_exact_quote(self):
        card = {"trace":[{"round":1,"steps":[dict(branch="yandex",operation="read",candidate_id="url",
            status="ok",excerpt_text="тест",excerpt={"excerpt_span":[42,46]})]}],
                "evidence":[dict(candidate_id="url",span=s,quote="тест") for s in [[42,46],[41,45]]]}
        self.assertEqual(list(compare_windows(card)),[True,False])
        self.assertEqual(latency([2,1,3])["p95"],3)

    def test_same_url_opposite_labels_does_not_double_count(self):
        def task(n,label):
            return dict(id=str(n), event_group="event", claims=[dict(kind="fact",label=label,
                        evidence=[dict(stance=label,url="https://cbr.ru/gold")])])
        def fact(t):
            y=t["claims"][0]["label"]
            return dict(task=t["id"],index=1,read=True,correct=y=="supports",direct="supports",gold=y)
        tasks=[task(1,"supports"),task(2,"refutes"),task(3,"supports")]
        facts=list(map(fact,tasks))
        self.assertEqual(shared_page_pairs(tasks[:2],facts)["same_decisive"],1)
        self.assertEqual(shared_page_pairs(tasks,facts)["total"],0)
        self.assertEqual(shared_page_pairs(tasks,facts)["ambiguous"],1)

    def test_redirect_is_distinct_from_top5(self):
        e = dict(url="https://cbr.ru/gold", quote="Ключевая ставка", stance="refutes")
        gold = {"label":"refutes","evidence":[e,e]}
        read = dict(branch="yandex",operation="read",url="https://cbr.ru/alias",candidate_id=e["url"],
                    status="ok",excerpt_text="Ключевая  ставка")
        card = {"trace":[{"round":1,"steps":[read]}]}
        r, = source_path(gold,card)
        self.assertFalse(r["top5"])
        self.assertTrue(r["read"] and r["visible"])
        self.assertFalse(r["kept"])
