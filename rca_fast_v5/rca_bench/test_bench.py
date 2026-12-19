import copy
import unittest
import numpy as np
import torch

from rca_features import pack, SERVICES
from .data import convert, Case, batch, PROFILES, T, N
from .net import classic, Ranker, NEURAL
from .metrics import ranking, measures, summary


def make(extra=True):
    nodes = [
        dict(
            service=s,
            p95_ms=1.0,
            requests_per_second=5.0,
            error_fraction=0.0,
            ready=True,
            pod_count=1,
            restarts=3,
            cpu_cores=0.05,
            memory_bytes=1e6,
        )
        for s in SERVICES
    ]
    if extra:
        nodes.append(dict(service="db"))
    edge = dict(caller="frontend", callee="cart", operation="get", kind="sync", p95_ms=4.0)
    normal = dict(nodes=nodes, edges=[edge], messaging=[])
    inc = copy.deepcopy(normal)
    inc["nodes"][2]["p95_ms"] = 16.0
    inc["nodes"][0]["requests_per_second"] = 3.0
    inc["edges"][0]["p95_ms"] = 100.0
    inc["edges"].append(dict(edge, operation="other", kind="async", p95_ms=800.0))
    inc["messaging"].append(
        dict(service="accounting", kind="CONSUMER", topic="orders", observed_spans=5)
    )
    return pack([normal] * 21, [inc] + [normal] * 8)


class Baselines(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_classic(self):
        raw, _, _ = convert(make())
        self.assertAlmostEqual(classic("max_deviation", raw)[0].item(), 20.0)
        self.assertAlmostEqual(classic("max_deviation", raw)[2].item(), 15.0)
        slow = classic("slow_calls", raw)
        self.assertAlmostEqual(slow[2].item(), 96.0)
        self.assertTrue(torch.isnan(slow[0]))

    def test_ablations(self):
        a, b = make(), make()
        for col in ["cpu_cores", "memory_bytes", "ready", "pod_count", "restarts"]:
            j = list(a["node_fields"]).index(col)
            b["node_raw"][0, 0, j] = 100.0
        _, inputs, schema = convert(a)
        _, changed, _ = convert(b)
        for profile in PROFILES:
            self.assertEqual(inputs[profile].x.shape[-1], len(schema[profile]["x"]))
            self.assertEqual(inputs[profile].attr.shape[-1], len(schema[profile]["edge"]))
            self.assertEqual(
                torch.equal(inputs[profile].x, changed[profile].x), profile != "resources"
            )
            self.assertFalse(
                any(
                    f in schema[profile]["x"]
                    for f in ["log.ready", "log.pod_count", "log.restarts"]
                )
            )
        self.assertEqual(inputs["extended"].links.shape[1], 10)
        self.assertEqual(inputs["red"].links.shape[1], 9)
        self.assertTrue((inputs["extended"].links % T == 0).all(0).sum() == 2)

    def test_batches_do_not_mix_graphs(self):
        cases = []
        for i in [True, False]:
            raw, views, _ = convert(make(i))
            cases.append(Case({"target": 2}, raw, views))
        for p in PROFILES:
            b, y = batch(cases, p)
            boundary = (N + 1) * T
            self.assertTrue(torch.equal(b.links[0] < boundary, b.links[1] < boundary))
            self.assertTrue(torch.equal(b.links[0] % T, b.links[1] % T))
            self.assertEqual(y.tolist(), [2, 2])
            for method in NEURAL:
                torch.manual_seed(7)
                m = Ranker(method, b.x.shape[-1], b.attr.shape[-1]).eval()
                with torch.no_grad():
                    together = m(b)
                    separate = torch.cat([m(case.inputs[p]) for case in cases])
                    self.assertEqual(together.shape, (2, N))
                    torch.testing.assert_close(together, separate, rtol=1e-4, atol=1e-5)

    def test_edge_and_message_use(self):
        d = make()
        _, v, s = convert(d)
        msg = s["extended"]["x"].index("messaging.log.observed_spans")
        self.assertGreater(v["extended"].x[SERVICES.index("accounting"), 0, msg], 0.0)
        b = v["extended"]
        for method in ["graphsage", "gat"]:
            torch.manual_seed(17)
            model = Ranker(method, b.x.shape[-1], b.attr.shape[-1])
            altered = copy.deepcopy(b)
            altered.attr.zero_()
            self.assertFalse(torch.allclose(model(b), model(altered)))

    def test_ties(self):
        order = ranking(["a", "b", "c"], [3.0, 3.0, 1.0])
        metrics, votes = measures(order, "a")
        self.assertEqual(metrics, dict(accuracy=0.5, rank=1.5, auroc=0.75))
        result = summary([dict(source="a", votes=votes, ms=0.1, **metrics)])
        self.assertAlmostEqual(result["macro_f1"], 2.0 / 3)
        none = ranking(["a", "b"], [np.nan, np.nan])
        self.assertEqual(measures(none, "b")[0], dict(accuracy=0.0, rank=3, auroc=0.5))

    def test_empty(self):
        row = {"nodes": [{"service": s} for s in SERVICES], "edges": [], "messaging": []}
        raw, inputs, _ = convert(pack([row] * 21, [row] * 9))
        self.assertTrue(torch.isnan(classic("slow_calls", raw)).all())
        self.assertTrue(torch.isnan(classic("max_deviation", raw)).all())
        for b in inputs.values():
            for method in NEURAL:
                model = Ranker(method, b.x.shape[-1], b.attr.shape[-1])
                self.assertTrue(model(b).isfinite().all())


if __name__ == "__main__":
    unittest.main()
