import copy
import unittest
import numpy as np
from .audit import Audit, Stat
from .schema import SERVICES, classify
from .source import check_times, validate
from . import pack, model_input, step


def window(p95):
    return dict(
        nodes=[
            dict(
                service="frontend",
                p95_ms=p95,
                error_fraction=0.0,
                requests_per_second=10.0,
                pod_count=1,
                ready=True,
                cpu_cores=0.0,
                trace_activity={"SERVER": {"observed": 5}},
            ),
            dict(service="cart", p95_ms=None, trace_activity={}),
            dict(service="db", trace_activity={}),
        ],
        edges=[
            dict(
                caller="frontend",
                callee="cart",
                operation="get",
                kind="sync",
                observed_spans=1,
                p95_ms=2,
                server_p95_ms=1,
                in_baseline=True,
            )
        ],
        messaging=[],
    )


class Features(unittest.TestCase):
    def test_denominators(self):
        s = Stat()
        for row in (
            {"cpu_cores": 0.0},
            {},
            {"cpu_cores": None},
            {"cpu_cores": -1},
            {"pod_count": 0},
        ):
            s.add(classify(row, "cpu_cores"), row.get("cpu_cores"))
        self.assertEqual(s.row()["zero"], 1)
        self.assertEqual(s.row()["filled_pct"], 20)
        self.assertEqual(s.row()["applicable_pct"], 25)
        self.assertEqual(classify({"kind": "async"}, "server_p95_ms"), "na")
        self.assertEqual(classify({"ready": False}, "ready"), "valid")
        self.assertEqual(classify({"error_fraction": 1.1}, "error_fraction"), "invalid")

    def test_direction_sparse_parallel(self):
        now = window(12)
        now["edges"].extend(
            [
                dict(caller="frontend", callee="cart", kind="sync", operation="post", p95_ms=3),
                dict(caller="cart", callee="db", kind="client_only", operation="query", p95_ms=7),
                dict(
                    caller="cart",
                    callee="frontend",
                    kind="async",
                    operation="receive",
                    topic="orders",
                ),
                dict(caller="frontend", callee="payment", kind="failed_peer", operation="pay"),
                dict(
                    caller="frontend",
                    callee="payment",
                    kind="failed_normal_unique",
                    operation="other",
                ),
            ]
        )
        now["messaging"].append(
            dict(service="cart", kind="PRODUCER", topic="orders", observed_spans=2)
        )
        now["nodes"].append(dict(service="payment"))
        validate(now, "example")
        a = Audit()
        a.observe("train", "incident", now)
        self.assertEqual(a.presence["train", "incident", "incoming", "sync", "cart"], 1)
        raw = pack([window(4)] * 3, [window(8), now])
        view = model_input(raw)
        self.assertTrue(view["normal_adj"][0, 2])
        self.assertFalse(view["normal_adj"][2, 0])
        self.assertTrue(view["adj"][1, 2, 0])
        self.assertEqual(step(view, 0)["edge_index"].tolist(), [[0], [2]])
        self.assertEqual(step(view, 1)["edge_index"].shape, (2, 6))
        self.assertEqual(step(view, 1)["message_index"].tolist(), [2])
        self.assertEqual(step(view, 0)["message_attr"].shape[0], 0)
        self.assertEqual(raw["names"][-1], "db")
        self.assertTrue(np.isfinite(view["edge_attr"]).all())

    def test_no_label_or_future_normalization(self):
        normal = [window(i) for i in [3, 4, 5]]
        inc = [window(7), window(500)]
        raw = pack(normal, inc)
        hacked = copy.deepcopy(inc)
        hacked[0].update(source="cart", scenario="cart.outage", status="review", phase="incident")
        hacked[1]["nodes"][0]["p95_ms"] = 0.0
        other = pack(normal, hacked)
        np.testing.assert_equal(raw["node_z"][0], other["node_z"][0])
        self.assertEqual(raw["node_z"][0, 0, 0], 3.0)
        self.assertTrue(np.isnan(raw["node_raw"][0, 2, 0]))
        self.assertEqual(raw["node_raw"][0, 0, 1], 0.0)
        x = model_input(raw)
        self.assertFalse(x["x_valid"][0, 2, 0])
        self.assertTrue(x["x_valid"][0, 0, 1])
        self.assertNotIn("log.pod_count", x["x_fields"])
        self.assertNotIn("log.ready", x["x_fields"])
        self.assertIn("log.pod_count", model_input(raw, "with_pods")["x_fields"])
        self.assertEqual(model_input(raw, "red")["x"].shape, (2, len(SERVICES) + 1, 3))

    def test_empty_graph_and_short_history(self):
        blank = window(0)
        blank["edges"] = []
        raw = pack([blank] * 2, [blank])
        self.assertTrue(np.isnan(raw["node_z"]).all())
        v = step(model_input(raw), 0)
        self.assertEqual(v["edge_index"].shape, (2, 0))
        self.assertTrue(np.isfinite(v["x"]).all())

    def test_overlap_duplicate(self):
        with self.assertRaises(ValueError):
            check_times([(0, 20, "train", "A", "normal"), (5, 25, "test", "B", "normal")])
        r = window(1)
        r["edges"] *= 2
        with self.assertRaises(ValueError):
            validate(r, "test")


if __name__ == "__main__":
    unittest.main()
