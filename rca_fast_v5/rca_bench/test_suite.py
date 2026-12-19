import json, tempfile, unittest
from datetime import datetime, timezone
from pathlib import Path
import torch
from .test_bench import make
from .data import Case, convert, batch, N
from .models import microrank as mr, diagfusion_otel as diag
from .net import classic, Ranker
from .modalities import log_features
from .robustness import mask_case
from .__main__ import aggregate
from .train import train


def example():
    raw, views, schema = convert(make())
    c = Case(dict(target=2, cohort="delay"), raw, views)
    c.events = [[10, "frontend", "M:p95_ms+"], [12, "cart", "L:warn"], [24, "cart", "T:f>c"]]
    return c, schema


class Suite(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_micro(self):
        ts = lambda s: datetime.fromtimestamp(s, timezone.utc).isoformat()
        meta = dict(baseline_start=ts(1), baseline_end=ts(120), start=ts(121), end=ts(181))
        spans = []

        def add(t, child, duration=10):
            for name, parent, offset in [("frontend", "", 0), (child, "f", 1)]:
                spans.append(
                    dict(
                        trace_id=str(t),
                        span_id=name[0],
                        parent=parent,
                        service=name,
                        operation="get",
                        start_ns=t * 10**9 + offset * 10**6,
                        end_ns=t * 10**9 + (duration - offset) * 10**6,
                    )
                )

        add(2, "cart")
        add(5, "ad")
        add(130, "ad")
        add(140, "cart", 190)
        add(153, "cart", 120)
        add(168, "email")
        add(180, "cart", 1100)
        spans.append(dict(spans[0], trace_id="broken", parent="missing"))
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "spans.jsonl"
            p.write_text("".join(json.dumps(s) + "\n" for s in spans))
            case, _ = example()
            case.raw.micro, stats = mr.prepare(p, meta)
        self.assertEqual(
            stats,
            dict(
                reference=2,
                regular=1,
                abnormal=2,
                broken=1,
                unknown_operation=1,
                outside_or_crossing=1,
            ),
        )
        s = mr.score(case.raw)
        self.assertTrue(s[2] > s[0])
        case.raw.micro = (None, case.raw.micro[1])
        self.assertTrue(mr.score(case.raw).isnan().all())

    def test_parallel(self):
        span = lambda a, b: dict(start_ns=a * 10**6, end_ns=b * 10**6)
        self.assertEqual(mr.exclusive(span(0, 100), [span(10, 60), span(30, 80)]), 30.0)

    def test_random(self):
        c, _ = example()
        p = classic("random_walk", c.raw)
        self.assertAlmostEqual(float(p.sum()), 1.0)
        self.assertGreater(p[2], 0)

    def test_log_windows(self):
        events = [
            dict(service="cart", time_ns=t * 10**9, template="xyz", severity="INFO")
            for t in (0, 4, 19)
        ]
        x, rows = log_features([], events, 0, N)
        self.assertEqual(len(rows), 3)
        self.assertEqual(x[2, :, 0].expm1().round().tolist(), [1, 1, 1, 0, 0, 0, 0, 0, 1])

    def test_mask(self):
        c, schema = example()
        hidden = mask_case(c, schema, [0, 2])
        self.assertTrue(hidden.raw.red[:, 0].isnan().all())
        self.assertTrue(hidden.raw.red[:, 3].isfinite().all())
        for p in schema:
            self.assertTrue(torch.equal(c.inputs[p].attr, hidden.inputs[p].attr))
        self.assertEqual(hidden.inputs["red"].x[:3:2].abs().sum(), 0)
        self.assertGreater(c.inputs["red"].x[2].abs().sum(), 0)

    def test_vocabulary_and_heads(self):
        tr, _ = example()
        test, _ = example()
        test.events.append([30, "cart", "L:unseen"])
        vocab = diag.fit_vocab([tr])
        self.assertNotIn("L:unseen", vocab["words"])
        w = diag.supervised_embedding([tr], vocab, 16)
        diag.encode(test, vocab)
        model = Ranker("diagfusion_otel", len(vocab["words"]), 0)
        model.embedding.weight.copy_(w)
        b, y = batch([tr, test], "events")
        self.assertEqual(model.both(b)[1].shape, (2, 2))
        torch.testing.assert_close(model(b)[0], model(test.inputs["events"])[0])
        train(model, (b, y), (b, y), 2, torch.tensor([1, 1]))
        self.assertIsNotNone(model.fault.weight.grad)
        self.assertTrue(model(b).isfinite().all())

    def test_graph_edge_conditioning(self):
        c, _ = example()
        b = c.inputs["extended"]
        model = Ranker("graph_transformer", b.x.shape[-1], b.attr.shape[-1])
        scores = model(b)
        b.attr.zero_()
        self.assertFalse(torch.allclose(scores, model(b)))

    def test_aggregate(self):
        a = dict(split="test", group="all", method="m", profile="red", n=36, accuracy=0.25)
        b = dict(a, accuracy=0.75)
        self.assertEqual(aggregate([a, b])[0]["accuracy"], 0.5)
