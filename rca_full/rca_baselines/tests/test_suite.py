import csv
from contextlib import redirect_stdout
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import torch

from rca_baselines import data, methods, evaluation
from rca_baselines.__main__ import main
from rca_baselines.features import Observation, prepare

torch.set_num_threads(1)
ALL = methods.DEFAULT + methods.EXTRA


def iso(t):
    return datetime.fromtimestamp(1700000000 + t, timezone.utc).isoformat()


def sample(t, source=None):
    nodes = []
    for n in ("frontend", "catalog", "payment", "db"):
        nodes.append(
            dict(
                service=n,
                p95_ms=None if n == "db" else 60 if n == source else 10,
                requests_per_second=None if n == "db" else 10,
                error_fraction=None if n == "db" else 0,
            )
        )
    edges = [
        dict(
            caller=u,
            callee=v,
            kind=k,
            operation="get",
            p95_ms=120 if v == source else 5,
        )
        for u, v, k in (
            ("frontend", "catalog", "sync"),
            ("frontend", "payment", "sync"),
            ("catalog", "db", "client_only"),
            ("payment", "db", "async"),
        )
    ]
    return dict(
        window_start_utc=iso(t),
        window_end_utc=iso(t + 120),
        nodes=nodes,
        edges=edges,
        messaging=[],
    )


def fixture(path, base=0, n=4):
    path.mkdir()
    normal = [sample(base + i * 60) for i in range(5)]
    labels = []
    snaps = []

    def add(trial, r, phase, src="", status="reference"):
        k = len(labels) + 1
        snaps.append(dict(id=k, **r))
        labels.append(
            dict(
                id=k,
                trial=trial,
                reference="ref",
                phase=phase,
                source=src,
                status=status,
                scenario="test" if src else "",
                variant="on",
                cohort="single",
            )
        )

    for s in normal:
        add("ref", s, "normal")
    for i in range(n):
        src = ("catalog", "payment")[i % 2]
        trial = f"{i:04d}/try-1"
        t = base + 500 + i * 350
        incident = [sample(t + j * 60, src) for j in range(2)]
        for s in incident:
            add(trial, s, "incident", src, "review" if i == 1 else "captured")
        add(trial, sample(t + 180, "frontend"), "recovery", status="captured")
        folder = path / trial / "combined/dataset"
        folder.mkdir(parents=True)
        (folder / "snapshots.jsonl").write_text(
            "".join(
                json.dumps(dict(phase=phase, **r)) + "\n"
                for phase, block in [("normal", normal), ("incident", incident)]
                for r in block
            )
        )
    add("ambiguous", sample(base + 9000), "incident", "", "review")
    add("missing", sample(base + 9400), "incident", "catalog", "incomplete")
    (path / "dataset.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in reversed(snaps))
    )
    with (path / "labels.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=labels[0].keys())
        w.writeheader()
        w.writerows(labels)
    return path


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


class Suite(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.p = fixture(self.root / "first")
        self.cases, self.excluded = data.load([self.p])
        self.obs = self.cases[0].obs

    def cli(self, *args):
        with patch.object(sys, "argv", ["rca", *map(str, args)]), redirect_stdout(
            io.StringIO()
        ):
            main()

    def test_quality(self):
        self.assertEqual(len(self.cases), 4)
        self.assertEqual(len(self.excluded), 2)
        self.assertEqual(len(data.load([self.p], captured_only=True)[0]), 3)
        self.assertEqual(len(data.load([self.p], steps=3)[0]), 0)

    def test_reference_scores(self):
        scores = methods.max_deviation(self.obs)
        self.assertEqual(scores[self.cases[0].target], 50)
        self.assertTrue(scores[self.obs.names.index("db")].isnan())
        self.assertEqual(
            methods.classic("slow_calls", self.obs)[self.cases[0].target], 115
        )
        self.assertEqual(len(self.obs.names), 4)
        self.assertEqual(self.obs.adj.sum(), 4)
        self.assertTrue(
            torch.allclose(
                methods.random_walk(self.obs).sum(),
                torch.tensor(1.0, dtype=torch.double),
            )
        )

    def test_three_signals_and_missing(self):
        obs = self.obs
        obs.z.zero_()
        obs.z[0, 0, 2] = -12
        obs.z[1, 1, 1] = 7
        obs.z[2, 0, 0] = -5
        obs.z[3, 1, 2] = 4
        self.assertEqual(methods.max_deviation(obs).tolist(), [12, 7, 0, 4])
        obs.z.fill_(float("nan"))
        for name in ALL:
            net = None if name in methods.CLASSICAL else methods.Scorer(name, 2).eval()
            scores = methods.score(name, net, obs)
            self.assertEqual(len(scores), 4)
            if net:
                self.assertTrue(torch.isfinite(torch.tensor(scores)).all())

    def test_equal_and_unavailable(self):
        order = evaluation.ranking(["a", "b", "c"], [3, 3, float("nan")])
        metrics, votes = evaluation.measures(order, "a")
        self.assertEqual(metrics, dict(accuracy=0.5, rank=1.5, auroc=0.75))
        self.assertEqual(votes, {"a": 0.5, "b": 0.5})
        order = evaluation.ranking(["a", "b"], [float("nan")] * 2)
        self.assertEqual(
            evaluation.measures(order, "a")[0], dict(accuracy=0.0, rank=3, auroc=0.5)
        )

    def test_f1(self):
        rows = []
        for y in ("a", "b"):
            m, v = evaluation.measures(evaluation.ranking(["a", "b"], [1, 0]), y)
            rows.append(dict(**m, source=y, votes=v, ms=1))
        self.assertAlmostEqual(evaluation.summary(rows)["macro_f1"], 1 / 3)

    def test_permutation_and_learning(self):
        obs = self.obs
        p = torch.tensor([2, 0, 3, 1])
        other = Observation(
            tuple(obs.names[j] for j in p), obs.z[p], obs.adj[p][:, p], obs.slow[p]
        )
        for method in ALL:
            with self.subTest(method=method):
                model = None
                if method not in methods.CLASSICAL:
                    model, loss = methods.fit(method, self.cases, 2, 20, 42)
                    self.assertLess(loss[-1], loss[0])
                ref = torch.tensor(methods.score(method, model, obs))
                changed = torch.tensor(methods.score(method, model, other))
                torch.testing.assert_close(changed, ref[p], equal_nan=True)

    def test_graph_sensitive(self):
        obs = self.obs
        other = Observation(obs.names, obs.z, obs.adj.T, obs.slow)
        for method in ("graphsage", "gat", "mlp", "lstm", "transformer", "random_walk"):
            torch.manual_seed(7)
            model = (
                methods.Scorer(method, 2).eval() if method != "random_walk" else None
            )
            self.assertEqual(
                methods.score(method, model, obs)
                == methods.score(method, model, other),
                method in ("mlp", "lstm", "transformer"),
            )

    def test_holdout_and_leakage(self):
        second = fixture(self.root / "second", 12000)
        args = [
            "evaluate",
            self.p,
            second,
            "--holdout",
            "second",
            "--epochs",
            3,
            "--timing",
            1,
        ]
        a, b = self.root / "a", self.root / "b"
        self.cli(*args, "--out", a)
        f = second / "labels.csv"
        f.write_text(f.read_text().replace(",catalog,", ",payment,"))
        f = second / "dataset.jsonl"
        rows = list(data.rows(f))
        for r in rows:
            if r["id"] in (8, 11, 14, 17):
                r["nodes"] = []
                r["edges"] = []
        f.write_text("".join(json.dumps(r) + "\n" for r in rows))
        self.cli(*args, "--out", b)
        self.assertEqual(
            (a / "predictions.csv").read_bytes(), (b / "predictions.csv").read_bytes()
        )
        self.assertEqual(len(read(a / "summary.csv")), 6)
        self.assertEqual(len(read(a / "incidents.csv")), 24)

    def test_pilot(self):
        for train, test in data.folds(self.cases):
            self.assertEqual(len(test), 1)
            self.assertNotIn(test[0].uid, [c.uid for c in train])
        self.cli(
            "evaluate",
            self.p,
            "--out",
            self.root / "pilot",
            "--epochs",
            2,
            "--timing",
            1,
        )
        self.assertEqual(len(read(self.root / "pilot/predictions.csv")), 4 * 4 * 6)

    def test_duplicate_batch(self):
        with self.assertRaises(ValueError):
            data.load([self.p, fixture(self.root / "copy")])

    def test_checkpoint_predict(self):
        models = self.root / "models"
        out = self.root / "pred"
        self.cli("train", self.p, "--out", models, "--methods", *ALL, "--epochs", 3)
        self.cli("predict", models, self.p / "0000/try-1", "--out", out, "--timing", 2)
        self.assertEqual(len(read(out / "predictions.csv")), 4 * len(ALL))

    def test_overlap(self):
        with self.assertRaises(ValueError):
            prepare([sample(0), sample(60), sample(120)], [sample(180), sample(240)], 2)
