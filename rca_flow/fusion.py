"""Regularized stacking on saved extended scores. No test data in fitting."""

import csv, json, sys, tempfile
from pathlib import Path
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "rca_ml_v2"))
from rca_bench.metrics import measures, ranking
from rca_bench.evaluate import table, save_json
from rca_bench.data import SERVICES
from collections import Counter
import statistics as st

METHODS = ["mlp", "lstm", "transformer", "graphsage", "gat", "graph_transformer"]
SEEDS = [42, 43, 44]


def read(folder, part):
    run = json.loads((folder / "run.json").read_text())
    assert (
        run["feature_policy"] == "application-telemetry-no-k6-v1"
        and run["seeds"] == SEEDS
    )
    items = [
        r for r in json.loads((folder / "index.json").read_text()) if r["split"] == part
    ]
    ids = [r["trial"] for r in items]
    assert len(set(ids)) == len(ids) == 108 and len({r["marker"] for r in items}) == 108
    x = torch.full((3, len(ids), 18, 6), torch.nan, dtype=torch.double)
    for k, s in enumerate(SEEDS):
        with (folder / f"seed-{s}" / f"{part}_predictions.csv").open() as f:
            for r in csv.DictReader(f):
                if r["profile"] != "extended":
                    continue
                idx = (
                    k,
                    ids.index(r["trial"]),
                    SERVICES.index(r["service"]),
                    METHODS.index(r["method"]),
                )
                assert torch.isnan(x[idx])
                x[idx] = float(r["score"])
    assert torch.isfinite(x).all()
    return x, items, run


def design(x):
    z = (x - x.mean(1, keepdim=True)) / x.std(1, keepdim=True).clamp_min(1e-6)
    p = z.softmax(1)
    # Soft consensus, relative support and separation from competitors.
    return torch.cat(
        [
            z,
            p * 4,
            (z - z.amax(1, keepdim=True)).clamp_min(-2),
            (z - z.mean(2, keepdim=True)).abs(),
            (x - x.amax(1, keepdim=True)).clamp_min(-4),
        ],
        2,
    )


def fit(x, y, lam):
    w = torch.zeros(x.size(-1), dtype=x.dtype, requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=100, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(x @ w, y) + lam * w.square().sum()
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach()


def train(x, items):
    y = torch.tensor([SERVICES.index(r["source"]) for r in items])
    # Whole reference blocks stay together, including all three seeds.
    folds = torch.tensor([r["block"] % 5 for r in items])
    X = torch.cat([design(a) for a in x])
    y, folds = y.repeat(3), folds.repeat(3)
    losses = {}
    for lam in (0.0001, 0.001, 0.01, 0.1, 1.0):
        total = 0.0
        for f in range(5):
            m = folds == f
            assert m.any()
            w = fit(X[~m], y[~m], lam)
            total += F.cross_entropy(X[m] @ w, y[m], reduction="sum").item()
        losses[lam] = total / len(y)
    lam = min(losses, key=losses.get)
    return fit(X, y, lam), lam, losses


def metrics(rows):
    a = Counter()
    b = Counter()
    tp = Counter()
    for r in rows:
        a[r["source"]] += 1
        tp[r["source"]] += r["accuracy"]
        b.update(r["votes"])
    return dict(
        accuracy=st.mean(r["accuracy"] for r in rows),
        macro_f1=st.mean(2 * tp[s] / (a[s] + b[s]) for s in a),
        mean_rank=st.mean(r["rank"] for r in rows),
        auroc=st.mean(r["auroc"] for r in rows),
    )


def main():
    torch.set_num_threads(1)
    base = ROOT / "results" / "rca_ml_v2"
    tr, te = (
        [Path(s).resolve() for s in sys.argv[1:]]
        if len(sys.argv) > 1
        else [base / "train-jh_55i6v", base / "test-cvdga4hr"]
    )
    val, items, run = read(tr, "validation")
    w, lam, losses = train(val, items)
    out = Path(tempfile.mkdtemp(prefix="fusion-", dir=ROOT / "results"))
    save_json(
        out / "fusion.json",
        dict(weights=w.tolist(), methods=METHODS, lambda_selected=lam, cv=losses),
    )
    x, test, other = read(te, "test")
    assert all(run[k] == other[k] for k in ("series", "version", "candidates"))
    assert not {r["marker"] for r in items} & {r["marker"] for r in test}
    result = []
    predictions = []
    for seed, values in zip(SEEDS, x):
        scores = design(values) @ w
        rows = []
        for info, v in zip(test, scores):
            order = ranking(SERVICES, v.tolist())
            stats, votes = measures(order, info["source"])
            rows.append(dict(**info, **stats, votes=votes))
            predictions.extend(dict(seed=seed, trial=info["trial"], **p) for p in order)
        for group in ("all", "outage", "delay", "signal"):
            sub = [
                r
                for r in rows
                if group == "all"
                or group == r["cohort"]
                or (group == "signal" and r["signal"] == "True")
            ]
            result.append(dict(group=group, seed=seed, n=len(sub), **metrics(sub)))
    table(out / "predictions.csv", predictions)
    table(out / "by_seed.csv", result)
    print(out)
    from compare import compare

    compare(out, te)
    for g in ("all", "outage", "delay", "signal"):
        print(g, st.mean(r["accuracy"] for r in result if r["group"] == g))


if __name__ == "__main__":
    main()
