"""Paired bootstrap over whole test blocks, preserving seed pairing."""

from pathlib import Path
import csv, json, sys
import numpy as np
from collections import defaultdict


def read(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def compare(out, test):
    info = [
        r for r in json.loads((test / "index.json").read_text()) if r["split"] == "test"
    ]
    block = {r["trial"]: r["block"] for r in info}
    groups = sorted(set(block.values()))
    rng = np.random.default_rng(42)
    boot = rng.integers(len(groups), size=(20000, len(groups)))
    counts = np.array([list(block.values()).count(i) for i in groups])
    preds = defaultdict(dict)
    if (out / "predictions.csv").exists():
        target = {r["trial"]: r["source"] for r in info}
        for r in read(out / "predictions.csv"):
            if target[r["trial"]] == r["service"]:
                preds["fusion"][int(r["seed"]), r["trial"]] = float(r["top_weight"])
    else:
        for seed in [42, 43, 44]:
            for r in read(out / f"seed-{seed}/test_incidents.csv"):
                preds[r["method"]][seed, r["trial"]] = float(r["accuracy"])
    name = next(iter(preds))
    for seed in [42, 43, 44]:
        for r in read(test / f"seed-{seed}/test_incidents.csv"):
            if r["profile"] == "extended":
                preds[r["method"]][seed, r["trial"]] = float(r["accuracy"])

    def trial_scores(m):
        return np.array(
            [np.mean([preds[m][s, t] for s in [42, 43, 44]]) for t in block]
        )

    score = trial_scores(name)
    result = []
    for method in sorted(set(preds) - {name}, key=lambda m: -trial_scores(m).mean()):
        base = trial_scores(method)
        delta = (score - base) * 100
        totals = np.array(
            [delta[np.array(list(block.values())) == i].sum() for i in groups]
        )
        lo, hi = np.percentile(totals[boot].sum(1) / counts[boot].sum(1), [2.5, 97.5])
        print(method, round(delta.mean(), 3), round(lo, 3), round(hi, 3))
        result.append(
            dict(
                model=name,
                accuracy=score.mean(),
                baseline=method,
                baseline_accuracy=base.mean(),
                difference_pp=delta.mean(),
                low_pp=lo,
                high_pp=hi,
                blocks=len(groups),
            )
        )
    with (out / "comparison.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=result[0])
        writer.writeheader()
        writer.writerows(result)


if __name__ == "__main__":
    compare(*map(Path, sys.argv[1:]))
