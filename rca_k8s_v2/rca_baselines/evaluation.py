"""Evaluate a complete service ranking once per held-out incident."""

from collections import Counter
import math
from statistics import mean, median
from time import perf_counter_ns
from .methods import score


def timed(name, model, obs, repeats):
    score(name, model, obs)
    ms = []
    for _ in range(repeats):
        start = perf_counter_ns()
        scores = score(name, model, obs)
        ms.append((perf_counter_ns() - start) / 1e6)
    return scores, median(ms)


def ranking(names, scores):
    valid = [math.isfinite(v) for v in scores]
    values = [v if ok else -math.inf for v, ok in zip(scores, valid)]
    result = []
    for i in sorted(range(len(names)), key=lambda i: (-values[i], names[i])):
        better = sum(x > values[i] for x in values)
        ties = values.count(values[i])
        rank = better + (ties + 1) / 2 if any(valid) else len(names) + 1
        result.append(
            dict(
                service=names[i],
                score=scores[i] if valid[i] else None,
                rank=rank,
                top_weight=1 / ties if not better and valid[i] else 0.0,
            )
        )
    return result


def measures(order, source):
    true = next(r for r in order if r["service"] == source)
    preds = {r["service"]: r["top_weight"] for r in order if r["top_weight"]}
    # AUROC among candidates, one positive; half credit to ties.
    auc = mean(
        1.0 if true["rank"] < r["rank"] else 0.5 if true["rank"] == r["rank"] else 0.0
        for r in order
        if r["service"] != source
    )
    return dict(accuracy=preds.get(source, 0.0), rank=true["rank"], auroc=auc), preds


def summary(results):
    support = Counter()
    predicted = Counter()
    tp = Counter()
    for r in results:
        y = r["source"]
        support[y] += 1
        predicted.update(r["votes"])
        tp[y] += r["accuracy"]
    f1 = mean(2 * tp[y] / (support[y] + predicted[y]) for y in support)
    return dict(
        accuracy=mean(r["accuracy"] for r in results),
        macro_f1=f1,
        auroc=mean(r["auroc"] for r in results),
        mean_rank=mean(r["rank"] for r in results),
        median_ms=median(r["ms"] for r in results),
    )
