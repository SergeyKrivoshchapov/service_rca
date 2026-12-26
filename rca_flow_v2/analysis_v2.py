import numpy as np
from rca_bench.data import read_csv
from rca_bench.evaluate import table


def compare(out, part, cases, seeds, methods, totals):
    # Average seeds inside each incident before sampling blocks.
    index = {c.info["trial"]: i for i, c in enumerate(cases)}
    blocks = np.array([c.info["block"] for c in cases])
    y = np.zeros((len(cases), len(methods), 3))
    for seed in seeds:
        rows = read_csv(out / f"seed-{seed}" / (part + "_incidents.csv"))
        for r in rows:
            y[index[r["trial"]], methods.index(r["method"])] += np.array(
                [float(r[k]) for k in ("accuracy", "rank", "auroc")]
            ) / len(seeds)
    results = []
    groups = []
    for field in ("cohort", "source", "variant", "signal", "status"):
        for val in sorted({c.info[field] for c in cases}):
            use = [c.info[field] == val for c in cases]
            for i, m in enumerate(methods):
                a, r, u = y[use, i].mean(0)
                groups.append(
                    dict(
                        field=field,
                        value=val,
                        n=sum(use),
                        method=m,
                        accuracy=a,
                        mean_rank=r,
                        auroc=u,
                    )
                )
    table(out / (part + "_groups.csv"), groups)
    for g in ("all", "outage", "delay", "signal"):
        use = np.array(
            [
                g == "all"
                or c.info["cohort"] == g
                or (g == "signal" and c.info["signal"] == "True")
                for c in cases
            ]
        )
        if not use.any():
            continue
        keys = np.unique(blocks[use])
        rng = np.random.default_rng(42)
        w = rng.multinomial(len(keys), np.ones(len(keys)) / len(keys), 10000) @ (
            keys[:, None] == blocks[use]
        )
        w = w / w.sum(1, keepdims=True)
        diff = (y[use, 0:1, 0] - y[use, :, 0]) * 100
        intervals = np.percentile(w @ diff, [2.5, 97.5], axis=0)
        ref = {r["method"]: r for r in totals if r["group"] == g}
        for j, m in enumerate(methods[1:], 1):
            delta = {
                k: ref[methods[0]][k] - ref[m][k]
                for k in ["macro_f1", "auroc", "mean_rank", "median_ms"]
            }
            results.append(
                dict(
                    group=g,
                    vs=m,
                    accuracy_pp=diff[:, j].mean(),
                    lo=intervals[0, j],
                    hi=intervals[1, j],
                    **delta,
                )
            )
    table(out / (part + "_paired.csv"), results)
