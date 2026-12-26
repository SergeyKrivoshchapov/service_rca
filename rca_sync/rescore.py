"""Recompute both candidate policies from frozen logits. No model is loaded."""

from pathlib import Path
import math, sys, csv, tempfile, json, argparse
from collections import Counter, defaultdict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "rca_ml_v2"))
from aggregate import aggregate
from rca_bench.metrics import ranking, measures, summary
from rca_features.schema import SERVICES

BASE = ROOT / "results/flow-v2-zrpzyrb2"
KEEP = tuple(s for s in SERVICES if s not in ("accounting", "fraud-detection"))
SEEDS = (42, 43, 44)


def ensure(cond, msg):
    if not cond:
        raise ValueError(msg)


def readrows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def save(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def output():
    d = ROOT / "results"
    d.mkdir(exist_ok=True)
    return Path(tempfile.mkdtemp(prefix="sync-", dir=d))


def gather(folder, seed, local=False):
    d = folder / f"seed-{seed}"
    rows = {}
    scores = defaultdict(dict)
    for r in readrows(d / "test_incidents.csv"):
        if r["source"] not in KEEP or r["profile"] not in (
            "extended",
            "extended_v2",
            "local_only",
        ):
            continue
        key = r["method"], r["profile"], r["trial"]
        ensure(key not in rows, str(key))
        rows[key] = r
    for p in readrows(d / "test_predictions.csv"):
        k = p["method"], p["profile"], p["trial"]
        if k not in rows:
            continue
        name = p["service"]
        ensure(name not in scores[k], str(k))
        scores[k][name] = float(p["score"])
    groups = defaultdict(list)
    for k, r in rows.items():
        name, profile, trial = k
        s = scores[k]
        ensure(
            set(s) == set(SERVICES) and all(math.isfinite(x) for x in s.values()),
            str(k),
        )
        ensure(
            math.isclose(
                float(r["accuracy"]),
                measures(ranking(SERVICES, [s[x] for x in SERVICES]), r["source"])[0][
                    "accuracy"
                ],
            ),
            str(k),
        )
        groups[name, profile].append((r, s))
    ensure(groups, "Нет прогнозов")
    return groups


def show(rows):
    print(
        f"{'Метод':21} {'Вход':15} {'Accuracy':>9} {'Macro-F1':>9} {'AUROC':>8} {'Место':>7} {'мс':>8}"
    )
    for r in sorted(rows, key=lambda a: -a["accuracy"]):
        print(
            f"{r['method']:21} {r['profile']:15} {r['accuracy']:9.2%} {r['macro_f1']:9.4f} {r['auroc']:8.4f} {r['mean_rank']:7.2f} {r['median_ms']:8.4f}"
        )


def score(base, out, local=None):
    combined = []
    detail = []
    expected = None
    sets = None
    for seed in SEEDS:
        groups = gather(base, seed)
        if local:
            extra = gather(local, seed, True)
            ensure(
                set(extra)
                == {(k, "local_only") for k in ("mlp", "lstm", "transformer")},
                "Проверьте локальные модели",
            )
            groups.update(extra)
        if sets is None:
            sets = set(groups)
        ensure(sets == set(groups), "Разные методы по seed")
        for (m, profile), entries in groups.items():
            meta = {
                (r["trial"], r["source"], r["cohort"], r["variant"], r["signal"])
                for r, _ in entries
            }
            if expected is None:
                expected = meta
            ensure(
                meta == expected
                and len(meta) == len(entries) == 96
                and Counter((r["source"], r["cohort"]) for r, _ in entries)
                == Counter({(s, f): 3 for s in KEEP for f in ("outage", "delay")}),
                "Требуется один и тот же набор из 96 опытов",
            )
            for candidates in (SERVICES, KEEP):
                n = len(candidates)
                sample = []
                for r, logits in entries:
                    order = ranking(candidates, [logits[s] for s in candidates])
                    res, votes = measures(order, r["source"])
                    item = dict(
                        seed=seed,
                        method=m,
                        profile=profile,
                        candidates=n,
                        trial=r["trial"],
                        source=r["source"],
                        cohort=r["cohort"],
                        variant=r["variant"],
                        signal=r["signal"],
                        ms=float(r["ms"]),
                        **res,
                    )
                    detail.append(item)
                    sample.append(dict(**item, votes=votes))
                for g in ("all", "delay", "outage", "signal"):
                    subset = [
                        r
                        for r in sample
                        if g == "all"
                        or r["cohort"] == g
                        or (g == "signal" and r["signal"] == "True")
                    ]
                    if subset:
                        combined.append(
                            dict(
                                seed=seed,
                                split="test" + str(n),
                                group=g,
                                method=m,
                                profile=profile,
                                n=len(subset),
                                **summary(subset),
                            )
                        )
    totals = aggregate(combined)
    save(out / "summary.csv", totals)
    save(out / "by_seed.csv", combined)
    save(out / "incidents.csv", detail)
    for n in (16, 18):
        print(f"\nTEST · 96 опытов · {n} кандидатов")
        show(
            [r for r in totals if r["group"] == "all" and r["split"] == "test" + str(n)]
        )
    print("Результаты", out, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, default=BASE)
    a = p.parse_args()
    score(a.base, output())
