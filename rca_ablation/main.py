"""Offline input ablation for service_rca. All old runs are read-only."""

from pathlib import Path
import argparse, tempfile, sys
from functools import lru_cache
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(ROOT / x) for x in ("rca_flow_v2", "rca_sync", "rca_ml_v2", "rca_flow", "")
]
import torch, numpy as np
import run as v
import rescore as rs
from rca_bench.evaluate import timed, table, save_json
from rca_bench.metrics import ranking, measures, summary
from rca_bench.modalities import LOG_FIELDS
from rca_features.schema import SPAN
from rca_bench.data import Inputs, Case, sha, require, SERVICES
from ingest import read
from aggregate import aggregate

GRAPH = ("graphsage", "gat", "graph_transformer", "flow_v1", "flow_v2", "flow_v2_ce")
PLAIN = ("mlp", "lstm", "transformer")
FULL = v.PROFILE
RAW = "edges_only"
SAME = "same_nodes"
KEEP = rs.KEEP
R = ROOT / "results"
N = len(SERVICES)


def select(schema):
    fields = [
        "p95_ms",
        "error_fraction",
        "requests_per_second",
        "p50_ms",
        "p99_ms",
        "restarts",
        "pod_count",
        "ready",
    ]
    fields += ["trace." + k + "." + f for k in ("SERVER", "INTERNAL") for f in SPAN]
    names = (
        {p + "." + f for p in ("log", "z", "coarse") for f in fields}
        | set(LOG_FIELDS)
        | {"coarse.has_server_metrics"}
    )
    names |= {"valid." + f for f in names}
    require(names <= set(schema["x"]), str(names - set(schema["x"])))
    return [i for i, f in enumerate(schema["x"]) if f in names]


def layout(s, p):
    require(p in (RAW, SAME), p)
    return dict(
        x=[s["x"][i] for i in select(s)] if p == RAW else s["x"], edge=s["edge"]
    )


@lru_cache(None)
def dense(t):
    # Constant routing, no actual caller, callee, operation or edge counts.
    pairs = torch.where(~torch.eye(N, dtype=torch.bool))
    return (torch.stack(pairs)[:, :, None] * t + torch.arange(t)).reshape(2, -1)


def project(case, s, p):
    b = case.inputs[FULL]
    if p == RAW:
        z = Inputs(b.x[:, :, select(s)], b.links, b.attr, b.candidates)
        z.ops = b.ops
        z.calls = b.calls[:0]
        z.logs = b.logs
    else:
        require(p == SAME and torch.equal(b.candidates, torch.arange(N)[None]), p)
        t = b.x.size(1)
        links = dense(t)
        z = Inputs(
            b.x[:N],
            links,
            b.attr.new_zeros(1, b.attr.size(1)).expand(links.size(1), -1),
            b.candidates,
        )
        z.ops = b.ops.new_zeros(links.size(1))
        z.calls = b.calls[b.calls[:, 0] < N * t]
        z.logs = b.logs[b.logs[:, 0] < N * t]
    return Case(case.info, None, {FULL: z})


def match(cases, folders, part):
    old = read(folders[1] / (part + "_index.json"))
    require(
        [c.info["marker"] for c in cases] == [i["marker"] for i in old],
        part + " local_only",
    )
    if part == "test":
        ids = {
            r["trial"]: r["marker"]
            for r in rs.readrows(folders[0] / "test_coverage.csv")
        }
        require(
            all(ids.get(c.info["trial"]) == c.info["marker"] for c in cases),
            "test extended_v2",
        )


def frozen(folders, seed):
    data = rs.gather(folders[0], seed)
    data.update(rs.gather(folders[1] / "local", seed))
    return {
        (m, p): data[m, p]
        for p, methods in [(FULL, GRAPH + PLAIN), ("local_only", PLAIN)]
        for m in methods
    }


def verify_rows(entries, meta):
    require(
        len(entries) == len(meta) and {r["trial"] for r, _ in entries} == set(meta),
        "Различаются опыты",
    )
    for r, scores in entries:
        require(
            all(
                str(meta[r["trial"]][k]) == str(r[k])
                for k in ("source", "signal", "variant", "cohort", "status")
            ),
            r["trial"],
        )
        require(set(scores) >= set(KEEP), "Пропущены кандидаты")


def selected(row, g):
    return (
        g == "all" or row["cohort"] == g or (g == "signal" and row["signal"] == "True")
    )


GROUPS = ("all", "delay", "outage", "signal")


def measure(seed, key, entries, meta, summary_rows, detail, predictions):
    m, p = key
    verify_rows(entries, meta)
    samples = []
    for r, s in entries:
        order = ranking(KEEP, [s[x] for x in KEEP])
        res, votes = measures(order, r["source"])
        header = dict(seed=seed, method=m, profile=p, trial=r["trial"])
        predictions.extend(dict(**header, **a) for a in order)
        item = dict(
            **header,
            block=meta[r["trial"]]["block"],
            ms=float(r["ms"]),
            **{k: r[k] for k in ("source", "cohort", "variant", "signal", "status")},
            **res,
        )
        detail.append(item)
        samples.append(dict(**item, votes=votes))
    for g in GROUPS:
        sub = [x for x in samples if selected(x, g)]
        if sub:
            summary_rows.append(
                dict(
                    seed=seed,
                    split="test16",
                    group=g,
                    method=m,
                    profile=p,
                    n=len(sub),
                    **summary(sub),
                )
            )


def paired(detail, meta):
    index = {k: i for i, k in enumerate(meta)}
    values = {}
    for r in detail:
        a = values.setdefault((r["method"], r["profile"]), np.zeros(len(index)))
        a[index[r["trial"]]] += r["accuracy"] / len(v.SEEDS)
    rows = []
    for g in GROUPS:
        ids = [t for t, r in meta.items() if selected(r, g)]
        if not ids:
            continue
        blocks = np.array([meta[t]["block"] for t in ids])
        keys = np.unique(blocks)
        w = np.random.default_rng(42).multinomial(
            len(keys), np.ones(len(keys)) / len(keys), 10000
        ) @ (keys[:, None] == blocks)
        w = w / w.sum(1, keepdims=True)
        pairs = [
            ((m, a), (m, b))
            for m in GRAPH
            for a, b in [(FULL, RAW), (FULL, SAME), (RAW, SAME)]
        ]
        pairs.extend(
            ((m, a), (k, b))
            for m in GRAPH
            for a in (FULL, RAW, SAME)
            for k in PLAIN
            for b in (FULL, "local_only")
        )
        d = (
            np.stack([values[a] - values[b] for a, b in pairs], 1)[
                [index[t] for t in ids]
            ]
            * 100
        )
        lo, hi = np.percentile(w @ d, [2.5, 97.5], axis=0)
        for j, (a, b) in enumerate(pairs):
            rows.append(
                dict(
                    group=g,
                    method=a[0],
                    profile=a[1],
                    vs=b[0],
                    vs_profile=b[1],
                    accuracy_pp=d[:, j].mean(),
                    lo=lo[j],
                    hi=hi[j],
                )
            )
    return rows


def report(out, rows, detail, preds, meta):
    totals = aggregate(rows)
    table(out / "summary.csv", totals)
    table(out / "by_seed.csv", rows)
    table(out / "incidents.csv", detail)
    table(out / "predictions.csv", preds)
    table(out / "paired.csv", paired(detail, meta))
    for profile in (FULL, "local_only"):
        group = [r for r in totals if r["method"] in GRAPH or r["profile"] == profile]
        table(out / ("vs_" + profile + ".csv"), group)
        print("\nTEST · 96 опытов · 16 кандидатов · неграфовые", profile)
        rs.show([r for r in group if r["group"] == "all"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", type=Path, default=rs.BASE)
    parser.add_argument("--sync", type=Path, default=R / "sync-hn9uonq0")
    parser.add_argument(
        "--campaign", type=Path, default=ROOT / "campaigns_rca/stable_v5"
    )
    parser.add_argument("--resume", type=Path)
    a = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    folders = (a.full, a.sync)
    cfg = read(a.full / "run.json")
    old = read(a.sync / "run.json")
    series = sha(a.campaign / "series.json")
    require(
        cfg["series"] == old["series"] == series
        and cfg["seeds"] == old["seeds"] == v.SEEDS
        and cfg["candidates"] == list(SERVICES),
        "Другая серия или seed",
    )
    for f, h in cfg["code"].items():
        require(sha(ROOT / f) == h, "Исходный код изменился " + f)
    # Check compatibility before spending time on the fits. No tuning on test.
    index = read(a.sync / "test_index.json")
    reference = {r["trial"]: r for r in index}
    require(len(reference) == len(index) == 96, "Нужен sync с 96 тестовыми опытами")
    for seed in v.SEEDS:
        for entries in frozen(folders, seed).values():
            verify_rows(entries, reference)
    settings = {
        k: t(cfg["args"][k])
        for k, t in dict(
            epochs=int,
            batch=int,
            lr=float,
            hidden=int,
            patience=int,
            lambda_fault=float,
            lambda_rank=float,
        ).items()
    }
    opts = argparse.Namespace(**settings)
    saved = read(a.full / "contract.json")
    fingerprints = {
        str(f.resolve()): sha(f)
        for d in (a.full, a.sync / "local")
        for seed in v.SEEDS
        for name in ("test_incidents", "test_predictions")
        for f in [d / f"seed-{seed}" / (name + ".csv")]
    }
    signature = dict(
        series=series,
        code=sha(Path(__file__)),
        settings=settings,
        full=sha(a.full / "run.json"),
        sync=sha(a.sync / "run.json"),
        frozen=fingerprints,
        torch=str(torch.__version__),
        numpy=np.__version__,
        keep=list(KEEP),
        methods=list(GRAPH),
        seeds=v.SEEDS,
    )
    if a.resume:
        out = a.resume.resolve()
        require(
            out.parent == R.resolve()
            and out.name.startswith("ablation-")
            and read(out / "settings.json") == signature,
            "Несовместимый запуск",
        )
    else:
        out = Path(tempfile.mkdtemp(dir=R, prefix="ablation-"))
        save_json(out / "settings.json", signature)
    print("Результаты", out, flush=True)
    vocab = dict(ops={}, calls={}, logs={})
    seen = set()
    tr, s = v.split(a.campaign, "train", out, vocab, None, seen)
    va, _ = v.split(a.campaign, "validation", out, vocab, s, seen)
    require(
        saved
        == dict(
            schema=s,
            vocab=vocab,
            train=[c.info["marker"] for c in tr],
            validation=[c.info["marker"] for c in va],
        ),
        "Не совпал контракт extended_v2",
    )
    match(tr, folders, "train")
    match(va, folders, "validation")
    save_json(out / "vocab.json", vocab)
    for p in (RAW, SAME):
        schema = layout(s, p)
        save_json(
            out / (p + ".json"),
            dict(
                schema=schema,
                edge_values=p == RAW,
                operations=p == RAW,
                call_tokens=p == SAME,
                log_tokens=True,
                routing="observed" if p == RAW else "complete_fixed",
            ),
        )
        train = [project(c, s, p) for c in tr]
        val = [project(c, s, p) for c in va]
        for seed in v.SEEDS:
            dest = out / p / f"seed-{seed}"
            dest.mkdir(exist_ok=True, parents=True)
            for m in GRAPH:
                path = dest / (m + ".pt")
                digest = path.with_suffix(".sha256")
                if (
                    path.exists()
                    and digest.exists()
                    and digest.read_text() == sha(path)
                ):
                    continue
                print("Обучение", p, seed, m, flush=True)
                v.fit(m, seed, train, val, schema, vocab, dest, opts)
                digest.write_text(sha(path))
        del train, val
    del tr, va
    test, _ = v.split(a.campaign, "test", out, vocab, s, seen)
    test = [c for c in test if c.info["source"] in KEEP]
    match(test, folders, "test")
    meta = {c.info["trial"]: c.info for c in test}
    require(
        len(meta) == 96
        and Counter((c.info["source"], c.info["cohort"]) for c in test)
        == Counter({(x, y): 3 for x in KEEP for y in ("delay", "outage")}),
        "Состав теста",
    )
    rows, detail, preds = [], [], []
    for seed in v.SEEDS:
        for key, entries in frozen(folders, seed).items():
            measure(seed, key, entries, meta, rows, detail, preds)
    for p in (RAW, SAME):
        cases = [project(c, s, p) for c in test]
        for seed in v.SEEDS:
            for m in GRAPH:
                print("Тест", p, seed, m, flush=True)
                net = v.restore(
                    out / p / f"seed-{seed}" / (m + ".pt"), layout(s, p), vocab
                )
                entries = []
                for c in cases:
                    scores, ms = timed(net, m, c, FULL, 5)
                    entries.append((dict(c.info, ms=ms), dict(zip(SERVICES, scores))))
                measure(seed, (m, p), entries, meta, rows, detail, preds)
    report(out, rows, detail, preds, meta)
    print("Готово", out)


if __name__ == "__main__":
    main()
