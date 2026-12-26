"""Only per-service snapshot columns and observable records cross the input boundary."""

import csv, gzip, json, math, random, statistics
from collections import Counter, defaultdict
import numpy as np
import torch
from rca_bench.data import require, Case, Inputs, T, SERVICES
from rca_bench.modalities import load_log, log_features, LOG_FIELDS
from rca_features.schema import SPAN
from rca_features.prepare import moments
from rca_features.policy import check_feature
from ingest import stamp
from features import masked, logs, events, pooling
from observations import bins, NS

ACTIVE = tuple(s for s in SERVICES if s not in ("accounting", "fraud-detection"))
IDS = [SERVICES.index(s) for s in ACTIVE]
N = len(SERVICES)
FIXED = ("payment", "cart", "email")
MODES = ("full", "fixed", "variable")
FIELDS = [
    "p95_ms",
    "error_fraction",
    "requests_per_second",
    "p50_ms",
    "p99_ms",
    "restarts",
    "pod_count",
    "ready",
    "has_server_metrics",
] + ["trace." + k + "." + f for k in ("SERVER", "INTERNAL") for f in SPAN]
EDGE = [
    "observed_spans",
    "observed_per_second",
    "error_count",
    "error_fraction",
    "p50_ms",
    "p95_ms",
    "p99_ms",
    "mean_ms",
    "server_p95_ms",
    "server_error_fraction",
    "pair_gap_median",
    "pair_gap_p95",
]
KINDS = ["sync", "client_only", "async"]
KEY = "extended_v2"


def schedule(infos, part):
    # Three distinct services per record, fixed column sums per fault.
    # Stratify the number of hidden roots, then randomize all other memberships.
    rng = random.Random(27501 + ("train", "validation", "test").index(part))
    result = {}
    roots = list(ACTIVE)
    rng.shuffle(roots)
    n = 6 if part == "train" else 3
    require(len(infos) == 32 * n, "split size")
    for f, kind in enumerate(("delay", "outage")):
        rows = [r for r in infos if r["cohort"] == kind]
        require(
            Counter(r["source"] for r in rows) == Counter({s: n for s in ACTIVE}), part
        )
        quota = 3 * n
        preferred = [roots[(f * quota + j) % 16] for j in range(quota)]
        chosen = set()
        for name, k in Counter(preferred).items():
            chosen.update(
                rng.sample([r["trial"] for r in rows if r["source"] == name], k)
            )
        for attempt in range(500):
            left = Counter({s: quota for s in ACTIVE})
            masks = {}
            for r in rows:
                t = r["trial"]
                masks[t] = [r["source"]] if t in chosen else []
                if t in chosen:
                    left[r["source"]] -= 1
            rng.shuffle(rows)
            for r in rows:
                m = masks[r["trial"]]
                pool = [s for s in ACTIVE if s != r["source"] and left[s] > 0]
                pool.sort(key=lambda s: (-left[s], rng.random()))
                for s in pool[: 3 - len(m)]:
                    m.append(s)
                    left[s] -= 1
            if not any(left.values()):
                break
        else:
            raise ValueError("Невозможно сбалансировать маски")
        # Random degree-preserving switches keep the root exposure unchanged.
        for _ in range(20 * len(rows)):
            r, q = rng.sample(rows, 2)
            x, y = masks[r["trial"]], masks[q["trial"]]
            i, j = rng.randrange(3), rng.randrange(3)
            if (
                x[i] not in y
                and y[j] not in x
                and not {x[i], y[j]} & {r["source"], q["source"]}
            ):
                x[i], y[j] = y[j], x[i]
        require(
            Counter(s for m in masks.values() for s in m)
            == Counter({s: quota for s in ACTIVE}),
            kind,
        )
        require(all(len(set(m)) == 3 for m in masks.values()), kind)
        require(
            {r["trial"] for r in rows if r["source"] in masks[r["trial"]]} == chosen,
            kind,
        )
        result.update({k: tuple(sorted(m)) for k, m in masks.items()})
    return result


def windows(path, a, b, width, step, hide):
    arrays = [
        np.full((1 + (d - width) // step, N, len(FIELDS)), np.nan) for d in (120, 60)
    ]
    seen = set()
    with path.open() as src:
        for line in src:
            r = json.loads(line)
            if r["phase"] not in ("normal", "incident"):
                continue
            j = int(r["phase"] == "incident")
            t = stamp(r["window_start_utc"])
            k = int((t - (a, b)[j]) // step)
            require(
                t == (a, b)[j] + k * step
                and stamp(r["window_end_utc"]) == t + width
                and 0 <= k < len(arrays[j])
                and (j, k) not in seen,
                str(path),
            )
            seen.add((j, k))
            for node in r["nodes"]:
                name = node["service"]
                if name in hide or name not in SERVICES:
                    continue
                trace = node.get("trace_activity") or {}
                arrays[j][k, SERVICES.index(name)] = [
                    node.get(c) for c in FIELDS[:9]
                ] + [
                    (trace.get(kind) or {}).get(c)
                    for kind in ("SERVER", "INTERNAL")
                    for c in SPAN
                ]
    require({j for j, k in seen} == {0, 1}, str(path))
    _, mu, sd = moments(arrays[0], FIELDS)
    return arrays[1], ((arrays[1] - mu) / sd).clip(-10, 10)


def graph(root, info, hide, codec):
    # Never infer an endpoint from a hidden SERVER, even in the reference.
    spans = [{}, {}]
    starts = [info["a"], info["b"]]
    folder = root / "combined/graph"
    with gzip.open(folder / "spans.jsonl.gz", "rt") as f:
        for line in f:
            r = json.loads(line)
            if (
                r["service"] not in SERVICES
                or r["service"] in hide
                or r["operation"].lower().startswith("k6/")
            ):
                continue
            if r["kind"] not in ("CLIENT", "SERVER", "PRODUCER", "CONSUMER"):
                continue
            j = int(r["start_ns"] >= starts[1] * NS)
            if (
                starts[j] * NS
                <= r["start_ns"]
                <= r["end_ns"]
                <= (starts[j] + (60 if j else 120)) * NS
            ):
                spans[j][r["trace_id"], r["span_id"]] = r
    mapping = defaultdict(set)
    groups = defaultdict(list)
    audit = Counter(
        clients=0, unresolved=0, paired=0, peer_only=0, hidden_peer=0, kafka=0
    )

    def duration(r):
        return (r["end_ns"] - r["start_ns"]) / 1e6

    def add(j, c, d, dst, kind):
        key = (SERVICES.index(c["service"]), SERVICES.index(dst), c["operation"], kind)
        dt = duration(c)
        values = (
            dt,
            c["status"] == "ERROR",
            duration(d) if d else None,
            d["status"] == "ERROR" if d else None,
        )
        for t in bins(
            (d if kind == "async" else c)["end_ns"], starts[j], (29 if j else 59)
        ):
            groups[j, key, t].append(values)

    for j, sp in enumerate(spans):
        children = defaultdict(list)
        for d in sp.values():
            if d["kind"] == "SERVER":
                children[d["trace_id"], d["parent"]].append(d)
        for key, c in sp.items():
            if c["kind"] != "CLIENT":
                continue
            ds = [d for d in children[key] if d["service"] != c["service"]]
            if len(ds) == 1 and j == 0:
                mapping[c["service"], c["operation"]].add(ds[0]["service"])
        for key, c in sp.items():
            if c["kind"] != "CLIENT":
                continue
            if j:
                audit["clients"] += 1
            u = c["service"]
            ds = [d for d in children[key] if d["service"] != u]
            if len(ds) == 1:
                add(j, c, ds[0], ds[0]["service"], "sync")
                if j:
                    audit["paired"] += 1
                continue
            peer = (c.get("peer") or "").lower().split(":")[0].rstrip(".")
            if peer.endswith(
                (".otel-demo.svc.cluster.local", ".otel-demo.svc", ".otel-demo")
            ):
                peer = peer.split(".")[0]
            options = mapping[u, c["operation"]]
            if not peer and len(options) == 1:
                peer = next(iter(options))
            if peer in SERVICES and peer != u and not ds:
                add(j, c, None, peer, "client_only")
                if j:
                    audit["peer_only"] += 1
                    audit["hidden_peer"] += int(peer in hide)
            elif j:
                audit["unresolved"] += 1
    with (folder / "async_timing.csv").open() as f:
        for row in csv.DictReader(f):
            for j, sp in enumerate(spans):
                c = sp.get((row["producer_trace"], row["producer_span"]))
                d = sp.get((row["consumer_trace"], row["consumer_span"]))
                if c and d and c["kind"] == "PRODUCER" and d["kind"] == "CONSUMER":
                    add(j, c, d, d["service"], "async")
                    if j:
                        audit["kafka"] += 1

    def stats(g):
        dt, err, server, se = zip(*g)
        ms = sorted(dt)
        n = len(ms)
        high = lambda x, p: x[math.ceil(p * n) - 1]
        z = [
            n,
            n / 4,
            sum(err),
            sum(err) / n,
            statistics.median(ms),
            high(ms, 0.95),
            high(ms, 0.99),
            sum(ms) / n,
        ]
        if server[0] is None:
            return z + [np.nan] * 4
        gap = sorted(max(0, x - y) for x, y in zip(dt, server))
        return z + [
            high(sorted(server), 0.95),
            sum(se) / n,
            statistics.median(gap),
            high(gap, 0.95),
        ]

    refs = defaultdict(list)
    for (j, key, t), g in groups.items():
        if j == 0:
            refs[key].append(stats(g))
    ref = {key: moments(np.asarray(vals), EDGE)[1:] for key, vals in refs.items()}
    links = []
    attrs = []
    ops = []
    for (j, key, t), g in sorted(groups.items()):
        if not j:
            continue
        u, w, op, kind = key
        raw = np.array(stats(g))
        if kind == "async":
            raw[-2:] = np.nan
        z = (
            ((raw - ref[key][0]) / ref[key][1]).clip(-10, 10)
            if key in ref
            else np.full_like(raw, np.nan)
        )
        attrs.append(
            [*np.log1p(raw), *z, *[int(kind == k) for k in KINDS], int(key in ref)]
        )
        links.append((u * T + t, w * T + t))
        ops.append(codec("ops", op))
    names = [p + "." + c for p in ("log", "z") for c in EDGE] + KINDS + ["in_baseline"]
    raw = np.array(attrs).reshape(-1, len(names))
    attr, fields = masked(raw, np.isfinite(raw), names)
    return (
        torch.tensor(links, dtype=torch.long).reshape(-1, 2).T.contiguous(),
        torch.from_numpy(attr),
        torch.tensor(ops, dtype=torch.long),
        fields,
        dict(audit),
    )


def prepare(root, ref, info, hide, vocab, fit):
    require(set(hide) <= set(ACTIVE), "Скрытый сервис")

    def code(k, w):
        d = vocab[k]
        if fit and w not in d and len(d) < 8192:
            d[w] = len(d) + 1
        return d.get(w, 0)

    a, b = info["a"], info["b"]
    raw, z = windows(root / "fine/dataset/snapshots.jsonl", a, b, 4, 2, hide)
    _, slow = windows(root / "combined/dataset/snapshots.jsonl", a, b, 20, 5, hide)
    coarse = np.full_like(z, np.nan)
    for t in range(8, T):
        coarse[t] = slow[(2 * t - 16) // 5]
    norm, inc = [
        [
            r
            for r in load_log(p, phase, start, end, set())[0]
            if r["service"] not in hide
        ]
        for p, phase, start, end in [
            (ref, "normal", a, a + 120),
            (root, "incident", b, b + 60),
        ]
    ]
    log, _ = log_features(norm, inc, b, N)
    values = np.concatenate(
        (np.log1p(raw), z, coarse, log.numpy().transpose(1, 0, 2)), 2
    )
    for name in hide:
        values[:, SERVICES.index(name)] = np.nan
    fields = [p + "." + f for p in ("log", "z", "coarse") for f in FIELDS] + LOG_FIELDS
    x, cols = masked(values, np.isfinite(values), fields)
    links, attr, ops, ef, audit = graph(root, info, hide, code)
    for k in cols + ef:
        check_feature(k)
    net = Inputs(
        torch.from_numpy(x.transpose(1, 0, 2).copy()), links, attr, torch.tensor([IDS])
    )
    net.ops = ops
    net.calls = torch.empty((0, 11))
    net.logs = events(
        logs(norm, inc, b, {s: i for i, s in enumerate(SERVICES)}),
        lambda w: code("logs", w),
        7,
    )
    for name in hide:
        idx = SERVICES.index(name)
        require(
            not net.x[idx].any()
            and not (net.logs[:, 0].long() // T == idx).any()
            and not (links[0] // T == idx).any(),
            name,
        )
    require(
        torch.isfinite(net.x).all()
        and torch.isfinite(net.attr).all()
        and torch.isfinite(net.logs).all(),
        "NaN",
    )
    audit.update(logs=len(inc), edges=len(ops), unknown_ops=int((ops == 0).sum()))
    return (
        Case(dict(info, target=ACTIVE.index(info["source"])), None, {KEY: net}),
        dict(x=cols, edge=ef),
        audit,
    )
