"""Observations bounded by the current phase. Times in ns, durations in ms."""

import csv, gzip, json, math
from collections import defaultdict, Counter
from statistics import median
import numpy as np
from rca_features.policy import excluded_service

NS = 10**9


def bins(t, start, count):
    k = (t - start * NS - 1) // (2 * NS)
    return range(max(0, k - 1), min(count, k + 1))


def union_length(intervals, lo, hi):
    end = lo
    total = 0
    for a, b in sorted(intervals):
        total += max(0, min(hi, b) - max(end, a))
        end = max(end, b)
    return total


def quant(v, p):
    return v[math.ceil(len(v) * p) - 1]


def stats(v):
    if not v:
        return [np.nan] * 4
    v = sorted(v)
    return [median(v), quant(v, 0.95), quant(v, 0.99), float(np.std(v))]


def read_graph(root):
    g = root / "combined/graph"
    spans = {}
    with gzip.open(g / "spans.jsonl.gz", "rt") as f:
        for line in f:
            s = json.loads(line)
            if excluded_service(s["service"]) or s["operation"].lower().startswith(
                "k6/"
            ):
                continue
            if s["end_ns"] < s["start_ns"]:
                continue
            spans[s["trace_id"], s["span_id"]] = s
    with (g / "async_timing.csv").open() as f:
        delivery = list(csv.DictReader(f))
    return spans, delivery


def duration(s):
    return (s["end_ns"] - s["start_ns"]) / 1e6


def tree(sp):
    kids = defaultdict(list)
    for k, s in sp.items():
        p = k[0], s["parent"]
        if p in sp and p != k and s.get("kind") != "CONSUMER":
            kids[p].append(k)
    own = {}
    for k, s in sp.items():
        overlap = union_length(
            [(sp[j]["start_ns"], sp[j]["end_ns"]) for j in kids[k]],
            s["start_ns"],
            s["end_ns"],
        )
        own[k] = duration(s) - overlap / 1e6
    # Longest observed nested chain by exclusive durations. No double-counting siblings.
    weight = {}
    child = {}
    depth = {}
    critical = set()
    roots = set(sp) - {c for group in kids.values() for c in group}
    for root in sorted(roots):
        todo = [(root, 0, False)]
        while todo:
            k, d, done = todo.pop()
            if done:
                best = max(kids[k], key=weight.get, default=None)
                weight[k] = own[k] + weight.get(best, 0)
                child[k] = best
            else:
                depth[k] = d
                todo.append((k, d, True))
                todo.extend((j, d + 1, False) for j in kids[k])
        cur = root
        while cur is not None:
            critical.add(cur)
            cur = child[cur]
    return kids, own, depth, critical


def phase(spans, delivery, start, count, names):
    lo = start * NS
    hi = lo + (2 * count + 2) * NS
    sp = {k: v for k, v in spans.items() if lo <= v["start_ns"] <= v["end_ns"] <= hi}
    kids, own, depth, critical = tree(sp)
    pairs = []
    nodes = defaultdict(list)
    pub = defaultdict(set)
    ambiguous = 0
    for k, s in sp.items():
        u = s["service"]
        kind = s.get("kind")
        if kind == "PRODUCER":
            pub[u, s.get("topic", "")].add(k)
        if u not in names:
            continue
        if kind in ("SERVER", "CONSUMER"):
            stack = list(kids[k])
            intervals = []
            while stack:
                j = stack.pop()
                z = sp[j]
                if z["service"] != u:
                    continue
                if z.get("kind") == "CLIENT":
                    intervals.append((z["start_ns"], z["end_ns"]))
                else:
                    stack.extend(kids[j])
            wait = union_length(intervals, s["start_ns"], s["end_ns"]) / 1e6
            val = (
                own[k],
                wait,
                wait / max(duration(s), 1e-6),
                depth.get(k, 0),
                int(k in critical),
                len(kids[k]),
            )
            for t in bins(s["end_ns"], start, count):
                nodes[t, names[u]].append(val)
        if kind != "CLIENT":
            continue
        matches = [
            j
            for j in kids[k]
            if sp[j].get("kind") == "SERVER" and sp[j]["service"] != u
        ]
        if len(matches) != 1:
            ambiguous += int(len(matches) > 1)
            continue
        j = matches[0]
        v = sp[j]
        if v["service"] not in names:
            continue
        p = sp.get((k[0], s["parent"]), {})
        # Retain ordered RPC ancestry without passing trace, host or pod IDs.
        path = []
        cur = p
        visited = set()
        while cur and cur["span_id"] not in visited:
            visited.add(cur["span_id"])
            if cur.get("kind") in ("SERVER", "CONSUMER"):
                path.append(cur["operation"])
            if cur.get("kind") == "CONSUMER":
                break
            cur = sp.get((k[0], cur["parent"]))
        edge = (u, v["service"], v["operation"])
        op = "|".join([*reversed(path), s["operation"], v["operation"]])
        features = [
            duration(s),
            duration(v),
            duration(s) - duration(v),
            own[j],
            depth.get(j, 0),
            int(j in critical),
            int(s.get("status") == "ERROR"),
            int(v.get("status") == "ERROR"),
        ]
        pairs.append((s["end_ns"], edge, op, features))
    # Each publication counts once per consumer service. Collapse receive/process duplicates.
    arrivals = {}
    for r in delivery:
        a = (r["producer_trace"], r["producer_span"])
        b = (r["consumer_trace"], r["consumer_span"])
        if a not in sp or b not in sp or r["callee"] not in names:
            continue
        if sp[a].get("kind") != "PRODUCER" or sp[b].get("kind") != "CONSUMER":
            continue
        if sp[a]["service"] != r["caller"] or sp[b]["service"] != r["callee"]:
            continue
        key = (a, r["callee"])
        if key not in arrivals or sp[b]["start_ns"] < sp[arrivals[key]]["start_ns"]:
            arrivals[key] = b
        if not sp[a].get("topic") and r["topic"]:
            pub[r["caller"], ""].discard(a)
        pub[r["caller"], r["topic"]].add(a)
    return sp, nodes, pairs, pub, arrivals, ambiguous


def transform(x):
    return np.sign(x) * np.log1p(np.abs(x))


def expand(ref, now, fields):
    finite = np.isfinite(ref)
    n = finite.sum(0)
    mu = np.nansum(ref, axis=0) / np.maximum(1, n)
    scale = np.sqrt(np.nansum((ref - mu) ** 2, axis=0) / np.maximum(1, n - 1))
    z = np.where(n >= 3, (now - mu) / np.maximum(scale, 0.01), np.nan)
    return np.concatenate([transform(now), z.clip(-10, 10)], -1), fields + [
        "dev." + k for k in fields
    ]


def enrich(root, a, b, names, keys, ts, es):
    raw = read_graph(root)
    normal = phase(*raw, a, 59, names)
    incident = phase(*raw, b, 29, names)
    refs = defaultdict(list)
    for end, edge, op, v in normal[2]:
        refs[edge].append(v[2])
    limits = {e: quant(sorted(g), 0.95) for e, g in refs.items() if len(g) >= 3}
    routes = {
        (u, topic, r["callee"])
        for r in raw[1]
        for u, topic in [(r["caller"], r["topic"])]
        if (r["producer_trace"], r["producer_span"]) in normal[0]
        and (r["consumer_trace"], r["consumer_span"]) in normal[0]
        and r["callee"] in names
    }
    routes.update(
        (r["caller"], r["topic"], r["callee"])
        for r in raw[1]
        if (r["producer_trace"], r["producer_span"]) in incident[0]
        and (r["consumer_trace"], r["consumer_span"]) in incident[0]
        and r["callee"] in names
    )
    fields = [
        "tree." + x + "." + q
        for x in ("self", "wait", "wait_share", "depth", "critical", "children")
        for q in ("median", "p95", "p99", "std")
    ]
    fields += [
        "async2." + x + "." + q
        for x in ("delivery", "processing", "peer_delta")
        for q in ("median", "p95", "p99", "std")
    ]
    fields += [
        "async2." + k
        for k in (
            "published",
            "received",
            "delivery_ratio",
            "missing_ratio",
            "imbalance",
            "rate",
        )
    ]
    pairfields = [
        "pair.median",
        "pair.p95",
        "pair.p99",
        "pair.std",
        "pair.excess",
        "pair.count",
    ]
    tokens = []

    def pack(data, start, count):
        sp, nodes, pairs, pub, arrivals, _ = data
        mat = np.full((count, len(names), len(fields)), np.nan)
        for (t, i), group in nodes.items():
            mat[t, i, :24] = sum((stats(col) for col in zip(*group)), [])
        edges = defaultdict(list)
        for end, e, op, v in pairs:
            for t in bins(end, start, count):
                edges[t, e].append(v[2])
                if count == 29:
                    off = (end - start * NS - 2 * t * NS) / (4 * NS)
                    tokens.append((names[e[1]] * 29 + t, op, [*v, off]))
        measured = {}
        for (t, e), g in edges.items():
            measured[t, e] = stats(g) + [
                sum(d > limits[e] for d in g) / len(g) if e in limits else np.nan,
                len(g),
            ]
        ag = defaultdict(lambda: [[], [], [], set(), set(), set()])
        bypub = defaultdict(dict)
        for (k, dest), j in arrivals.items():
            bypub[k][dest] = sp[j]
        for u, topic, v in routes:
            for k in pub.get((u, topic), ()):
                for t in bins(sp[k]["start_ns"], start, count):
                    item = ag[t, names[v]]
                    item[3].add(k)
                    if v in bypub[k]:
                        item[4].add(k)
        for (k, dest), j in arrivals.items():
            s = sp[j]
            delay = (s["start_ns"] - sp[k]["start_ns"]) / 1e6
            for t in bins(s["end_ns"], start, count):
                item = ag[t, names[dest]]
                if delay >= 0:
                    item[0].append(delay)
                item[1].append(duration(s))
                item[2].extend(
                    (s["start_ns"] - p["start_ns"]) / 1e6
                    for d, p in bypub[k].items()
                    if d != dest
                )
                item[5].add(k)
        for (t, i), (l, p, c, src, ok, rec) in ag.items():
            ratio = len(ok) / len(src) if src else np.nan
            mat[t, i, 24:] = (
                stats(l)
                + stats(p)
                + stats(c)
                + [
                    len(src),
                    len(rec),
                    ratio,
                    1 - ratio,
                    len(src) - len(rec),
                    len(rec) / 4,
                ]
            )
        return mat, measured

    r, ref = pack(normal, a, 59)
    x, now = pack(incident, b, 29)
    ext, fields = expand(r, x, fields)
    # Reference moments are indexed by directed operation, never pooled over different calls.
    ea = np.full((len(ts), 12), np.nan)
    for ix in set(es.tolist()):
        e = tuple(keys[ix][:3])
        if keys[ix][3] != "sync":
            continue
        select = np.flatnonzero(es == ix)
        nans = [np.nan] * 6
        vals = np.asarray([now.get((t, e), nans) for t in ts[select]])
        hist = np.asarray([ref.get((t, e), nans) for t in range(59)])
        ea[select], _ = expand(hist, vals, pairfields)
    return (
        ext,
        fields,
        ea,
        pairfields + ["dev." + f for f in pairfields],
        tokens,
        dict(
            pairs=len(incident[2]),
            ambiguous=incident[-1],
            deliveries=len(incident[4]),
            publications=len(set().union(*incident[3].values())),
            cross_consumer_windows=int(np.isfinite(x[:, :, 32]).sum()),
        ),
    )
