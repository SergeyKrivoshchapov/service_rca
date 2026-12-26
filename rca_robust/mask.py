"""Loss starts at incident onset. Pre-incident reference stays observable."""

import gzip, json, csv, math, statistics
from collections import defaultdict
from functools import lru_cache
import numpy as np
import torch
from rca_features.schema import SERVICES, GRAPH
from rca_features.structure import centralities
from rca_features.policy import excluded_service
from rca_bench.data import Inputs, T, N


def plan(i, target, cycles=1):
    yield "full", 0, ()
    yield "red_target", 0, (target,)
    yield "local_target", 0, (target,)
    for cycle in range(cycles):
        rng = np.random.default_rng([20261223, i, cycle])
        order = rng.permutation(N)
        # 18 cyclic starts for a random permutation. Half-integers alternate.
        for r in range(N):
            p = np.roll(order, r)
            for pct in (25, 50, 75):
                count = math.floor(N * pct / 100 + ((r + i + cycle) % 2) * 0.5)
                yield "random_" + str(pct), cycle * N + r, tuple(
                    sorted(map(int, p[:count]))
                )


def client_evidence(path, info, names, fields):
    # Rebuild an operation from visible CLIENT only. Hidden SERVER status,
    # operation and duration never define these measurements.
    mapping = defaultdict(set)
    src = {}
    servers = []
    calls = []
    a, b = info["a"] * 10**9, info["b"] * 10**9
    with gzip.open(path, "rt") as f:
        for line in f:
            s = json.loads(line)
            t = s["end_ns"]
            if excluded_service(s["service"]) or s["operation"].lower().startswith(
                "k6/"
            ):
                continue
            if a < t <= a + 120 * 10**9 and s["start_ns"] >= a:
                if s.get("kind") == "SERVER":
                    servers.append(((s["trace_id"], s["parent"]), s["service"]))
                if s.get("kind") == "CLIENT":
                    src[s["trace_id"], s["span_id"]] = (s["service"], s["operation"])
            if (
                b < t <= b + 60 * 10**9
                and s.get("kind") == "CLIENT"
                and s["service"] in names
            ):
                calls.append(s)
    for k, d in servers:
        if k in src:
            mapping[src[k]].add(d)
    groups = defaultdict(list)
    coarse = [set() for _ in range(9)]
    for s in calls:
        u = s["service"]
        op = s["operation"]
        v = (s.get("peer") or "").lower().split(":")[0].rstrip(".")
        if v.endswith(".otel-demo.svc.cluster.local"):
            v = v.split(".")[0]
        if v not in SERVICES and len(mapping[u, op]) == 1:
            v = next(iter(mapping[u, op]))
        if v not in SERVICES or v == u:
            continue
        end = s["end_ns"] - b
        for j in range(9):
            if j * 5 * 10**9 < end <= (j * 5 + 20) * 10**9:
                coarse[j].add((names.index(u), names.index(v)))
        last = (end - 1) // (2 * 10**9)
        for t in (last - 1, last):
            if 0 <= t < T:
                groups[t, names.index(u), names.index(v), op].append(
                    ((s["end_ns"] - s["start_ns"]) / 1e6, s.get("status") == "ERROR")
                )
    links = []
    attrs = []
    for (t, u, v, op), g in groups.items():
        ms = sorted(m for m, _ in g)
        n = len(ms)
        e = sum(err for _, err in g)
        vals = dict(
            observed_spans=n,
            observed_per_second=n / 4,
            error_count=e,
            error_fraction=e / n,
            p50_ms=statistics.median(ms),
            p95_ms=ms[math.ceil(n * 0.95) - 1],
            p99_ms=ms[math.ceil(n * 0.99) - 1],
            mean_ms=statistics.mean(ms),
        )
        row = np.zeros(len(fields), np.float32)
        for key, x in vals.items():
            row[fields.index("log." + key)] = math.log1p(max(0, x))
        row[fields.index("client_only")] = 1
        links.append((u * T + t, v * T + t))
        attrs.append(row)
    return (
        coarse,
        np.array(links, dtype=np.int64).reshape(-1, 2).T,
        np.array(attrs, np.float32).reshape(-1, len(fields)),
    )


@lru_cache(maxsize=8192)
def central(active, pairs):
    ids = list(active)
    c = centralities(ids, [dict(caller=u, callee=v) for u, v in pairs])
    return np.array([[c[i][f] for f in GRAPH] for i in ids])


class Projection:
    def __init__(self, x, d, schema, root, info):
        self.x = x
        self.names = list(d["names"])
        self.node = schema["x"]
        self.edge = schema["edge"]
        self.red = [
            i
            for i, f in enumerate(self.node)
            if f.split(".", 1)[-1]
            in (
                "p50_ms",
                "p95_ms",
                "p99_ms",
                "requests_per_second",
                "error_fraction",
                "has_server_metrics",
            )
            and f.split(".")[0] in ("log", "z", "coarse")
        ]
        self.incols = [self.node.index("in." + f) for f in self.edge]
        self.outcols = [self.node.index("out." + f) for f in self.edge]
        self.gc = [
            [self.node.index(p + "." + f) for f in GRAPH]
            for p in ("log", "z", "coarse")
        ]
        self.ac = [self.node.index("async." + f) for f in ("n", "delta", "process")]
        self.normal = []
        for prefix in ("", "combined_"):
            cols = [list(d[prefix + "node_fields"]).index(f) for f in GRAPH]
            z = d[prefix + "node_normal"][:, :, cols]
            j = {s: k for k, s in enumerate(d[prefix + "names"])}
            ref = np.full((z.shape[0], len(self.names), 5), np.nan)
            for i, s in enumerate(self.names):
                if s in j:
                    ref[:, i] = z[:, j[s]]
            from rca_features.prepare import moments

            _, mu, sd = moments(ref, GRAPH)
            self.normal.append((mu, sd))
        self.aux = []
        self.available = []
        for prefix in ("", "combined_"):
            self.available.append(d[prefix + "node_seen"].any(axis=1))
            fields = list(d[prefix + "node_fields"])
            ix = [
                i
                for i, f in enumerate(fields)
                if f.startswith("trace.")
                or f in ("p95_ms", "error_fraction", "requests_per_second")
            ]
            present = np.isfinite(d[prefix + "node_raw"][:, :, ix]).any(-1)
            self.aux.append(
                [
                    set(
                        self.names.index(s)
                        for s, ok in zip(d[prefix + "names"], r)
                        if ok and s in self.names and s not in SERVICES
                    )
                    for r in present
                ]
            )
        self.aux = [tuple(frozenset(r) for r in v) for v in self.aux]
        self.client = None
        self.producers = defaultdict(set)
        if root:
            c, l, a = client_evidence(
                root / "combined/graph/spans.jsonl.gz", info, self.names, self.edge
            )
            self.client20 = c
            self.client = (l, a)
            with (root / "combined/graph/async_timing.csv").open() as f:
                for r in csv.DictReader(f):
                    if r["caller"] in SERVICES and r["callee"] in self.names:
                        self.producers[self.names.index(r["callee"])].add(
                            SERVICES.index(r["caller"])
                        )
        else:
            for a, b, _, kind, *_ in d["edge_keys"]:
                if kind == "async" and a in SERVICES:
                    self.producers[self.names.index(b)].add(SERVICES.index(a))
        self.coarse = []
        for t, row in enumerate(d["combined_edge_seen"]):
            pairs = []
            for j in np.flatnonzero(row):
                a, b, op, kind, *_ = d["combined_edge_keys"][j]
                if a in self.names and b in self.names:
                    pairs.append((self.names.index(a), self.names.index(b), kind))
            self.coarse.append(pairs)
        self.links = x.links.numpy()
        self.attr = x.attr.numpy()
        self.independent = np.any(
            self.attr[
                :,
                [
                    self.edge.index(k)
                    for k in ("client_only", "failed_peer", "failed_normal_unique")
                ],
            ]
            > 0,
            axis=1,
        )
        self.async_dest = {
            self.names.index(b) for a, b, _, k, *_ in d["edge_keys"] if k == "async"
        }

    def project(self, scenario, hidden):
        if scenario == "full":
            return self.x
        x = self.x.x.numpy().copy()
        ids = list(hidden)
        if scenario == "red_target":
            x[ids[0]][:, self.red] = 0
            return Inputs(
                torch.from_numpy(x), self.x.links, self.x.attr, self.x.candidates
            )
        n = len(x)
        h = np.zeros(n, bool)
        h[ids] = True
        x[ids] = 0
        # Aggregated async timing needs both contributing endpoints.
        for j, s in self.producers.items():
            if s.intersection(ids):
                x[j][:, self.ac] = 0
        if self.client is None:
            # Cache has no provenance for async.delta. Drop the whole derived
            # timing triplet if a potential producer is hidden.
            if SERVICES.index("checkout") in ids:
                x[:, :, self.ac] = 0
        u, v = self.links // T
        keep = ~h[u] & (
            ~h[v] if self.client is not None else (~h[v] | self.independent)
        )
        links = self.links[:, keep]
        attr = self.attr[keep]
        if self.client is not None:
            cl, ca = self.client
            a, b = cl // T
            use = ~h[a] & h[b]
            links = np.concatenate([links, cl[:, use]], axis=1)
            attr = np.concatenate([attr, ca[use]], axis=0)
        for ix, cols in zip(links, (self.outcols, self.incols)):
            sums = np.zeros((n * T, len(cols)), np.float32)
            np.add.at(sums, ix, attr)
            sums /= np.maximum(1, np.bincount(ix, minlength=n * T))[:, None]
            x[:, :, cols] = sums.reshape(n, T, -1)
        pairs = [set() for _ in range(T)]
        for a, b in links.T.tolist():
            pairs[a % T].add((a // T, b // T))
        # Coarse centralities use the original 20-second grid.
        coarse = [
            {
                (a, b)
                for a, b, k in g
                if not h[a]
                and (
                    not h[b]
                    or (
                        self.client is None
                        and k in ("client_only", "failed_peer", "failed_normal_unique")
                    )
                )
            }
            for g in self.coarse
        ]
        if self.client is not None:
            for t, group in enumerate(self.client20):
                coarse[t].update((a, b) for a, b in group if not h[a] and h[b])
        for q, groups in enumerate((pairs, coarse)):
            mu, sd = self.normal[q]
            for t, g in enumerate(groups):
                if not self.available[q][t] and not g:
                    continue
                active = tuple(
                    sorted(
                        set(range(N))
                        | set(self.aux[q][t])
                        | {k for pair in g for k in pair}
                    )
                )
                i = list(active)
                values = central(active, tuple(sorted(g)))
                z = np.nan_to_num((values - mu[i]) / sd[i]).clip(-10, 10)
                if q == 0:
                    x[:, t, self.gc[0]] = 0
                    x[:, t, self.gc[1]] = 0
                    x[:, t][np.ix_(i, self.gc[0])] = np.log1p(values)
                    x[:, t][np.ix_(i, self.gc[1])] = z
                else:
                    for k in range(8, T):
                        if (2 * k - 16) // 5 == t:
                            x[:, k, self.gc[2]] = 0
                            x[:, k][np.ix_(i, self.gc[2])] = z
        return Inputs(
            torch.from_numpy(x),
            torch.from_numpy(links.copy()),
            torch.from_numpy(attr),
            self.x.candidates,
        )
