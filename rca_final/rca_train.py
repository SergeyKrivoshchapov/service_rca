"""Run from service_rca. Rebuild each graph before applying the original ablation projection."""

import csv, gzip, json, sys, tempfile, argparse
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path.cwd().resolve()
if not (ROOT / "rca_observe/experiment.py").is_file():
    raise SystemExit("Запустите из корня service_rca")
sys.path.insert(0, str(ROOT / "rca_observe"))
import experiment as obs
import torch, timing, features
from rca_features.source import stamp
from rca_features.schema import EDGE_KEY, SERVICES
from rca_features.policy import allowed_edge, excluded_service
from rca_ablation import main as old

C = ROOT / "rca_fast_v5/rca_6h"
sys.path[:0] = [str(C / "collector"), str(C)]
import jaeger_graph as graph
from rca_bench.data import require, Case

NS = 10**9
import rca_tables as report_module

SEEDS = [42, 43, 44]
assert old.FULL == obs.KEY and old.RAW == "edges_only"
assert Path(graph.__file__).resolve().parent == C / "collector"


def rebuild(root, tmp, a, b, hide):
    # The combined archive contains individual OTLP records, not an adjacency matrix.
    p = graph.Period(
        a * NS,
        b * NS,
        (b + 60) * NS,
        4 * NS,
        2 * NS,
        (b + 60) * NS,
        (a + 120) * NS,
        (b + 60) * NS,
        True,
    )
    spans = {}
    g = tmp / "combined/graph"
    g.mkdir(parents=True)
    with gzip.open(root / "combined/graph/spans.jsonl.gz", "rt") as src:
        for line in src:
            r = json.loads(line)
            if (
                r["service"] in hide
                or r["end_ns"] > p.end
                or excluded_service(r["service"])
                or r["operation"].lower().startswith("k6/")
            ):
                continue
            for k in ("links", "link_ids"):
                r[k] = tuple(tuple(x) for x in r.get(k, ()))
            for k in ("system", "group", "peer", "message_action", "topic"):
                r.setdefault(k, "")
            s = graph.Span(**r)
            require(s.key not in spans and s.end_ns >= s.start_ns, "Некорректный спан")
            spans[s.key] = s
    selected = {
        k: s
        for k, s in spans.items()
        if p.begin < s.end_ns <= p.normal_stop or p.onset < s.end_ns <= p.end
    }
    require(selected, str(root))
    stats = Counter()
    events = list(graph.connect(selected, stats, spans, graph.delivery.Matcher(spans)))
    unmatched = {k for k, s in selected.items() if s.kind == "CLIENT"}
    unmatched.difference_update(c.key for kind, c, *_ in events if kind == "sync")
    deps = graph.client_dependencies(selected, spans, unmatched)
    failed = list(graph.failed_calls(selected, spans, unmatched, events, p))
    # For invisible receivers retain evidence from visible clients only.
    extra_peers = 0
    if hide:
        used = {c.key for c, _, _ in failed} | {c.key for c in deps}
        parents = {
            s.parent_key for s in spans.values() if s.kind == "SERVER" and s.parent
        }
        from dataclasses import replace

        for key in sorted(unmatched - used - parents):
            c = selected[key]
            host = c.peer.lower().split(":")[0].rstrip(".")
            if host.endswith(
                (".otel-demo.svc.cluster.local", ".otel-demo.svc", ".otel-demo")
            ):
                host = host.split(".")[0]
            if host in hide:
                if c.status == "ERROR":
                    failed.append((c, host, "peer"))
                else:
                    deps.append(replace(c, peer=host))
                extra_peers += 1
    known = graph.aggregate(tmp, p, events, {}, deps, failed)
    edges = defaultdict(list)
    counts = Counter()
    with (tmp / "edges.csv").open() as f:
        for row in csv.DictReader(f):
            if not allowed_edge(row):
                continue
            edge = {k: row[k] for k in EDGE_KEY}
            edge["in_baseline"] = tuple(row[k] for k in EDGE_KEY) in known
            for (
                k
            ) in "observed_spans p95_ms observed_per_second error_fraction mean_ms median_ms error_count p99_ms server_p95_ms server_error_fraction".split():
                edge[k] = float(row[k]) if row[k] else None
            edge["p50_ms"] = edge["median_ms"]
            edges[stamp(row["window_end_utc"])].append(edge)
            counts[edge["kind"]] += 1
    # Only node measurements are retained from snapshots. No stored relationships.
    for scale in ("fine", "combined"):
        path = Path(scale) / "dataset/snapshots.jsonl"
        (tmp / path).parent.mkdir(exist_ok=True, parents=True)
        with (root / path).open() as src, (tmp / path).open("w") as dest:
            for line in src:
                r = json.loads(line)
                if r["phase"] not in ("normal", "incident"):
                    continue
                es = (
                    edges.get(stamp(r["window_end_utc"]), []) if scale == "fine" else []
                )
                nodes = [
                    dict(service=node["service"]) if node["service"] in hide else node
                    for node in r["nodes"]
                ]
                endpoints = {e[k] for e in es for k in ("caller", "callee")}
                nodes.extend(
                    {"service": x}
                    for x in sorted(endpoints - {n["service"] for n in nodes})
                )
                data = {
                    k: r[k] for k in ("phase", "window_start_utc", "window_end_utc")
                }
                print(
                    json.dumps(
                        dict(data, nodes=nodes, edges=es, messaging=[]),
                        ensure_ascii=False,
                    ),
                    file=dest,
                )
    # Pair timing in v2 is computed directly from the raw archive and bounded by phase.
    if hide:
        from dataclasses import asdict

        with gzip.open(g / "spans.jsonl.gz", "wt", compresslevel=1) as f:
            for span in spans.values():
                print(json.dumps(asdict(span), ensure_ascii=False), file=f)
    else:
        (g / "spans.jsonl.gz").symlink_to(
            (root / "combined/graph/spans.jsonl.gz").resolve()
        )
    (tmp / "modalities").symlink_to(
        (root / "modalities").resolve(), target_is_directory=True
    )
    # Separate message summaries are discarded by old.project. Async edges above remain.
    (g / "async_timing.csv").write_text("caller,callee,topic\n")
    return (
        selected,
        route_history(events, deps, failed, a, b),
        dict(
            spans=len(selected),
            additional_peer=extra_peers,
            **{
                k: counts[k]
                for k in (
                    "sync",
                    "async",
                    "failed_peer",
                    "failed_normal_unique",
                    "client_only",
                )
            },
        ),
    )


from collections import Counter
import numpy as np
import torch
import ingest
from rca_bench.data import T, SERVICES, require, make_input
from rca_bench.modalities import load_log, log_features, LOG_FIELDS
from rca_features import model_input
from rca_features.policy import check_feature
from observations import bins, enrich, transform, NS


from features import masked, logs, events
from rca_bench.evaluate import table, save_json
from rca_bench.metrics import ranking, measures, summary
from aggregate import aggregate
from rca_bench.data import sha
import random, time, statistics
from torch.nn import functional as F

v = obs.v
KEY = obs.KEY
ACTIVE = obs.ACTIVE


def legacy(root, ref, info, vocab, fit, hide):
    def code(group, key):
        d = vocab[group]
        if fit and key not in d and len(d) < 8192:
            d[key] = len(d) + 1
        return d.get(key, 0)

    a, b = info["a"], info["b"]
    d, gaps = ingest.windows(root / "fine/dataset/snapshots.jsonl", a, b, 4, 2)
    coarse, gaps20 = ingest.windows(
        root / "combined/dataset/snapshots.jsonl", a, b, 20, 5
    )
    names = {str(s): i for i, s in enumerate(d["names"])}
    require(list(names)[:18] == list(SERVICES), "Кандидаты")
    n = len(names)
    normal, _ = load_log(ref, "normal", a, a + 120, set())
    inc, _ = load_log(root, "incident", b, b + 60, set())
    normal = [r for r in normal if r["service"] not in hide]
    inc = [r for r in inc if r["service"] not in hide]
    log, _ = log_features(normal, inc, b, n)
    other, of = ingest.extras(root, b, d, coarse)
    valid = np.zeros_like(other, bool)
    valid[:, :18, 0] = True
    valid[:, :, 1:3] = other[:, :, 0:1] > 0
    for j, s in enumerate(coarse["names"]):
        if s in names:
            for t in range(8, T):
                valid[t, names[s], 3:] = np.isfinite(
                    coarse["node_z"][(2 * t - 16) // 5, j]
                )
    view = model_input(d, "with_pods")
    t, e = np.where(view["edge_seen"])
    u, v = view["edge_index"][:, e]
    more, mf, extra, ef, calls, audit = enrich(root, a, b, names, d["edge_keys"], t, e)
    x = []
    fields = []

    def add(vals, available, f):
        z, keys = masked(vals, available, f)
        x.append(z)
        fields.extend(keys)

    add(view["x"], view["x_valid"], view["x_fields"])
    add(other, valid, of)

    raw = np.concatenate([view["edge_attr"][t, e], extra], 1)
    ok = np.concatenate([view["edge_valid"][t, e], np.isfinite(extra)], 1)
    edge_fields = view["edge_fields"] + ef
    attr, af = masked(raw, ok, edge_fields)
    add(
        log.numpy().transpose(1, 0, 2),
        np.broadcast_to(np.arange(n)[None, :, None] < 18, (T, n, len(LOG_FIELDS))),
        LOG_FIELDS,
    )
    for k in fields + af:
        check_feature(k)
    inputs = make_input(np.concatenate(x, 2), t, u, v, attr)
    inputs.ops = torch.tensor(
        [code("ops", str(d["edge_keys"][j][2])) for j in e], dtype=torch.long
    )
    inputs.logs = events(logs(normal, inc, b, names), lambda h: code("logs", h), 7)
    inputs.calls = torch.empty((0, 11))
    audit.update(
        logs=len(inc),
        gaps=gaps,
        gaps20=gaps20,
        operations=len(e),
        red_coverage=float(np.isfinite(d["node_raw"][:, :18, :3]).mean()),
    )
    for key in ("calls", "logs", "ops"):
        a = getattr(inputs, key)
        require(torch.isfinite(a).all(), key)
        ids = a if key == "ops" else a[:, 1]
        audit[key + "_unknown"] = int((ids == 0).sum())
    return inputs, dict(x=fields, edge=af), audit, names


import numpy as np
from observations import bins, union_length, stats as dist, expand
from torch import nn
from rca_bench.data import Inputs
from flow3 import Flow3

PROFILE_NAME = "edges_delta"
DELTA = "contrast expected support current absent new deficit growth errors error_rate normal_error_rate excess_error unpaired_error response_error successful has_calls has_normal".split()
SEQ = "count ordinal depth duration_ms exclusive_ms error previous_error overlap parent_seen".split()


def encode(vocab, key, fit):
    if fit and key not in vocab and len(vocab) < 8192:
        vocab[key] = len(vocab) + 1
    return vocab.get(key, 0)


def route_history(events, deps, failed, a, b):
    # CLIENT operation is stable even if the SERVER operation cannot be observed.
    # An async delivery is a separate relation, indexed by topic and group.
    data = defaultdict(lambda: np.zeros((88, 5), dtype=np.float32))

    def add(key, s, server=None, unpaired=False):
        if excluded_service(key[1]):
            return
        if a * NS < s.end_ns <= (a + 120) * NS:
            start, n, offset = a, 59, 0
        elif b * NS < s.end_ns <= (b + 60) * NS:
            start, n, offset = b, 29, 59
        else:
            return
        err = s.status == "ERROR"
        resp = server is not None and server.status == "ERROR"
        arr = data[key]
        for t in bins(s.end_ns, start, n):
            row = arr[offset + t]
            row[0] += 1
            row[1] += int(err or resp)
            row[2] += int(err and unpaired)
            row[3] += int(resp)
            row[4] += int(not err and not resp and server is not None)

    for kind, c, d, _, system, topic in events:
        if kind == "sync":
            add((c.service, d.service, c.operation, "rpc"), c, d)
        else:
            add((c.service, d.service, d.operation, "async", system, topic, d.group), d)
    for c in deps:
        add((c.service, c.peer, c.operation, "rpc"), c, unpaired=True)
    for c, d, _ in failed:
        add((c.service, d, c.operation, "rpc"), c, unpaired=True)
    return data


def contrasts(data, ids, ops, fit):
    links = []
    attrs = []
    tokens = []
    for key, h in sorted(data.items()):
        u, v, op = key[:3]
        if u not in ids or v not in ids:
            continue
        base = h[:59]
        expected = float(base[:, 0].mean())
        support = float((base[:, 0] > 0).mean())
        prior = float(base[:, 1].sum() / max(1, base[:, 0].sum()))
        for t, (n, err, unpaired, response, success) in enumerate(h[59:]):
            if not expected and not n:
                continue
            links.append((ids[u] * 29 + t, ids[v] * 29 + t))
            tokens.append(encode(ops, json.dumps(["contrast", op, *key[3:]]), fit))
            rate = err / max(1, n)
            attrs.append(
                [
                    1,
                    np.log1p(expected),
                    support,
                    np.log1p(n),
                    n == 0,
                    expected == 0,
                    max(0, expected - n) / (expected + 1),
                    np.log1p(max(0, n - expected)),
                    np.log1p(err),
                    rate,
                    prior,
                    rate - prior if n and expected else 0,
                    np.log1p(unpaired),
                    np.log1p(response),
                    np.log1p(success),
                    n > 0,
                    expected > 0,
                ]
            )
    return (
        torch.tensor(links, dtype=torch.long).reshape(-1, 2).T,
        torch.tensor(attrs, dtype=torch.float32).reshape(-1, len(DELTA)),
        torch.tensor(tokens, dtype=torch.long),
    )


def trace_features(spans, ids, a, b, vocab, fit):
    # Reconstruct each trace independently. Chronology is distinct from parentage.
    # Only completed spans within the phase can supply values.
    ns = len(ids)
    own = np.full((88, ns, 8), np.nan)
    summaries = defaultdict(list)
    seq = defaultdict(lambda: [0.0] * len(SEQ))
    count = 0
    for start, n, offset in ((a, 59, 0), (b, 29, 59)):
        lo = start * NS
        hi = lo + (2 * n + 2) * NS
        traces = defaultdict(list)
        children = defaultdict(list)
        for s in spans.values():
            if not lo <= s.start_ns <= s.end_ns <= hi:
                continue
            if s.parent and s.parent_key != s.key and s.kind != "CONSUMER":
                children[s.parent_key].append((s.start_ns, s.end_ns))
            if s.service in ids and s.kind in ("SERVER", "CLIENT", "INTERNAL"):
                traces[s.trace_id].append(s)
        for group in traces.values():
            by_id = {s.span_id: s for s in group}
            previous = None
            ordinal = 0
            for s in sorted(
                group,
                key=lambda x: (x.start_ns, x.end_ns, x.kind, x.operation, x.span_id),
            ):
                exclusive = (
                    max(
                        0,
                        s.end_ns
                        - s.start_ns
                        - union_length(
                            sorted(children.get(s.key, ())), s.start_ns, s.end_ns
                        ),
                    )
                    / 1e6
                )
                node = ids[s.service]
                windows = bins(s.end_ns, start, n)
                if s.kind in ("SERVER", "INTERNAL"):
                    for t in windows:
                        summaries[
                            offset + t, node, 0 if s.kind == "SERVER" else 4
                        ].append(exclusive)
                if not offset or s.kind == "INTERNAL":
                    continue
                parent = by_id.get(s.parent)
                depth = 0
                seen = {s.span_id}
                p = parent
                while p is not None and p.span_id not in seen:
                    seen.add(p.span_id)
                    depth += 1
                    p = by_id.get(p.parent)
                overlap = previous is not None and previous.end_ns > s.start_ns
                prior_err = (
                    previous is not None and not overlap and previous.status == "ERROR"
                )

                # Adjacent transitions preserve operation order before pooling repeated traces.
                def tag(r):
                    return (r.kind, r.operation) if r else None

                token = (tag(parent), tag(previous), tag(s), overlap)
                ordinal += 1
                for t in windows:
                    r = seq[node * 29 + t, token, ordinal]
                    r[0] += 1
                    r[1] += ordinal
                    r[2] += depth
                    r[3] += s.duration
                    r[4] += exclusive
                    r[5] += s.status == "ERROR"
                    r[6] += prior_err
                    r[7] += overlap
                    r[8] += parent is not None
                previous = s
                count += 1
    for (t, node, j), values in summaries.items():
        own[t, node, j : j + 4] = dist(values)
    names = [
        "exclusive." + kind + "." + k
        for kind in ("server", "internal")
        for k in ("median", "p95", "p99", "std")
    ]
    values, fields = expand(own[:59], own[59:], names)
    x, cols = features.masked(values, np.isfinite(values), fields)
    rows = (
        (idx, json.dumps(key, ensure_ascii=False), [r[0]] + [v / r[0] for v in r[1:]])
        for (idx, key, position), r in seq.items()
    )
    calls = features.events(rows, lambda token: encode(vocab, token, fit), 9)
    return torch.from_numpy(x.transpose(1, 0, 2).copy()), cols, calls, count


def augment(z, schema, ids, spans, routes, a, b, voc, fit):
    extra, cols, z.calls, count = trace_features(spans, ids, a, b, voc["calls"], fit)
    z.x = torch.cat([z.x, extra], 2)
    schema["x"] += cols
    schema["sequence"] = SEQ
    links, attrs, ops = contrasts(routes, ids, voc["ops"], fit)
    z.links = torch.cat([z.links, links], 1)
    z.ops = torch.cat([z.ops, ops])
    z.attr = torch.block_diag(z.attr, attrs)
    schema["edge"] += ["delta." + k for k in DELTA]
    require(
        all(torch.isfinite(q).all() for q in (z.attr, z.x, z.calls)), "Nonfinite input"
    )
    return dict(
        contrast_rows=len(attrs),
        missing=int(attrs[:, 4].sum()),
        new_routes=int(attrs[:, 5].sum()),
        failed_unpaired=int((attrs[:, 12] > 0).sum()),
        ordered_spans=count,
        transition_rows=len(z.calls),
        unknown_transitions=int((z.calls[:, 1] == 0).sum()),
    )


def prepare(root, ref, info, voc, fit, hide):
    with tempfile.TemporaryDirectory(prefix="rca-rebuild-") as work:
        tmp = Path(work)
        spans, routes, audit = rebuild(root, tmp, info["a"], info["b"], hide)
        net, s, stats, ids = legacy(
            tmp, ref, info, dict(ops=voc["ops"], logs=voc["logs"], calls={}), fit, hide
        )
    case = Case(
        dict(info, target=obs.ACTIVE.index(info["source"])), None, {old.FULL: net}
    )
    c = old.project(case, s, old.RAW)
    schema = old.layout(s, old.RAW)
    z = c.inputs[obs.KEY]
    z.candidates = torch.tensor([obs.IDS])
    require(
        z.x.shape[1:] == (29, 132) and z.attr.shape[1] == 76 and not len(z.calls),
        str(z.attr.shape),
    )
    audit.update(augment(z, schema, ids, spans, routes, info["a"], info["b"], voc, fit))
    audit.update(
        {
            k: stats[k]
            for k in ("pairs", "logs", "gaps", "gaps20", "operations", "ops_unknown")
        }
    )
    for name in hide:
        j = ids[name]
        z.x[j].zero_()
        require(
            not (z.links[0] // 29 == j).any()
            and not (z.calls[:, 0].long() // 29 == j).any()
            and not (z.logs[:, 0].long() // 29 == j).any(),
            "Hidden sender " + name,
        )
    audit["to_hidden"] = sum(
        int((z.links[1] // 29 == ids[name]).sum()) for name in hide
    )
    return c, schema, audit


from inputs import windows, EDGE, KINDS, IDS, N, FIELDS


def local_data(root, ref, info, hide, vocab, fit):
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
    # Same empty edge dimensions and initialization as the previous local controls.
    base = [p + "." + f for p in ("log", "z") for f in EDGE] + KINDS + ["in_baseline"]
    ef = base + ["valid." + f for f in base]
    links = torch.empty((2, 0), dtype=torch.long)
    attr = torch.empty((0, len(ef)))
    ops = torch.empty(0, dtype=torch.long)
    audit = {}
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


@torch.inference_mode()
def evaluate(test, contract, out, seeds, methods):
    by = []

    for seed in seeds:
        dest = out / f"seed-{seed}"
        incidents = []
        predictions = []
        for m in methods:
            path = dest / (m + ".pt")
            require(sha(path) == path.with_suffix(".sha256").read_text(), str(path))
            profile = PROFILES[m]
            s = contract["schemas"][profile]
            voc = contract["vocabs"][profile]
            net = obs.model(m, s, voc)
            net.load_state_dict(
                torch.load(path, weights_only=True, map_location="cpu")["state"]
            )
            net.eval()
            rows = []
            for c in test[profile]:
                b = c.inputs[KEY]
                net(b)
                times = []
                for _ in range(5):
                    start = time.perf_counter_ns()
                    scores = net(b)[0]
                    times.append((time.perf_counter_ns() - start) / 1e6)
                require(len(scores) == 16 and scores.isfinite().all(), m)
                order = ranking(ACTIVE, scores.tolist())
                res, votes = measures(order, c.info["source"])
                meta = dict(method=m, profile=profile, trial=c.info["trial"])
                predictions.extend(dict(**meta, **p) for p in order)
                row = dict(
                    **meta,
                    source=c.info["source"],
                    cohort=c.info["cohort"],
                    variant=c.info["variant"],
                    ms=statistics.median(times),
                    **res,
                )
                rows.append(dict(**row, votes=votes))
                incidents.append(row)
            by.append(
                dict(
                    seed=seed,
                    split="test",
                    group="all",
                    method=m,
                    profile=profile,
                    n=len(rows),
                    **summary(rows),
                )
            )
        table(dest / "test_incidents.csv", incidents)
        table(dest / "test_predictions.csv", predictions)
    table(out / "by_seed.csv", by)
    return sorted(aggregate(by), key=lambda r: -r["accuracy"])


LOCAL = "local_only"
POOL = "local+pool"
GRAPH = "edges_delta"
METHODS = tuple(report_module.LABEL)
PROFILES = {
    m: (LOCAL if m in obs.PLAIN else POOL if m == "mlp_pool" else GRAPH)
    for m in METHODS
}
MODES = ("full", "fixed", "variable")


def new_contract():
    voc = {k: dict(ops={}, logs={}, calls={}) for k in (LOCAL, GRAPH)}
    voc[POOL] = dict(logs=voc[LOCAL]["logs"], ops=voc[GRAPH]["ops"], calls={})
    return dict(schemas={}, vocabs=voc, profiles=PROFILES, candidates=list(ACTIVE))


def one(root, ref, info, hide, contract, training):
    voc = contract["vocabs"]
    c, s, audit = prepare(root, ref, info, voc[GRAPH], training, hide)
    l, ls, _ = local_data(root, ref, info, hide, voc[LOCAL], training)
    a = l.inputs[KEY]
    b = c.inputs[KEY]
    require(
        len(b.x) >= N
        and b.attr.size(1) == 93
        and b.x.size(2) == 164
        and a.x.size(2) == 136,
        "Schema",
    )
    # Retain exactly the local controls' fields. Additional context nodes are never ranked.
    px = F.pad(a.x, (0, 0, 0, 0, 0, len(b.x) - N))
    pool = Inputs(px, b.links, b.attr, a.candidates)
    pool.ops, pool.calls, pool.logs = b.ops, a.calls, a.logs
    for name in hide:
        j = SERVICES.index(name)
        require(not b.x[j].any() and not a.x[j].any() and not pool.x[j].any(), name)
    schemas = {LOCAL: ls, GRAPH: s, POOL: dict(x=ls["x"], edge=s["edge"])}
    if not contract["schemas"] and training:
        contract["schemas"] = schemas
    require(schemas == contract["schemas"], "Схема изменилась")
    return {LOCAL: l, GRAPH: c, POOL: Case(c.info, None, {KEY: pool})}, audit


def load(entries, mode, masks, part, contract, folder, checked):
    cases = {p: [] for p in (LOCAL, POOL, GRAPH)}
    audit = []
    for i, (root, ref, info, done) in enumerate(entries, 1):
        v.verify(root, ref, done, checked)
        hide = obs.hidden(mode, masks, info["trial"])
        cs, quality = one(root, ref, info, hide, contract, part == "train")
        for p, c in cs.items():
            cases[p].append(c)
        audit.append(
            dict(
                trial=info["trial"],
                source=info["source"],
                cohort=info["cohort"],
                variant=info["variant"],
                marker=info["marker"],
                hidden=" ".join(hide),
                **quality,
            )
        )
        if i == 1 or i % 12 == 0:
            print(mode, part, i, "/", len(entries), flush=True)
    require(sum(r["sync"] for r in audit) > 0, "Нет sync")
    table(folder / (part + "_coverage.csv"), audit)
    return cases


def complete(dest, m):
    path = dest / (m + ".pt")
    digest = path.with_suffix(".sha256")
    return path.is_file() and digest.is_file() and sha(path) == digest.read_text()


def train(tr, va, contract, folder, seeds, epochs):
    for seed in seeds:
        dest = folder / f"seed-{seed}"
        dest.mkdir(exist_ok=True)
        for m in METHODS:
            if complete(dest, m):
                continue
            p = PROFILES[m]
            print(folder.name, seed, m, p, flush=True)
            fn = obs.fit
            fn(
                m,
                seed,
                tr[p],
                va[p],
                contract["schemas"][p],
                contract["vocabs"][p],
                dest,
                epochs,
            )
            require(complete(dest, m), m)


def smoke():
    from rca_flow_v2.check import synthetic
    from dataclasses import replace
    import contextlib, io

    timing.WIDTH, timing.STEP = 4, 2
    with tempfile.TemporaryDirectory() as work:
        base = Path(work)
        path = base / "sample"
        info = synthetic(path, True)
        info.update(source="cart", trial="synth", variant="50ms")
        # A visible client identifies a receiver without using that receiver's span.
        sp = path / "combined/graph/spans.jsonl.gz"
        with gzip.open(sp, "rt") as f:
            raw = [json.loads(line) for line in f]

        def write():
            with gzip.open(sp, "wt") as f:
                for r in raw:
                    print(json.dumps(r), file=f)

        for r in raw:
            if r["kind"] == "CLIENT" and r["service"] == "frontend":
                r["peer"] = "cart"
        write()
        for mode, hide in zip(MODES, [(), obs.FIXED, ("cart", "agent", "ad")]):
            folder = base / mode
            folder.mkdir()
            contract = new_contract()
            tr, quality = one(path, path, info, hide, contract, True)
            if hide:
                require(quality["to_hidden"] > 0, "peer")
                for r in raw:
                    if r["service"] in hide:
                        r["operation"] = "hidden_poison"
                        r["status"] = "ERROR"
                write()
            before = json.dumps(contract, sort_keys=True)
            va, _ = one(
                path,
                path,
                dict(info, source="ad", cohort="outage"),
                hide,
                contract,
                False,
            )
            require(before == json.dumps(contract, sort_keys=True), "Vocabulary")
            for p in tr:
                for k in ("x", "links", "attr", "ops", "calls", "logs", "candidates"):
                    require(
                        torch.equal(
                            getattr(tr[p].inputs[KEY], k), getattr(va[p].inputs[KEY], k)
                        ),
                        p + " " + k,
                    )
            test = {p: [tr[p], va[p]] for p in tr}
            with contextlib.redirect_stdout(io.StringIO()):
                train(test, test, contract, folder, SEEDS, 1)
                validation(
                    test, contract, folder, METHODS, folder / "validation_accuracy.csv"
                )
                result = evaluate(test, contract, folder, SEEDS, METHODS)
            require(
                len(result) == len(METHODS)
                and all(r["seeds"] == 3 and np.isfinite(r["accuracy"]) for r in result),
                "report",
            )
            print(mode, f"OK {len(METHODS)} × 3", flush=True)


def store_json(path, data):
    if path.exists():
        require(v.read(path) == data, "Несовместимый запуск " + str(path))
    else:
        tmp = path.with_suffix(".tmp")
        save_json(tmp, data)
        tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(
        description="Train RCA models and generate five reports"
    )
    parser.add_argument(
        "--campaign", type=Path, default=ROOT / "campaigns_rca/stable_v5"
    )
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--check", action="store_true")
    global METHODS, PROFILES
    parser.add_argument("--eight", action="store_true", help="Без MLP Pool")
    args = parser.parse_args()
    if args.resume and (args.resume / "settings.json").exists():
        args.eight = "mlp_pool" not in v.read(args.resume / "settings.json")["methods"]
    if args.eight:
        METHODS = tuple(m for m in METHODS if m != "mlp_pool")
        PROFILES = {m: PROFILES[m] for m in METHODS}
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.check:
        return smoke()
    base = args.campaign.resolve()
    require((base / "series.json").exists(), str(base / "series.json"))
    parts, masks = obs.plan(base)
    require(
        [len(parts[k]) for k in ("train", "validation", "test")] == [192, 96, 96]
        and len(ACTIVE) == 16,
        "split",
    )
    plan = [
        dict(
            split=part,
            trial=r["trial"],
            marker=r["marker"],
            source=r["source"],
            cohort=r["cohort"],
            variant=r["variant"],
            **{m: " ".join(obs.hidden(m, masks[part], r["trial"])) for m in MODES},
        )
        for part, entries in parts.items()
        for _, _, r, _ in entries
    ]
    settings = dict(
        plan=plan,
        series=sha(base / "series.json"),
        methods=list(METHODS),
        profiles=PROFILES,
        seeds=SEEDS,
        torch=str(torch.__version__),
        numpy=np.__version__,
        python=sys.version,
        script=sha(Path(__file__)),
        code={
            str(p.relative_to(ROOT)): sha(p)
            for name in (
                "rca_flow",
                "rca_flow_v2",
                "rca_flow_v3",
                "rca_ml_v2",
                "rca_observe",
                "rca_ablation",
                "rca_fast_v5",
                "rca_sync",
            )
            for p in (ROOT / name).rglob("*.py")
        },
    )
    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    if args.resume:
        out = args.resume.resolve()
        require(
            out.parent == results.resolve()
            and out.name.startswith("train-five-")
            and (out / "settings.json").is_file(),
            "Папка запуска",
        )
    else:
        out = Path(tempfile.mkdtemp(dir=results, prefix="train-five-"))
    store_json(out / "settings.json", settings)
    table(out / "masks.csv", plan)
    print("Результаты", out, flush=True)
    print(
        "Продолжить после остановки: python -B",
        Path(__file__).resolve(),
        "--resume",
        out,
        "--campaign",
        base,
        flush=True,
    )
    checked = {}
    for mode in MODES:
        folder = out / mode
        folder.mkdir(exist_ok=True)
        cfg = folder / "contract.json"
        if (
            cfg.exists()
            and (folder / "validation_accuracy.csv").exists()
            and all(
                complete(folder / f"seed-{seed}", m) for seed in SEEDS for m in METHODS
            )
        ):
            print(mode, f"{len(METHODS)*3} весов проверены")
            continue
        contract = new_contract()
        tr = load(
            parts["train"], mode, masks["train"], "train", contract, folder, checked
        )
        va = load(
            parts["validation"],
            mode,
            masks["validation"],
            "validation",
            contract,
            folder,
            checked,
        )
        store_json(cfg, contract)
        train(tr, va, contract, folder, SEEDS, 60)
        del tr
        validation(va, contract, folder, METHODS, folder / "validation_accuracy.csv")
        del va
    totals = []
    for mode in MODES:
        folder = out / mode
        contract = v.read(folder / "contract.json")
        te = load(parts["test"], mode, masks["test"], "test", contract, folder, checked)
        rows = evaluate(te, contract, folder, SEEDS, METHODS)
        require(
            len(rows) == len(METHODS)
            and all(r["n"] == 96 and r["seeds"] == 3 for r in rows),
            "Report",
        )
        table(folder / "summary.csv", rows)
        totals.extend(dict(scenario=mode, **r) for r in rows)
        del te
    table(out / "summary.csv", totals)
    report_module.report(out, base, args.eight)


@torch.inference_mode()
def validation(cases, contract, folder, methods, dest):
    rows = []
    for seed in SEEDS:
        for m in methods:
            directory = folder / f"seed-{seed}"
            require(complete(directory, m), str(directory / m))
            p = PROFILES[m]
            net = obs.model(m, contract["schemas"][p], contract["vocabs"][p])
            net.load_state_dict(
                torch.load(
                    directory / (m + ".pt"), map_location="cpu", weights_only=True
                )["state"]
            )
            net.eval()
            acc = []
            for c in cases[p]:
                scores = net(c.inputs[KEY])[0]
                require(len(scores) == 16 and scores.isfinite().all(), m)
                res, _ = measures(ranking(ACTIVE, scores.tolist()), c.info["source"])
                acc.append(res["accuracy"])
            rows.append(
                dict(method=m, profile=p, seed=seed, accuracy=statistics.mean(acc))
            )
    tmp = dest.with_suffix(".tmp")
    table(tmp, rows)
    tmp.replace(dest)


def restore_validation(run, campaign, mode, methods, dest):
    # Only the report directory receives files. Never fit a model here.
    torch.set_num_threads(1)
    cfg = v.read(run / "settings.json")
    require(sha(campaign / "series.json") == cfg["series"], "Другая серия")
    folder = run / mode
    for seed in SEEDS:
        for m in methods:
            require(
                complete(folder / f"seed-{seed}", m),
                f"Нет проверенных весов {mode} {m} {seed}",
            )
    parts, masks = obs.plan(campaign)
    entries = parts["validation"]
    refs = {r["trial"]: r for r in cfg["plan"] if r["split"] == "validation"}
    require(len(entries) == len(refs) == 96, "validation")
    for _, _, r, _ in entries:
        previous = refs[r["trial"]]
        require(
            previous["marker"] == r["marker"]
            and previous[mode].split()
            == list(obs.hidden(mode, masks["validation"], r["trial"])),
            "Маски или исходные данные изменились",
        )
    contract = v.read(folder / "contract.json")
    print(mode, "восстановление Validation по сохранённым весам", flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        va = load(
            entries, mode, masks["validation"], "validation", contract, Path(tmp), {}
        )
        validation(va, contract, folder, methods, dest)


if __name__ == "__main__":
    main()
