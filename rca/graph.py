import csv
import gzip
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

from rca.features.policy import allowed_edge, excluded_service
from rca.features.schema import EDGE_KEY
from rca.features.source import stamp

C = ROOT / "collector/engine"
sys.path[:0] = [str(C / "collector"), str(C)]
import jaeger_graph as graph

from rca.data import require

NS = 10**9

import numpy as np

from rca.observations import bins

assert Path(graph.__file__).resolve().parent == C / "collector"


def rebuild(root, tmp, a, b, hide, snapshots_only=False):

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
            for k in "observed_spans p95_ms observed_per_second error_fraction mean_ms median_ms error_count p99_ms server_p95_ms server_error_fraction".split():
                edge[k] = float(row[k]) if row[k] else None
            edge["p50_ms"] = edge["median_ms"]
            edges[stamp(row["window_end_utc"])].append(edge)
            counts[edge["kind"]] += 1

    for scale in ("fine",) if snapshots_only else ("fine", "combined"):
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

    if snapshots_only:
        return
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


def route_history(events, deps, failed, a, b):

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
