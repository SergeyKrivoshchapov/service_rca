"""MicroRank adaptation for OTLP traces. No service labels used to partition traces."""

from collections import defaultdict, Counter
import gzip
import json
from datetime import datetime
import numpy as np
import torch
from ..data import SERVICES
from rca_features.policy import excluded_service


def epoch(t):
    return int(datetime.fromisoformat(t.replace("Z", "+00:00")).timestamp())


def exclusive(span, children):
    # Subtract union, including concurrent children only once.
    a, b = span["start_ns"], span["end_ns"]
    end = a
    occupied = 0
    for x, y in sorted((c["start_ns"], c["end_ns"]) for c in children):
        occupied += max(0, min(y, b) - max(x, end))
        end = max(y, end)
    return (b - a - occupied) / 1e6


def application_trace(group):
    # Preserve real application spans even if a synthetic load client is
    # their ancestor. Bypass excluded client/monitoring spans by parent ID.
    result = {}
    for key, span in group.items():
        if excluded_service(span["service"]):
            continue
        parent = span["parent"]
        visited = {key}
        while parent in group and excluded_service(group[parent]["service"]):
            if parent in visited:
                break
            visited.add(parent)
            parent = group[parent]["parent"]
        result[key] = dict(span, parent=parent)
    return result


def prepare(path, meta):
    ranges = [
        (epoch(meta[a]) * 10**9, epoch(meta[b]) * 10**9)
        for a, b in [("baseline_start", "baseline_end"), ("start", "end")]
    ]
    groups = defaultdict(dict)
    stats = Counter()
    with gzip.open(path, "rt") if path.suffix == ".gz" else path.open() as f:
        for line in f:
            s = json.loads(line)
            g = groups[s["trace_id"]]
            if s["span_id"] in g:
                raise ValueError(f"Дубль спана {path}")
            g[s["span_id"]] = s
    slo = defaultdict(list)
    incident = []
    op = lambda s: (s["service"], s["operation"])
    for group in groups.values():
        g = application_trace(group)
        if not g:
            continue
        roots = [s for s in g.values() if not s["parent"]]
        if len(roots) != 1 or any(
            s["parent"] and s["parent"] not in g for s in g.values()
        ):
            stats["broken"] += 1
            continue
        root = roots[0]
        lo = min(s["start_ns"] for s in g.values())
        hi = max(s["end_ns"] for s in g.values())
        part = next((k for k, (a, b) in enumerate(ranges) if a <= lo and hi <= b), None)
        if part is None:
            stats["outside_or_crossing"] += 1
            continue
        kids = defaultdict(list)
        for s in g.values():
            kids[s["parent"]].append(s)
        todo = [root]
        for s in todo:
            todo.extend(kids[s["span_id"]])
        if len(todo) != len(g) or any(s["start_ns"] > s["end_ns"] for s in todo):
            stats["broken"] += 1
            continue
        if part == 0:
            stats["reference"] += 1
            for s in todo:
                slo[op(s)].append(exclusive(s, kids[s["span_id"]]))
        else:
            ops = tuple(map(op, todo))
            links = frozenset((op(g[s["parent"]]), op(s)) for s in todo[1:])
            incident.append((ops, links, (root["end_ns"] - root["start_ns"]) / 1e6))
    threshold = {k: float(np.mean(v) + np.std(v)) for k, v in slo.items()}
    parts = ([], [])
    for ops, links, elapsed in incident:
        if not all(k in threshold for k in ops):
            stats["unknown_operation"] += 1
            continue
        flag = elapsed > 50 + sum(threshold[k] for k in ops)
        parts[int(flag)].append((frozenset(ops), links, len(ops)))
    stats.update(regular=len(parts[0]), abnormal=len(parts[1]))
    return tuple(matrix(p, i) for i, p in enumerate(parts)), dict(stats)


def matrix(rows, bad):
    if not rows:
        return None
    ids = sorted(set().union(*(r[0] for r in rows)))
    idx = {k: i for i, k in enumerate(ids)}
    i, j = np.array(
        [(idx[k], t) for t, row in enumerate(rows) for k in sorted(row[0])]
    ).T
    edges = sorted(set().union(*(r[1] for r in rows)))
    u, v = np.asarray([(idx[x], idx[y]) for x, y in edges], dtype=int).reshape(-1, 2).T
    kinds = Counter(r[0] for r in rows)
    freq = np.array([kinds[r[0]] for r in rows])
    prior = 1.0 / freq
    if bad:
        prior = 1.0 / (0.5 * freq / prior.sum() + 1.0 / np.array([r[2] for r in rows]))
    return ids, i, j, u, v, prior / prior.sum(), np.bincount(i), np.bincount(j)


def walk(m):
    if m is None:
        return {}
    ids, i, j, u, v, prior, cover, length = m
    n, t = len(ids), len(prior)
    op = np.full(n, 1.0 / (n + t))
    req = np.full(t, 1.0 / (n + t))
    degree = np.bincount(u, minlength=n)
    for _ in range(25):
        a = np.bincount(i, weights=req[j] / length[j], minlength=n)
        b = np.bincount(v, weights=op[u] / degree[u], minlength=n)
        c = 0.85 * np.bincount(j, weights=op[i] / cover[i], minlength=t) + 0.15 * prior
        op = 0.85 * (a + 0.01 * b)
        op /= op.max()
        req = c / c.max()
    return dict(zip(ids, zip(op * op.mean(), cover)))


def score(obs):
    good, bad = obs.micro
    scores = torch.full((len(SERVICES),), torch.nan, dtype=torch.float64)
    if bad is None or good is None:
        return scores
    normal = walk(good)
    for key, (w, count) in walk(bad).items():
        if key[0] not in SERVICES:
            continue
        nw, n = normal.get(key, (0, 0))
        ef, ep, nf = w * count, nw * n, w * (len(bad[5]) - count)
        val = ef**2 / max(ep + nf, 1e-7)
        k = SERVICES.index(key[0])
        if torch.isnan(scores[k]) or val > scores[k]:
            scores[k] = float(val)
    return scores
