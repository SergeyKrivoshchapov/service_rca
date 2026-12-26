import json
import random
from collections import Counter

import numpy as np

from rca.data import SERVICES, require
from rca.features.prepare import moments
from rca.features.schema import SPAN
from rca.ingest import stamp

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
