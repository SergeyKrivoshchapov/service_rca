import torch
import numpy as np
from flow3 import metrics
from rca_bench.data import Inputs, Case, T, SERVICES
from mask import client_evidence
from features import pooling
from rca_features.schema import GRAPH
from functools import lru_cache

KEY = "extended_v2"
IDS = [i for i, s in enumerate(SERVICES) if s not in ("accounting", "fraud-detection")]


@lru_cache(maxsize=8)
def columns(x, e):
    red = [i for i, k in enumerate(x) if metrics(k)]
    local = [
        i
        for i, k in enumerate(x)
        if k.removeprefix("valid.").startswith(("log.", "z.", "coarse.", "logs."))
        and k.split(".")[-1] not in GRAPH
    ]
    n = len(e) // 2
    assert list(e[n:]) == ["valid." + k for k in e[:n]]
    pooled = [
        [x.index(v + p + k) for v in ("", "valid.") for k in e[:n]]
        for p in ("out.", "in.")
    ]
    return red, local, pooled


def attach(c, base, s):
    b = c.inputs[KEY]
    path = base / c.info["split"] / c.info["trial"] / "combined/graph/spans.jsonl.gz"
    _, links, attr = client_evidence(path, c.info, list(SERVICES), s["edge"])
    # CLIENT-only records do not contain SERVER timings, even for paired calls.
    for k in (
        "observed_spans",
        "observed_per_second",
        "error_count",
        "error_fraction",
        "p50_ms",
        "p95_ms",
        "p99_ms",
        "mean_ms",
    ):
        attr[:, s["edge"].index("valid.log." + k)] = 1
    attr[:, s["edge"].index("valid.client_only")] = 1
    b.client = (torch.from_numpy(links.copy()), torch.from_numpy(attr))


def mask_case(c, s, kind, ids):
    if kind == "full":
        return c
    b = c.inputs[KEY]
    red, local, pool = columns(tuple(s["x"]), tuple(s["edge"]))
    hide = torch.zeros(len(b.x), dtype=torch.bool)
    hide[list(ids)] = True
    if kind == "metrics":
        x = b.x.clone()
        x[torch.where(hide)[0][:, None], :, red] = 0
        z = Inputs(x, b.links, b.attr, b.candidates)
        z.ops, z.calls, z.logs = b.ops, b.calls, b.logs
    else:
        assert kind in ("single", "loss")
        x = torch.zeros_like(b.x)
        x[:, :, local] = b.x[:, :, local]
        x[hide] = 0
        keep = ~hide[b.links // T].any(0)
        l, a = b.client
        u, v = l // T
        use = ~hide[u] & hide[v]
        links = torch.cat([b.links[:, keep], l[:, use]], 1)
        attr = torch.cat([b.attr[keep], a[use]], 0)
        z = Inputs(x, links, attr, b.candidates)
        z.ops = torch.cat([b.ops[keep], b.ops.new_zeros(int(use.sum()))])
        z.logs = b.logs[~hide[b.logs[:, 0].long() // T]]
        # Call tokens include RPC ancestry. Tree, graph centralities, async
        # and tokens have no complete per-source provenance. Suppress globally.
        z.calls = b.calls[:0]
        raw, valid = np.split(attr.numpy(), 2, axis=1)
        for link, cols in zip(links, pool):
            vals, ok = pooling(
                (link % T).numpy(), (link // T).numpy(), raw, valid > 0, len(x)
            )
            x[:, :, cols] = torch.from_numpy(
                np.concatenate([vals, ok], 2).transpose(1, 0, 2)
            )
    return Case(c.info, None, {KEY: z})


def plan(i, cycles):
    yield "full", 0, ()
    yield "loss", 0, ()
    for r, idx in enumerate(IDS):
        yield "single", r, (idx,)
    for j in range(cycles):
        p = np.random.default_rng([93827, i, j]).permutation(IDS)
        for r in range(4):
            q = np.roll(p, 4 * r)
            for k in (4, 8, 12):
                yield "loss", 4 * j + r, tuple(map(int, q[:k]))
            yield "metrics", 4 * j + r, tuple(map(int, q[:8]))
