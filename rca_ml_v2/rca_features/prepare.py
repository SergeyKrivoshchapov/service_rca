"""One trial per sample. No source, fault, time, review or recovery input."""

from collections import Counter
from .policy import clean_snapshot
import numpy as np
from .schema import (
    SERVICES,
    RED,
    NODE as SOURCE_NODE,
    TRACE,
    EDGE,
    MESSAGE,
    EDGE_KEY,
    MSG_KEY,
    EDGE_TYPES,
    MSG_TYPES,
    PODS,
    MIN_SCALE,
    spans,
    identity,
)


NODE = tuple(f for f in SOURCE_NODE if f not in {"cpu_cores", "memory_bytes"})

def moments(x, fields):
    good = np.isfinite(x)
    n = good.sum(axis=0)
    mean = np.nansum(x, axis=0) / np.maximum(n, 1)
    ss = np.nansum((x - mean) ** 2, axis=0)
    floors = [MIN_SCALE.get(k.split(".")[-1], 1.0) for k in fields]
    scale = np.maximum(np.sqrt(ss / np.maximum(n - 1, 1)), floors)
    return n, np.where(n >= 3, mean, np.nan), scale


def arrays(rows, names, ekeys, mkeys):
    keys = {"node": names, "edge": ekeys, "message": mkeys}
    indexes = {g: {k: i for i, k in enumerate(ids)} for g, ids in keys.items()}
    fields = {"node": NODE + TRACE, "edge": EDGE, "message": MESSAGE}
    result = {}
    for g, cols in fields.items():
        shape = (len(rows), len(keys[g]))
        result[g] = np.full((*shape, len(cols)), np.nan, dtype=np.float64)
        result[g + "_seen"] = np.zeros(shape, dtype=bool)

    def put(g, t, key, values):
        i = indexes[g][key]
        result[g + "_seen"][t, i] = True
        result[g][t, i] = [values.get(k) for k in fields[g]]

    for t, row in enumerate(rows):
        for node in row["nodes"]:
            extra = {
                f"trace.{kind}.{k}": v
                for kind, stats in spans(node).items()
                for k, v in stats.items()
            }
            put("node", t, node["service"], {**node, **extra})
        for edge in row["edges"]:
            put("edge", t, identity(edge, EDGE_KEY), edge)
        for msg in row["messaging"]:
            put("message", t, identity(msg, MSG_KEY), msg)
    return result


def pack(normal, incident):
    """Build aligned dense time series over a sparse, directed multigraph."""
    rows = [clean_snapshot(r) for r in normal + incident]
    names = list(SERVICES) + sorted(
        {n["service"] for r in rows for n in r["nodes"]} - set(SERVICES)
    )
    idx = {s: i for i, s in enumerate(names)}
    edges = sorted({identity(e, EDGE_KEY) for r in rows for e in r["edges"]})
    messages = sorted({identity(e, MSG_KEY) for r in rows for e in r["messaging"]})
    raw = arrays(rows, names, edges, messages)
    b = len(normal)
    out = dict(
        names=np.asarray(names),
        candidates=np.arange(len(SERVICES), dtype=np.int64),
        edge_index=np.asarray([(idx[e[0]], idx[e[1]]) for e in edges], dtype=np.int64)
        .reshape(-1, 2)
        .T,
        edge_keys=np.asarray(edges, dtype=str).reshape(-1, len(EDGE_KEY)),
        message_index=np.asarray([idx[m[0]] for m in messages], dtype=np.int64),
        message_keys=np.asarray(messages, dtype=str).reshape(-1, len(MSG_KEY)),
    )
    for g, fields in (("node", NODE + TRACE), ("edge", EDGE), ("message", MESSAGE)):
        ref, now = raw[g][:b], raw[g][b:]
        n, center, scale = moments(ref, fields)
        z = (now - center) / scale
        out[g + "_fields"] = np.asarray(fields)
        out[g + "_normal"] = ref
        out[g + "_raw"] = now
        out[g + "_z"] = np.where(np.abs(now - center) < 1e-12, 0.0, z)
        out[g + "_normal_count"] = n
        out[g + "_seen"] = raw[g + "_seen"][b:]
        out[g + "_normal_seen"] = raw[g + "_seen"][:b]
    # Caller on axis 1, callee on axis 2. Several operations can share a pair.
    for prefix in ("", "normal_"):
        seen = out["edge_" + prefix + "seen"]
        adj = np.zeros((len(seen), len(names), len(names)), dtype=bool)
        t, e = np.where(seen)
        u, v = out["edge_index"][:, e]
        adj[t, u, v] = True
        if prefix:
            out["normal_adj"] = adj.any(axis=0)
        else:
            out["adj"] = adj
    return out


def _features(data, group, keep):
    cols = list(data[group + "_fields"])
    ix = [cols.index(f) for f in keep]
    x = data[group + "_raw"][:, :, ix]
    z = data[group + "_z"][:, :, ix]
    # Fixed transforms. Values remain usable even when the baseline is insufficient.
    scales = [
        {"cpu_cores": 1000.0, "memory_bytes": 1 / 1048576.0}.get(k, 1.0) for k in keep
    ]
    levels = np.log1p(x * scales)
    return np.concatenate([levels, np.clip(z, -10.0, 10.0)], axis=-1), (
        [f"log.{f}" for f in keep] + [f"z.{f}" for f in keep]
    )


def _finite(x):
    return np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def model_input(data, profile="extended"):
    """Array views for time-series and graph networks. Labels are external."""
    if profile not in ("red", "extended", "with_pods"):
        raise ValueError(profile)
    if profile == "red":
        x = np.clip(data["node_z"][:, :, : len(RED)], -10.0, 10.0)
        names = ["z." + f for f in RED]
    else:
        keep = [
            f
            for f in NODE + TRACE
            if f != "has_server_metrics" and (profile == "with_pods" or f not in PODS)
        ]
        x, names = _features(data, "node", keep)
    result = dict(
        x=_finite(x),
        x_fields=names,
        x_valid=np.isfinite(x),
        candidates=data["candidates"],
        normal_adj=data["normal_adj"],
    )
    if profile == "red":
        return result
    result["adj"] = data["adj"]
    for group, kinds, col, fields in (
        ("edge", EDGE_TYPES, 3, EDGE),
        ("message", MSG_TYPES, 1, MESSAGE),
    ):
        keep = [f for f in fields if f not in ("median_ms", "in_baseline")]
        values, fn = _features(data, group, keep)
        seen = data[group + "_seen"]
        observed = data[group + "_normal_seen"].any(axis=0)
        labels = data[group + "_keys"][:, col]
        onehot = labels[:, None] == np.asarray(kinds)[None, :]
        static = np.column_stack((observed, onehot))
        # Unobserved operations are excluded by step(), including future operations.
        values = np.concatenate(
            (values, np.where(seen[:, :, None], static[None, :, :], np.nan)), axis=-1
        )
        result[group + "_attr"] = _finite(values)
        result[group + "_fields"] = fn + ["observed_in_normal"] + list(kinds)
        result[group + "_valid"] = np.isfinite(values)
        result[group + "_seen"] = seen
        result[group + "_index"] = data[group + "_index"]
    return result


def step(view, t):
    """One graph for message passing, with no phantom edges or future operations."""
    present = view["edge_seen"][t]
    msg = view["message_seen"][t]
    return dict(
        x=view["x"][t],
        edge_index=view["edge_index"][:, present],
        edge_attr=view["edge_attr"][t, present],
        message_index=view["message_index"][msg],
        message_attr=view["message_attr"][t, msg],
        candidates=view["candidates"],
    )


class Availability:
    """Coverage after normalization, before filling NaN."""

    def __init__(self):
        self.rows = Counter()

    def update(self, split, data):
        for g in ("node", "edge", "message"):
            seen = data[g + "_seen"]
            if g == "node":
                seen = np.ones_like(seen[:, : len(SERVICES)])
            for j, name in enumerate(data[g + "_fields"]):
                key = (split, g, str(name))
                self.rows[key, "total"] += int(seen.sum())
                for k in ("raw", "z"):
                    x = data[g + "_" + k][:, : seen.shape[1], j]
                    self.rows[key, k] += int(np.isfinite(x[seen]).sum())

    def report(self):
        for key in sorted({k for k, _ in self.rows}):
            s, g, f = key
            d = self.rows[key, "total"]
            raw, z = self.rows[key, "raw"], self.rows[key, "z"]
            yield dict(
                split=s,
                group=g,
                feature=f,
                total=d,
                raw=raw,
                z=z,
                raw_pct=round(100 * raw / d, 3) if d else "",
                z_pct=round(100 * z / d, 3) if d else "",
                lost_for_z=raw - z,
            )
