from collections import Counter
import numpy as np
import torch
import ingest
from rca_bench.data import T, SERVICES, require, make_input
from rca_bench.modalities import load_log, log_features, LOG_FIELDS
from rca_features import model_input
from rca_features.policy import check_feature
from observations import bins, enrich, transform, NS


def pooling(t, i, x, valid, n):
    total = np.zeros((T, n, x.shape[-1]), np.float32)
    count = np.zeros_like(total)
    np.add.at(total, (t, i), np.where(valid, x, 0))
    np.add.at(count, (t, i), valid)
    return total / np.maximum(count, 1), count > 0


def masked(x, valid, names):
    return np.concatenate([np.where(valid, x, 0), valid], -1).astype("f"), list(
        names
    ) + ["valid." + k for k in names]


def events(rows, codec, dim):
    a = np.asarray(
        [[i, codec(name), *v] for i, name, v in rows], dtype=np.float32
    ).reshape(-1, dim + 2)
    a[:, 2:] = transform(a[:, 2:])
    return torch.from_numpy(a)


def logs(norm, inc, b, names):
    ref = Counter((r["service"], r["template"]) for r in norm)
    freq = Counter()
    items = []
    for r in sorted(inc, key=lambda r: r["time_ns"]):
        s, h = r["service"], r["template"]
        for t in bins(r["time_ns"] + 1, b, T):
            freq[s, h, t] += 1
            items.append((s, h, t, r))
    for s, h, t, r in items:
        expected = ref[s, h] / 30
        yield names[s] * T + t, h, [
            freq[s, h, t],
            expected,
            freq[s, h, t] - expected,
            int(expected == 0),
            int(r["severity"] == "WARN"),
            int(r["severity"] in ("ERROR", "FATAL", "PANIC", "CRITICAL")),
            (r["time_ns"] - b * NS - t * 2 * NS) / (4 * NS),
        ]


def prepare(root, ref, info, vocab, fit):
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
    add(more, np.isfinite(more), mf)
    raw = np.concatenate([view["edge_attr"][t, e], extra], 1)
    ok = np.concatenate([view["edge_valid"][t, e], np.isfinite(extra)], 1)
    edge_fields = view["edge_fields"] + ef
    attr, af = masked(raw, ok, edge_fields)
    for ids, p in [(u, "out."), (v, "in.")]:
        add(*pooling(t, ids, raw, ok, n), [p + k for k in edge_fields])
    mt, mi = np.where(view["message_seen"])
    add(
        *pooling(
            mt,
            view["message_index"][mi],
            view["message_attr"][mt, mi],
            view["message_valid"][mt, mi],
            n,
        ),
        ["messaging." + k for k in view["message_fields"]]
    )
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
    inputs.calls = events(calls, lambda h: code("calls", h), 9)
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
    return inputs, dict(x=fields, edge=af), audit
