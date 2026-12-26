from collections import Counter

import numpy as np
import torch

from rca.data import T
from rca.observations import NS, bins, transform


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
        yield (
            names[s] * T + t,
            h,
            [
                freq[s, h, t],
                expected,
                freq[s, h, t] - expected,
                int(expected == 0),
                int(r["severity"] == "WARN"),
                int(r["severity"] in ("ERROR", "FATAL", "PANIC", "CRITICAL")),
                (r["time_ns"] - b * NS - t * 2 * NS) / (4 * NS),
            ],
        )
