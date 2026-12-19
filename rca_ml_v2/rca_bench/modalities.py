"""Synchronize deployment logs, directed edges, anomaly tokens and trace projections."""

from collections import Counter
import timing as tm
import gzip, json, re
from pathlib import Path
import numpy as np
import torch
from .data import SERVICES, N, T, Inputs, require, sha, read_csv
from .models.microrank import prepare, epoch

LOG_FIELDS = ["logs.count", "logs.warn", "logs.error", "logs.templates", "logs.novel"]
METRICS = (
    "p50_ms",
    "p95_ms",
    "p99_ms",
    "requests_per_second",
    "error_fraction",
)


def load_log(root, phase, start, end, expected_absent):
    base = root / "modalities"
    index = json.loads((base / (phase + ".json")).read_text())
    require(
        (index["version"], index["phase"], index["start"], index["end"])
        == (1, phase, start, end),
        f"Неверный интервал логов {base}/{phase}",
    )
    places = index["placements"]
    require(
        set(index["absent"]) == expected_absent
        and set(places) == set(SERVICES) - expected_absent
        and set(places) == set(index["records"]),
        f"Неполный реестр Pod {base}",
    )
    with gzip.open(base / (phase + ".jsonl.gz"), "rt", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    counts = Counter()
    for r in rows:
        s = r["service"]
        require(
            start * 10**9 <= r["time_ns"] < end * 10**9
            and all(places[s][k] == r[k] for k in ("uid", "pod", "container"))
            and re.fullmatch("[0-9a-f]{24}", r["template"]),
            f"Неверная запись {base}",
        )
        counts[s] += 1
    require(
        all(counts[k] == v for k, v in index["records"].items()),
        f"Различается число логов {base}",
    )
    return rows, index


def log_features(norm, rows, start, n):
    known = {(r["service"], r["template"]) for r in norm}
    x = np.zeros((n, T, len(LOG_FIELDS)), np.float32)
    seen = set()
    events = []
    for r in rows:
        s = r["service"]
        key = (s, r["template"])
        severity = r["severity"]
        warn = severity == "WARN"
        error = severity in {"ERROR", "FATAL", "PANIC", "CRITICAL"}
        novel = key not in known
        t = (r["time_ns"] - start * 10**9) // 10**9
        i = SERVICES.index(s)
        for k in range(max(0, (t - tm.WIDTH) // tm.STEP + 1), min(T, t // tm.STEP + 1)):
            x[i, k] += (1, warn, error, (i, k, key) not in seen, novel)
            seen.add((i, k, key))
        if novel or warn or error:
            events.append([r["time_ns"], s, "L:" + severity + ":" + r["template"]])
    return torch.from_numpy(np.log1p(x)), events


def anomaly_events(d, start):
    events = []
    for k in range(T):
        stamp = (start + tm.WIDTH + tm.STEP * k) * 10**9 - 1
        for f in METRICS:
            a = list(d["node_fields"]).index(f)
            z = d["node_z"][k, :N, a]
            for i in np.where(np.abs(z) >= 3)[0]:
                events.append(
                    [stamp, SERVICES[i], "M:" + f + ("+" if z[i] > 0 else "-")]
                )
        fields = list(d["edge_fields"])
        for j in np.flatnonzero(d["edge_seen"][k]):
            caller, callee, operation, kind, *_ = d["edge_keys"][j].tolist()
            for f in ("p95_ms", "error_fraction", "observed_per_second"):
                z = d["edge_z"][k, j, fields.index(f)]
                if not (abs(z) >= 3 and (z > 0 or f == "observed_per_second")):
                    continue
                for s in sorted({caller, callee}.intersection(SERVICES)):
                    events.append(
                        [
                            stamp,
                            s,
                            f"T:{caller}>{callee}:{kind}:{operation}:{f}"
                            + ("+" if z > 0 else "-"),
                        ]
                    )
            if (
                kind.startswith("failed")
                or d["edge_raw"][k, j, fields.index("error_count")] > 0
            ):
                for s in sorted({caller, callee}.intersection(SERVICES)):
                    events.append(
                        [stamp, s, f"T:{caller}>{callee}:{kind}:{operation}:error"]
                    )
    return sorted(events)
