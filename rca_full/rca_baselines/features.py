"""The scorer receives only these measurements, never a label or absolute time."""

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
import math
from statistics import mean, stdev
import torch

METRICS = ("p95_ms", "error_fraction", "requests_per_second")
FLOORS = (1.0, 0.01, 0.1)
EDGE_ID = ("caller", "callee", "operation", "kind", "system", "topic", "consumer_group")


@dataclass(frozen=True)
class Observation:
    names: tuple[str, ...]
    z: torch.Tensor  # [services, time, RED], NaN = unavailable
    adj: torch.Tensor  # [caller, callee] in normal operation
    slow: torch.Tensor  # [callee, step, operation], client p95 deviations


def timestamp(text):
    dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        raise ValueError("Ожидался часовой пояс")
    return dt.timestamp()


def numeric(row, key):
    value = row.get(key)
    if value is None:
        return None
    v = float(value)
    if not math.isfinite(v) or v < 0 or (key == "error_fraction" and v > 1):
        raise ValueError(f"Недопустимое значение {key}={value}")
    return v


def deviation(values, current, floor):
    if len(values) < 3 or current is None:
        return math.nan
    d = current - mean(values)
    return 0.0 if abs(d) < 1e-12 else d / max(stdev(values), floor)


def mapping(rows, key):
    result = {}
    for r in rows:
        k = key(r)
        if k in result:
            raise ValueError(f"Повтор в окне {k}")
        result[k] = r
    return result


def edge_id(e):
    return tuple(e.get(k) or "" for k in EDGE_ID)


def ordered(rows):
    out = sorted(rows, key=lambda x: timestamp(x["window_end_utc"]))
    ends = [timestamp(x["window_end_utc"]) for x in out]
    if len(ends) != len(set(ends)):
        raise ValueError("Повтор конца окна")
    return out


def prepare(normal, incident, steps):
    normal, incident = ordered(normal), ordered(incident)[:steps]
    if len(normal) < 3 or len(incident) != steps:
        raise ValueError("Мало окон нормы или инцидента")
    a = timestamp(normal[0]["window_start_utc"])
    b = timestamp(normal[-1]["window_end_utc"])
    c = timestamp(incident[0]["window_start_utc"])
    d = timestamp(incident[-1]["window_end_utc"])
    if not a < b <= c < d:
        raise ValueError("Норма пересекается со сбоем")
    widths = {
        round(timestamp(r["window_end_utc"]) - timestamp(r["window_start_utc"]), 4)
        for r in normal + incident
    }
    if len(widths) != 1 or min(widths) <= 0:
        raise ValueError("Разные длительности окон")
    for block in (normal, incident):
        for r, s in zip(block, block[1:]):
            if timestamp(s["window_end_utc"]) - timestamp(r["window_end_utc"]) != (5 if min(widths)==20 else 60):
                raise ValueError("Нарушен шаг окон")
    # Freeze candidates from healthy operation, including database/queue clients.
    names = {node["service"] for row in normal for node in row["nodes"]}
    history = defaultdict(list)
    for row in normal:
        for key, e in mapping(row["edges"], edge_id).items():
            names.update(key[:2])
            values = history[key]
            v = numeric(e, "p95_ms")
            if v is not None:
                values.append(v)
    names = tuple(sorted(names))
    if len(names) < 2 or not all(names):
        raise ValueError("Нужно минимум два именованных узла")
    idx = {s: i for i, s in enumerate(names)}
    n = len(names)
    adj = torch.zeros(n, n, dtype=torch.bool)
    for u, v, *_ in history:
        if u != v:
            adj[idx[u], idx[v]] = True
    z = torch.full((n, steps, 3), math.nan, dtype=torch.float64)
    operations = {k: i for i, k in enumerate(sorted(history))}
    slow = torch.full(
        (n, steps, max(1, len(operations))), math.nan, dtype=torch.float64
    )
    norm = [mapping(r["nodes"], lambda x: x["service"]) for r in normal]
    inc = [mapping(r["nodes"], lambda x: x["service"]) for r in incident]
    for node, i in idx.items():
        for k, (key, floor) in enumerate(zip(METRICS, FLOORS)):
            values = [numeric(t.get(node, {}), key) for t in norm]
            values = [v for v in values if v is not None]
            for j, t in enumerate(inc):
                z[i, j, k] = deviation(values, numeric(t.get(node, {}), key), floor)
    for j, row in enumerate(incident):
        for key, e in mapping(row["edges"], edge_id).items():
            if key not in history or key[3] not in ("sync", "client_only"):
                continue
            delta = deviation(history[key], numeric(e, "p95_ms"), 1.0)
            if math.isfinite(delta):
                i = idx[key[1]]
                slow[i, j, operations[key]] = delta
    return Observation(names, z, adj, slow), (a, b, c, d), widths.pop()
