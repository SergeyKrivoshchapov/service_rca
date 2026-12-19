"""Names, units and minimum denominators for rca_6h."""

from math import isfinite

SPLITS = ("train", "validation", "test")
SERVICES = tuple(
    "frontend frontend-proxy cart checkout payment shipping currency quote "
    "product-catalog recommendation ad email image-provider accounting "
    "fraud-detection agent chatbot mcp".split()
)
RED = ("p95_ms", "error_fraction", "requests_per_second")
GRAPH = ("in_degree", "out_degree", "pagerank", "betweenness", "closeness")
PODS = ("pod_count", "ready")
RESOURCES = ("cpu_cores", "memory_bytes", "restarts")
NODE = RED + ("p50_ms", "p99_ms") + GRAPH + RESOURCES + PODS + ("has_server_metrics",)
SPAN = (
    "observed",
    "observed_per_second",
    "error_fraction",
    "p50_ms",
    "p95_ms",
    "p99_ms",
)
KINDS = ("SERVER", "CLIENT", "INTERNAL", "CONSUMER", "PRODUCER", "UNSPECIFIED")
TRACE = tuple(f"trace.{k}.{f}" for k in KINDS for f in SPAN)
MESSAGE = (
    "observed_spans",
    "observed_per_second",
    "error_count",
    "error_fraction",
    "p50_ms",
    "p95_ms",
    "p99_ms",
    "mean_ms",
    "median_ms",
)
SERVER = ("server_p95_ms", "server_error_fraction")
EDGE = MESSAGE + SERVER + ("in_baseline",)
EDGE_KEY = (
    "caller",
    "callee",
    "operation",
    "kind",
    "system",
    "topic",
    "consumer_group",
)
MSG_KEY = (
    "service",
    "kind",
    "system",
    "topic",
    "consumer_group",
    "operation",
    "action",
)
EDGE_TYPES = ("sync", "async", "client_only", "failed_peer", "failed_normal_unique")
MSG_TYPES = ("PRODUCER", "CONSUMER")
FIELDS = {"node": NODE, "trace": SPAN, "edge": EDGE, "messaging": MESSAGE}
BOOL = {"ready", "has_server_metrics", "in_baseline"}
INT = {
    "pod_count",
    "restarts",
    "observed",
    "observed_spans",
    "error_count",
    "in_degree",
    "out_degree",
}
MIN_SCALE = {
    "cpu_cores": 0.001,
    "memory_bytes": 1048576.0,
    "requests_per_second": 0.1,
    "observed_per_second": 0.05,
    "error_fraction": 0.01,
    "server_error_fraction": 0.01,
    "pagerank": 0.001,
    "closeness": 0.01,
    "betweenness": 0.01,
}


def applicable(row, key):
    if key in SERVER:
        return row.get("kind") == "sync"
    if key in RESOURCES + ("ready",):
        return row.get("pod_count") != 0
    return True


def classify(row, key):
    if not applicable(row, key):
        return "na" if row.get(key) is None else "invalid"
    if key not in row:
        return "absent"
    v = row[key]
    if v is None:
        return "null"
    if key in BOOL:
        return "valid" if isinstance(v, bool) else "invalid"
    if type(v) not in (int, float) or not isfinite(v) or v < 0:
        return "invalid"
    if key in INT and not float(v).is_integer():
        return "invalid"
    if (key.endswith("fraction") or key in GRAPH[2:]) and v > 1 + 1e-9:
        return "invalid"
    return "valid"


def spans(node):
    return {
        ("UNSPECIFIED" if k in ("0", "") else k): v
        for k, v in (node.get("trace_activity") or {}).items()
    }


def identity(row, fields):
    return tuple(row.get(k) or "" for k in fields)
