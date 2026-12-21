"""Model telemetry policy. Collector/audit artifacts are never modified.

Only application observations enter the model. In particular k6 client edges
are synthetic measurements added by the collector, not OTLP relationships.
"""
from .schema import SERVICES, GRAPH, RED
from .structure import centralities

POLICY = "application-telemetry-no-k6-v1"
DEFAULT_RESULTS = "results/rca_ml_v2"

# These are collection/load/observability/control-plane services, not
# application dependencies. Real DB/cache/broker nodes remain eligible.
EXCLUDED = frozenset({
    "rca-load", "rca-tap", "load-generator", "k6", "locust",
    "jaeger", "prometheus", "opentelemetry-collector", "otel-collector",
    "otel-collector-agent", "grafana", "opensearch", "opamp-server",
    "telemetry-docs", "flagd", "flagd-ui", "chaos-mesh",
    "chaos-controller-manager", "chaos-daemon", "chaos-dns-server",
})


def excluded_service(name):
    name = str(name).strip().lower()
    return name in EXCLUDED or name.startswith(("rca-load-", "rca-tap-", "k6-", "load-generator-", "locust-", "chaos-", "otel-collector-", "opentelemetry-collector-", "flagd-"))


def allowed_edge(edge):
    return not (
        excluded_service(edge["caller"]) or excluded_service(edge["callee"])
        or str(edge["operation"]).lower().startswith("k6/")
    )


def clean_snapshot(row):
    """Project an old snapshot onto actual application telemetry before packing.

    Centralities in old snapshots were computed with synthetic k6 edges.
    Recompute all of them on each window, without inactive external nodes
    introduced by the collector's union over an entire experiment.
    """
    edges = [e for e in row["edges"] if allowed_edge(e)]
    messaging = [m for m in row["messaging"] if not excluded_service(m["service"])]
    seen = {e[k] for e in edges for k in ("caller", "callee")}
    seen.update(m["service"] for m in messaging)
    nodes = []
    for original in row["nodes"]:
        name = original["service"]
        if excluded_service(name):
            continue
        if (
            name not in SERVICES and name not in seen
            and not original.get("trace_activity")
            and not any(original.get(k) is not None for k in RED)
        ):
            continue
        node = dict(original)
        # Never reuse contaminated structural values, even if no synthetic edge
        # happens to be present in this particular window.
        for key in GRAPH:
            node.pop(key, None)
        nodes.append(node)
    if not nodes:
        return dict(nodes=[], edges=[], messaging=[])
    graph = centralities(sorted(n["service"] for n in nodes), edges)
    for node in nodes:
        node.update(graph[node["service"]])
    return dict(nodes=nodes, edges=edges, messaging=messaging)


def check_feature(name):
    """Fail closed for explicitly prohibited schema fields (including old caches)."""
    text = str(name).lower()
    parts = text.split(".")
    if (
        any(x in text for x in ("cpu", "memory", "inactive_file", "resource.", "k6/", "rca-load"))
        or any(p in {"probe", "k6", "target", "source", "cohort", "variant",
                     "scenario", "signal", "status", "review", "fault", "phase",
                     "trial", "repeat", "block", "recovery"} for p in parts)
    ):
        raise ValueError("Запрещённый признак " + str(name))
