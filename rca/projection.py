from rca.data import Case, Inputs, require
from rca.features.schema import SPAN
from rca.inputs import KEY as FULL
from rca.modalities import LOG_FIELDS

RAW = "edges_only"


def select(schema):
    fields = [
        "p95_ms",
        "error_fraction",
        "requests_per_second",
        "p50_ms",
        "p99_ms",
        "restarts",
        "pod_count",
        "ready",
    ]
    fields += ["trace." + k + "." + f for k in ("SERVER", "INTERNAL") for f in SPAN]
    names = (
        {p + "." + f for p in ("log", "z", "coarse") for f in fields}
        | set(LOG_FIELDS)
        | {"coarse.has_server_metrics"}
    )
    names |= {"valid." + f for f in names}
    require(names <= set(schema["x"]), str(names - set(schema["x"])))
    return [i for i, f in enumerate(schema["x"]) if f in names]


def layout(s, p):
    require(p == RAW, p)
    return dict(x=[s["x"][i] for i in select(s)], edge=s["edge"])


def project(case, s, p):
    require(p == RAW, p)
    b = case.inputs[FULL]
    z = Inputs(b.x[:, :, select(s)], b.links, b.attr, b.candidates)
    z.ops = b.ops
    z.calls = b.calls[:0]
    z.logs = b.logs
    return Case(case.info, None, {FULL: z})
