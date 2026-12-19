from . import (
    max_deviation,
    slow_calls,
    random_walk,
    microrank,
    mlp,
    lstm,
    graphsage,
    gat,
    transformer,
    graph_transformer,
)

ALGORITHMS = {
    "max_deviation": ("red", max_deviation.score),
    "slow_calls": ("slow_edges", slow_calls.score),
    "random_walk": ("red", random_walk.score),
    "microrank": ("raw_traces", microrank.score),
}
NETWORKS = {
    m.__name__.rsplit(".", 1)[-1]: m.Model
    for m in (mlp, lstm, graphsage, gat, transformer, graph_transformer)
}

from . import diagfusion_otel

SPECIAL = {"diagfusion_otel": diagfusion_otel.Model}
REGISTRY = {**NETWORKS, **SPECIAL}
