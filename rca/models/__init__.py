from . import (
    gat,
    graph_transformer,
    graphsage,
    lstm,
    mlp,
    transformer,
)

NETWORKS = {
    m.__name__.rsplit(".", 1)[-1]: m.Model
    for m in (mlp, lstm, graphsage, gat, transformer, graph_transformer)
}
