from .models import ALGORITHMS, NETWORKS, REGISTRY

CLASSIC = tuple(ALGORITHMS)
NEURAL = tuple(NETWORKS)


def classic(name, obs):
    return ALGORITHMS[name][1](obs)


def Ranker(method, width, edge_dim, hidden=16):
    return REGISTRY[method](width, edge_dim, hidden)
