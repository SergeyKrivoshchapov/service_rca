import torch
from .max_deviation import score as max_deviation


def score(obs):
    # Personalized random walk with restarts along dependency arrows.
    raw = max_deviation(obs)
    if not raw.isfinite().any():
        return raw
    seed = torch.log1p(raw.nan_to_num().double())
    if not seed.sum():
        return seed
    seed = seed / seed.sum()
    a = obs.adj.double()
    degree = a.sum(1, keepdim=True)
    p = torch.where(degree > 0, a / degree.clamp_min(1), seed[None, :])
    rank = seed
    for _ in range(100):
        new = 0.25 * seed + 0.75 * (rank @ p)
        if (rank - new).abs().max() < 1e-10:
            return new
        rank = new
    return rank
