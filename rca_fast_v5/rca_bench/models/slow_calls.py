import torch
from ..data import N


def score(obs):
    scores = obs.p95.new_full((N,), -torch.inf)
    if obs.p95.numel():
        peak = obs.p95.clamp_min(0).nan_to_num(nan=-torch.inf).amax(0)
        valid = obs.dst < N
        scores.scatter_reduce_(0, obs.dst[valid], peak[valid], reduce="amax")
    return scores.masked_fill(~scores.isfinite(), torch.nan)
