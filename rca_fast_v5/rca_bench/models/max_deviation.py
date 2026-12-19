import torch


def score(obs):
    z = obs.red.clone()
    z[:, :, :2].clamp_(min=0)
    z[:, :, 2].abs_()
    scores = z.nan_to_num(nan=-torch.inf).amax((0, 2))
    return scores.masked_fill(~scores.isfinite(), torch.nan)
