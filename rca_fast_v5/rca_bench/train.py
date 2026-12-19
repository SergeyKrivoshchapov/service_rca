"""Train on incidents and select the epoch by validation service loss."""

import torch, math, copy
from torch.nn import functional as F


def train(model, tr, va, epochs, faults=None):
    opt = torch.optim.AdamW(model.parameters(), lr=0.005, weight_decay=0.01)
    best = math.inf
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        if faults is None:
            loss = F.cross_entropy(model(tr[0]), tr[1])
        else:
            services, types = model.both(tr[0])
            loss = F.cross_entropy(services, tr[1]) + 0.5 * F.cross_entropy(types, faults)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        model.eval()
        with torch.no_grad():
            val = F.cross_entropy(model(va[0]), va[1]).item()
        if not math.isfinite(loss.item()) or not math.isfinite(val):
            raise ValueError("Нечисловая потеря")
        history.append(dict(epoch=epoch, train=loss.item(), validation=val))
        if val < best:
            best, weights, chosen = val, copy.deepcopy(model.state_dict()), epoch
    model.load_state_dict(weights)
    return chosen, history
