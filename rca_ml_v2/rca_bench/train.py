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
        loss = 0.0
        offset = 0
        total = sum(len(y) for x, y in tr)
        for x, y in tr:
            if faults is None:
                part = F.cross_entropy(model(x), y)
            else:
                services, types = model.both(x)
                part = F.cross_entropy(services, y) + 0.5 * F.cross_entropy(
                    types, faults[offset : offset + len(y)]
                )
            offset += len(y)
            part = part * (len(y) / total)
            part.backward()
            loss += part.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        model.eval()
        with torch.no_grad():
            val = sum(
                F.cross_entropy(model(x), y, reduction="sum").item() for x, y in va
            ) / sum(len(y) for x, y in va)
        if not math.isfinite(loss) or not math.isfinite(val):
            raise ValueError("Нечисловая потеря")
        history.append(dict(epoch=epoch, train=loss, validation=val))
        if val < best:
            best, weights, chosen = val, copy.deepcopy(model.state_dict()), epoch
    model.load_state_dict(weights)
    return chosen, history
