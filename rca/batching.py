import torch

from rca.data import batch
from rca.inputs import KEY as PROFILE


def join(cases):
    b, y = batch(cases, PROFILE)
    blocks = [c.inputs[PROFILE] for c in cases]
    b.ops = torch.cat([v.ops for v in blocks])
    for key in ("calls", "logs"):
        offset = 0
        parts = []
        for v in blocks:
            a = getattr(v, key).clone()
            a[:, 0] += offset
            offset += len(v.x) * v.x.shape[1]
            parts.append(a)
        setattr(b, key, torch.cat(parts))
    return b, y, torch.tensor([int(c.info["cohort"] == "delay") for c in cases])


def atomic(path, obj):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)
