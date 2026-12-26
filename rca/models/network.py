import torch
import torch.nn.functional as F
from torch import nn

from rca.data import Inputs
from rca.models.flow_v1 import FlowRCA

from . import NETWORKS


def reduce(values, score, index, n):
    mx = score.new_full((n,), -torch.inf).scatter_reduce_(
        0, index, score.detach(), "amax"
    )
    weights = (score - mx[index]).exp()
    weights = weights / score.new_zeros(n).index_add_(0, index, weights)[
        index
    ].clamp_min(1e-8)
    return values.new_zeros(n, values.size(1)).index_add_(
        0, index, values * weights[:, None]
    )


class EventAttention(nn.Module):
    def __init__(self, size, features):
        super().__init__()
        self.emb = nn.Embedding(size, 8, padding_idx=0)
        self.encode = nn.Sequential(
            nn.Linear(8 + features, 16), nn.SiLU(), nn.Linear(16, 13)
        )

    def forward(self, events, x):
        z = self.encode(torch.cat([self.emb(events[:, 1].long()), events[:, 2:]], 1))
        return reduce(
            z[:, :12], z[:, 12], events[:, 0].long(), x.size(0) * x.size(1)
        ).reshape(*x.shape[:2], 12)


class Directed(nn.Module):
    def __init__(self, h):
        super().__init__()
        self.messages = nn.Sequential(
            nn.Linear(3 * h, h), nn.SiLU(), nn.Linear(h, 2 * h + 2)
        )
        self.mix = nn.Sequential(nn.Linear(3 * h, h), nn.Tanh())
        self.gate = nn.Linear(3 * h, h)
        self.norm = nn.LayerNorm(h)

    def forward(self, x, links, edge):
        flat = x.flatten(0, 1)
        u, v = links
        m = self.messages(torch.cat((flat[u], flat[v], edge), 1))
        a, b = m[:, :-2].chunk(2, dim=1)
        inc = reduce(a, m[:, -2], v, len(flat))
        out = reduce(b, m[:, -1], u, len(flat))
        ctx = torch.cat([inc, out, inc - out], 1)
        active = flat.new_zeros(len(flat)).index_fill_(0, torch.cat([u, v]), 1)
        return self.norm(
            flat + active[:, None] * self.gate(ctx).sigmoid() * self.mix(ctx)
        ).view_as(x)


class Network(nn.Module):
    def __init__(self, method, schema, vocab, h=24):
        super().__init__()
        self.method = method
        self.logs = EventAttention(len(vocab["logs"]) + 1, 7)
        self.calls = EventAttention(len(vocab["calls"]) + 1, 9)
        self.ops = nn.Embedding(len(vocab["ops"]) + 1, 8, padding_idx=0)
        x = schema["x"] + [
            f"{p}.{i}" for p in ("logtoken", "calltoken") for i in range(12)
        ]
        e = schema["edge"] + [f"op.{i}" for i in range(8)]
        full = dict(x=x, edge=e)
        if method == "flow_v1":
            self.core = FlowRCA(full, h=h, graph=True)
        else:
            self.core = NETWORKS[method](len(x), len(e), h)

    def forward(self, b, aux=False):
        x = torch.cat([b.x, self.logs(b.logs, b.x), self.calls(b.calls, b.x)], 2)
        z = Inputs(x, b.links, torch.cat([b.attr, self.ops(b.ops)], 1), b.candidates)
        if aux:
            return self.core(z, True)
        return self.core(z)


def objective(scores, y, fault_logits, types, l1, l2):
    ce = F.cross_entropy(scores, y)
    fault = (
        F.cross_entropy(fault_logits, types)
        if fault_logits is not None
        else ce.new_zeros(())
    )
    positive = scores.gather(1, y[:, None])
    hard = scores.masked_fill(F.one_hot(y, scores.size(1)).bool(), -torch.inf).amax(
        1, keepdim=True
    )
    rank = F.softplus(hard - positive + 0.5).mean()
    return ce + l1 * fault + l2 * rank, (ce.detach(), fault.detach(), rank.detach())
