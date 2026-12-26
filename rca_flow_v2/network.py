import torch
from torch import nn
import torch.nn.functional as F
from rca_bench.net import Ranker
from rca_bench.data import Inputs
from model import FlowRCA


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


def group(k):
    k = k.removeprefix("valid.")
    if k.startswith(("logs.", "logtoken.")):
        return "logs"
    if k.startswith(("async.", "async2.", "dev.async2.", "messaging.")):
        return "async"
    if k.startswith(("in.", "out.")):
        return "edges"
    if k.startswith(("tree.", "dev.tree.", "calltoken.")) or ".trace." in k:
        return "trace"
    if k.split(".")[-1] in (
        "in_degree",
        "out_degree",
        "pagerank",
        "closeness",
        "betweenness",
    ):
        return "structure"
    if k.split(".")[-1] in ("restarts", "pod_count", "ready"):
        return "pod"
    return "metrics"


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


class V2(nn.Module):
    def __init__(self, schema, h, layers=2):
        super().__init__()
        self.parts = {}
        for i, k in enumerate(schema["x"]):
            self.parts.setdefault(group(k), []).append(i)
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.Linear(len(cols), h), nn.LayerNorm(h), nn.SiLU())
            for cols in self.parts.values()
        )
        self.importance = nn.Linear(h, 1)
        self.combine = nn.Sequential(
            nn.Linear(h * len(self.parts), h), nn.LayerNorm(h), nn.SiLU()
        )
        self.gru = nn.GRU(h, h, batch_first=True)
        self.async_idx = schema["edge"].index("async")
        self.sync_idx = schema["edge"].index("sync")
        self.encoders = nn.ModuleList(
            nn.Sequential(nn.Linear(len(schema["edge"]), h), nn.SiLU())
            for _ in range(3)
        )
        self.layers = nn.ModuleList(Directed(h) for _ in range(layers))
        self.combine_depth = nn.Linear(h * (layers + 1), h)
        self.time = nn.Linear(h, 1)
        self.head = nn.Sequential(
            nn.Linear(3 * h, h), nn.SiLU(), nn.Dropout(0.12), nn.Linear(h, 1)
        )
        self.fault = nn.Linear(3 * h, 2)

    def forward(self, b, aux=False):
        mods = torch.stack(
            [net(b.x[:, :, ix]) for net, ix in zip(self.blocks, self.parts.values())], 2
        )
        x = self.combine((mods * self.importance(mods).softmax(2)).flatten(2))
        h = self.gru(x)[0]
        states = [h]
        tag = torch.where(
            b.attr[:, self.sync_idx] > 0,
            0,
            torch.where(b.attr[:, self.async_idx] > 0, 1, 2),
        )
        e = h.new_zeros(len(tag), h.size(-1))
        for i, net in enumerate(self.encoders):
            use = tag == i
            e[use] = net(b.attr[use])
        for layer in self.layers:
            h = layer(h, b.links, e)
            states.append(h)
        h = states[0] + self.combine_depth(torch.cat(states, 2))
        seq = torch.cat([(self.time(h).softmax(1) * h).sum(1), h.amax(1), h[:, -1]], 1)[
            b.candidates
        ]
        scores = self.head(seq).squeeze(-1)
        if aux:
            return scores, self.fault((seq * scores.softmax(1).unsqueeze(-1)).sum(1))
        return scores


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
        if method.startswith("flow_v2"):
            self.core = V2(full, h, 0 if method == "flow_v2_local" else 2)
        elif method == "flow_v1":
            self.core = FlowRCA(full, h=h, graph=True)
        else:
            self.core = Ranker(method, len(x), len(e), h)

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
