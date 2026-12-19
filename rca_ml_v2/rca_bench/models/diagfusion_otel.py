"""Service-level adaptation of DiagFusion. Train-only event embedding and directed TAG filters."""

from collections import Counter
import math
import torch
from torch import nn
import torch.nn.functional as F
from ..data import N, SERVICES, Inputs


def documents(case):
    rows = [Counter() for _ in SERVICES]
    for _, s, event in case.events:
        rows[SERVICES.index(s)][event] += 1
    return rows


def fit_vocab(cases):
    df = Counter()
    for case in cases:
        for doc in documents(case):
            df.update(doc.keys())
    words = sorted(df, key=lambda w: (-df[w], w))[:4096]
    return dict(
        words=words,
        idf=[1 + math.log((1 + len(cases) * N) / (1 + df[s])) for s in words],
    )


def encode(case, vocab):
    idx = {k: i for i, k in enumerate(vocab["words"])}
    counts = torch.zeros(N, len(idx))
    for i, doc in enumerate(documents(case)):
        for t, n in doc.items():
            if t in idx:
                counts[i, idx[t]] = n
    x = F.normalize(counts * torch.tensor(vocab["idf"]), dim=1)
    links = case.raw.adj.nonzero().T.contiguous()
    case.inputs["events"] = Inputs(
        x[:, None], links, torch.empty(links.size(1), 0), torch.arange(N)[None]
    )
    return counts


def supervised_embedding(train, vocab, hidden):
    # FastText-style bag of words without subwords. Nearest-event replacement on training only.
    counts = torch.cat([encode(c, vocab) for c in train])
    y = torch.tensor(
        [
            i * 3
            + (
                1 + int(c.info["cohort"] == "delay")
                if i == int(c.info["target"])
                else 0
            )
            for c in train
            for i in range(N)
        ]
    )
    keep = counts.sum(1) > 0
    counts, y = counts[keep], y[keep]

    def fit(x, y):
        bag = nn.Sequential(
            nn.Linear(x.size(1), hidden, bias=False), nn.Linear(hidden, N * 3)
        )
        opt = torch.optim.Adam(bag.parameters(), lr=0.025)
        x = F.normalize(x, p=1, dim=1)
        for _ in range(35):
            opt.zero_grad()
            loss = F.cross_entropy(bag(x), y)
            loss.backward()
            opt.step()
        return bag[0].weight.detach()

    weights = fit(counts, y)
    ids = torch.where(y % 3 != 0)[0]
    if ids.numel() and counts.size(1) > 1:
        copies = counts[ids].clone()
        emb = F.normalize(weights.T, dim=1)
        for row in copies:
            i = int(torch.multinomial(row, 1).item())
            similarity = emb @ emb[i]
            similarity[i] = -torch.inf
            row[i] -= 1
            row[int(similarity.argmax())] += 1
        weights = fit(torch.cat([counts, copies]), torch.cat([y, y[ids]]))
    return weights


class TAG(nn.Module):
    def __init__(self, h):
        super().__init__()
        self.filter = nn.Linear(5 * h, h)

    def forward(self, h, links):
        parts = [h]
        for u, v in (links, links.flip(0)):
            out = torch.bincount(u, minlength=len(h)).float().clamp_min(1)
            inc = torch.bincount(v, minlength=len(h)).float().clamp_min(1)
            scale = (out[u] * inc[v]).rsqrt()[:, None]
            x = h
            for _ in range(2):
                x = torch.zeros_like(h).index_add_(0, v, x[u] * scale)
                parts.append(x)
        return F.relu(self.filter(torch.cat(parts, dim=1)))


class Model(nn.Module):
    def __init__(self, width, edge_dim, hidden):
        super().__init__()
        self.embedding = nn.Linear(width, hidden, bias=False)
        self.embedding.requires_grad_(False)
        self.a = TAG(hidden)
        self.b = TAG(hidden)
        self.service = nn.Linear(hidden, N)
        self.fault = nn.Linear(hidden, 2)

    def both(self, b):
        x = self.embedding(b.x[:, 0])
        x = self.b(self.a(x, b.links), b.links)
        pooled = x[b.candidates].amax(1)
        return self.service(pooled), self.fault(pooled)

    def forward(self, b):
        return self.both(b)[0]
