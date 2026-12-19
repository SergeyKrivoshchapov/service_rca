"""Shared service encoders and directed message passing in individual windows."""

import torch
from torch import nn
import torch.nn.functional as F
from ..data import T


class Neighbors(nn.Module):
    """One aggregation direction, with optional operation attributes."""

    def __init__(self, h, edge_dim, attention):
        super().__init__()
        self.msg = nn.Linear(h + edge_dim, h, bias=False)
        self.attention = attention
        if attention:
            self.query = nn.Linear(h, 1, bias=False)
            self.key = nn.Linear(h, 1, bias=False)

    def forward(self, h, center, neighbor, edge):
        out = torch.zeros_like(h)
        if not len(center):
            return out
        m = self.msg(torch.cat([h[neighbor], edge], dim=-1))
        if self.attention:
            logits = F.leaky_relu(self.query(h)[center] + self.key(m), 0.2).squeeze(-1)
            mx = h.new_full((len(h),), -torch.inf)
            mx.scatter_reduce_(0, center, logits.detach(), reduce="amax")
            w = (logits - mx[center]).exp()
        else:
            w = h.new_ones(len(center))
        norm = h.new_zeros(len(h)).index_add_(0, center, w)
        w = w / norm[center].clamp_min(1e-12)
        return out.index_add_(0, center, w[:, None] * m)


class Base(nn.Module):
    def __init__(self, width, edge_dim, hidden):
        super().__init__()
        self.node = nn.Sequential(nn.Linear(width, hidden), nn.ReLU())
        self.setup(hidden, edge_dim)
        self.head = nn.Sequential(
            nn.Linear(hidden * self.steps, hidden), nn.ReLU(), nn.Linear(hidden, 1)
        )

    steps = T

    def setup(self, h, e):
        pass

    def forward(self, b):
        h = self.encode(self.node(b.x), b)
        return self.head(h.flatten(1)).squeeze(-1)[b.candidates]


class Aggregator(Base):
    def setup(self, h, e):
        self.outgoing = Neighbors(h, e, self.attention)
        self.incoming = Neighbors(h, e, self.attention)
        self.mix = nn.Linear(3 * h, h)

    def encode(self, h, b):
        flat = h.flatten(0, 1)
        u, v = b.links
        out = self.outgoing(flat, u, v, b.attr)
        inc = self.incoming(flat, v, u, b.attr)
        msg = self.mix(torch.cat([flat, out, inc], dim=-1))
        return h + self.activation(msg).view_as(h)
