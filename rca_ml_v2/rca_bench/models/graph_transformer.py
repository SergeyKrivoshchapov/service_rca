"""Sparse multi-head attention with directed keys and edge-conditioned values."""

import torch
from torch import nn
from .common import Base


class Model(Base):
    def setup(self, h, e):
        self.q = nn.Linear(h, h)
        self.kv = nn.Linear(h + e + 1, 2 * h)
        self.project = nn.Linear(h, h, bias=False)
        self.ff = nn.Sequential(nn.Linear(h, 2 * h), nn.GELU(), nn.Linear(2 * h, h))
        self.norm = nn.LayerNorm(h)
        self.final = nn.LayerNorm(h)

    def encode(self, h, b):
        flat = h.flatten(0, 1)
        if b.links.numel():
            u, v = b.links
            i, j = torch.cat([u, v]), torch.cat([v, u])
            sign = h.new_ones(len(i), 1)
            sign[len(u) :] = -1
            q = self.q(flat)[i].reshape(len(i), 2, -1)
            features = torch.cat([flat[j], b.attr.repeat(2, 1), sign], 1)
            k, value = self.kv(features).reshape(len(i), 2, 2, -1).unbind(1)
            logits = (q * k).sum(-1) / q.size(-1) ** 0.5
            mx = h.new_full((len(flat), 2), -torch.inf)
            mx.scatter_reduce_(
                0, i[:, None].expand_as(logits), logits.detach(), reduce="amax"
            )
            w = (logits - mx[i]).exp()
            den = h.new_zeros(mx.shape).index_add_(0, i, w)
            a = w / den[i].clamp_min(1e-12)
            msg = (value * a.unsqueeze(-1)).flatten(1)
            flat = flat + self.project(torch.zeros_like(flat).index_add_(0, i, msg))
        z = self.norm(flat)
        return self.final(z + self.ff(z)).view_as(h)
