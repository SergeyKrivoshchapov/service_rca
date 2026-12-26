"""Directed edge contrasts + gated temporal service ranker."""

import torch
from torch import nn


class FlowRCA(nn.Module):
    def __init__(self, schema, h=24, graph=True):
        super().__init__()
        self.graph = graph
        fields = schema["edge"]
        self.cols = [
            fields.index(f)
            for f in (
                "log.p95_ms",
                "log.server_p95_ms",
                "log.error_fraction",
                "log.server_error_fraction",
                "sync",
            )
        ]
        self.local = nn.Sequential(
            nn.Linear(len(schema["x"]), h), nn.LayerNorm(h), nn.SiLU()
        )
        if graph:
            self.edge = nn.Sequential(
                nn.Linear(2 * h + len(fields) + 2, h), nn.SiLU(), nn.Linear(h, h + 1)
            )
            self.update = nn.Sequential(nn.Linear(3 * h, h), nn.Tanh())
            self.gate = nn.Linear(3 * h, h)
            nn.init.constant_(self.gate.bias, -1.0)
        self.rnn = nn.GRU(h, h, batch_first=True)
        self.time = nn.Linear(h, 1)
        self.head = nn.Sequential(
            nn.Linear(3 * h, h), nn.SiLU(), nn.Dropout(0.12), nn.Linear(h, 1)
        )

    @staticmethod
    def aggregate(m, idx, n):
        # Sparse softmax per service and time step, across observed operations.
        v, s = m[:, :-1], m[:, -1]
        peak = s.new_full((n,), -torch.inf).scatter_reduce_(0, idx, s.detach(), "amax")
        w = (s - peak[idx]).exp()
        w = w / w.new_zeros(n).index_add_(0, idx, w)[idx].clamp_min(1e-8)
        return v.new_zeros(n, v.size(-1)).index_add_(0, idx, v * w[:, None])

    def forward(self, b):
        x = self.local(b.x)
        if self.graph and b.links.numel():
            z = x.flatten(0, 1)
            u, v = b.links
            latency, server, err, serr, sync = b.attr[:, self.cols].unbind(1)
            contrast = torch.stack([(latency - server) * sync, (err - serr) * sync], 1)
            m = self.edge(torch.cat([z[u], z[v], b.attr, contrast], 1))
            inc = self.aggregate(m, v, len(z))
            out = self.aggregate(m, u, len(z))
            context = torch.cat([inc, out, inc - out], 1)
            x = (z + self.gate(context).sigmoid() * self.update(context)).view_as(x)
        states, _ = self.rnn(x)
        att = (states * self.time(states).softmax(1)).sum(1)
        seq = torch.cat([att, states.amax(1), states[:, -1]], 1)
        return self.head(seq).squeeze(-1)[b.candidates]
