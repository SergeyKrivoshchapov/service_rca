import torch
from torch import nn
from network import EventAttention, Directed
from rca_bench.data import Inputs
from rca_features.schema import RED


def metrics(k):
    k = k.removeprefix("valid.")
    return k.split(".")[0] in ("log", "z", "coarse") and k.split(".", 1)[-1] in (
        *RED,
        "p50_ms",
        "p99_ms",
        "has_server_metrics",
    )


class Flow3(nn.Module):
    """Incident-specific mixture over direct evidence and 1..3 propagation steps."""

    def __init__(self, s, vocab, depth=3, h=32):
        super().__init__()
        self.logs = EventAttention(len(vocab["logs"]) + 1, 7)
        self.calls = EventAttention(len(vocab["calls"]) + 1, 9)
        self.ops = nn.Embedding(len(vocab["ops"]) + 1, 8, padding_idx=0)
        self.red = [
            i for i, k in enumerate(s["x"]) if metrics(k) and k.startswith("valid.")
        ]
        self.valid = [i for i, k in enumerate(s["x"]) if k.startswith("valid.")]
        self.cols = [
            s["edge"].index(k)
            for k in (
                "log.p95_ms",
                "log.server_p95_ms",
                "valid.log.server_p95_ms",
                "log.error_fraction",
                "log.server_error_fraction",
                "valid.log.server_error_fraction",
            )
        ]
        self.project = nn.Sequential(
            nn.Linear(len(s["x"]) + 24 + 2, h), nn.LayerNorm(h), nn.SiLU()
        )
        self.direct = nn.Sequential(
            nn.Linear(h * 29, h), nn.SiLU(), nn.Dropout(0.1), nn.Linear(h, 1)
        )
        self.gru = nn.GRU(h, h, batch_first=True)
        self.edge = nn.Sequential(
            nn.Linear(len(s["edge"]) + 10, h), nn.LayerNorm(h), nn.SiLU()
        )
        self.layers = nn.ModuleList(Directed(h) for _ in range(depth))
        self.pool = nn.Linear(h, 1)
        self.out = nn.Sequential(nn.Linear(3 * h, h), nn.SiLU(), nn.Linear(h, 1))
        self.gate = nn.Sequential(nn.Linear(3 * h + 2, h), nn.SiLU(), nn.Linear(h, 1))
        self.fault = nn.Linear(3 * h, 2)

    def forward(self, b, aux=False):
        q = torch.stack([b.x[:, :, i].mean(2) for i in (self.red, self.valid)], 2)
        x = self.project(
            torch.cat([b.x, self.logs(b.logs, b.x), self.calls(b.calls, b.x), q], 2)
        )
        h = x + self.gru(x)[0]
        states = [h]
        if self.layers:
            a, d, m, e, f, k = b.attr[:, self.cols].unbind(1)
            edge = self.edge(
                torch.cat(
                    [
                        b.attr,
                        self.ops(b.ops),
                        torch.stack([(a - d) * m, (e - f) * k], 1),
                    ],
                    1,
                )
            )
            for layer in self.layers:
                h = layer(h, b.links, edge)
                states.append(h)
        stack = torch.stack(states, 1)[b.candidates]
        z = torch.cat(
            [
                (self.pool(stack).softmax(-2) * stack).sum(-2),
                stack.amax(-2),
                stack[:, :, :, -1],
            ],
            -1,
        )
        coverage = q.mean(1)[b.candidates].unsqueeze(2).expand(*z.shape[:-1], 2)
        w = self.gate(torch.cat([z, coverage], -1)).softmax(2)
        rep = (w * z).sum(2)
        logits = self.direct(x[b.candidates].flatten(2)).squeeze(-1) + self.out(
            rep
        ).squeeze(-1)
        if aux:
            return logits, self.fault((logits.softmax(1).unsqueeze(-1) * rep).sum(1))
        return logits
