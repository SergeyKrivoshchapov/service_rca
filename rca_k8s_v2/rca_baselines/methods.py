"""One logit per service. The graph convention is caller -> callee."""

import math
import torch
from torch import nn
import torch.nn.functional as F

DEFAULT = ("max_deviation", "slow_calls", "mlp", "lstm", "graphsage", "gat")
EXTRA = ("random_walk", "transformer")
CLASSICAL = {"max_deviation", "slow_calls", "random_walk"}


def max_deviation(obs):
    x = obs.z.clone()
    x[:, :, :2].clamp_(min=0)
    x[:, :, 2].abs_()
    scores = x.nan_to_num(nan=-math.inf).amax((1, 2))
    return scores.masked_fill(~scores.isfinite(), math.nan)


def random_walk(obs):
    # Personalized random walk with restarts along dependency arrows.
    raw = max_deviation(obs)
    if not raw.isfinite().any():
        return raw
    seed = torch.log1p(raw.nan_to_num())
    if not seed.sum():
        return seed
    seed = seed / seed.sum()
    a = obs.adj.double()
    degree = a.sum(1, keepdim=True)
    p = torch.where(degree > 0, a / degree.clamp_min(1), seed[None, :])
    rank = seed
    for _ in range(100):
        new = 0.25 * seed + 0.75 * (rank @ p)
        if (rank - new).abs().max() < 1e-10:
            return new
        rank = new
    return rank


def classic(name, obs):
    if name == "slow_calls":
        scores = obs.slow.clamp_min(0).nan_to_num(nan=-math.inf).amax((1, 2))
        return scores.masked_fill(~scores.isfinite(), math.nan)
    if name == "random_walk":
        return random_walk(obs)
    if name == "max_deviation":
        return max_deviation(obs)
    raise ValueError(name)


class SAGE(nn.Module):
    """Mean GraphSAGE with separate incoming and outgoing neighbourhoods."""

    def __init__(self, h):
        super().__init__()
        self.proj = nn.Linear(3 * h, h)

    def forward(self, x, a):
        def pool(m):
            weights = m.float() / m.sum(-1, keepdim=True).clamp_min(1)
            return weights @ x

        return F.relu(
            self.proj(torch.cat((x, pool(a), pool(a.transpose(-1, -2))), dim=-1))
        )


class Attention(nn.Module):
    """Single-head additive graph attention, including a self-loop."""

    def __init__(self, h):
        super().__init__()
        self.w = nn.Linear(h, h, bias=False)
        self.left = nn.Linear(h, 1, bias=False)
        self.right = nn.Linear(h, 1, bias=False)

    def forward(self, x, a):
        z = self.w(x)
        logits = F.leaky_relu(self.left(z) + self.right(z).transpose(-1, -2), 0.2)
        mask = a | torch.eye(a.size(-1), device=a.device, dtype=torch.bool)
        weights = torch.softmax(logits.masked_fill(~mask, -torch.inf), -1)
        return weights @ z


class GAT(nn.Module):
    def __init__(self, h):
        super().__init__()
        self.outgoing = Attention(h)
        self.incoming = Attention(h)
        self.combine = nn.Linear(2 * h, h)

    def forward(self, x, a):
        u = self.outgoing(x, a)
        v = self.incoming(x, a.transpose(-1, -2))
        return F.elu(self.combine(torch.cat((u, v), dim=-1)))


class Scorer(nn.Module):
    def __init__(self, name, steps, hidden=16):
        super().__init__()
        self.name = name
        if name == "lstm":
            self.encoder = nn.LSTM(3, hidden, batch_first=True)
        elif name == "transformer":
            self.embed = nn.Linear(3, hidden)
            self.pos = nn.Parameter(torch.randn(1, steps, hidden) * 0.02)
            self.encoder = nn.TransformerEncoderLayer(
                hidden, 2, 2 * hidden, dropout=0.0, batch_first=True
            )
        elif name in ("mlp", "graphsage", "gat"):
            self.encoder = nn.Sequential(nn.Linear(steps * 3, hidden), nn.ReLU())
        else:
            raise ValueError(name)
        self.graph = (
            {"graphsage": SAGE, "gat": GAT}[name](hidden)
            if name in ("graphsage", "gat")
            else None
        )
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1)
        )

    def forward(self, z, a):
        # z: batch x nodes x steps x metrics. Impute missing deviations with zero.
        x = z.nan_to_num().clamp(-1e6, 1e6).float()
        x = x.sign() * torch.log1p(x.abs())
        b, n, t, f = x.shape
        if self.name == "lstm":
            _, (last, _) = self.encoder(x.reshape(b * n, t, f))
            h = last[-1].reshape(b, n, -1)
        elif self.name == "transformer":
            y = self.embed(x.reshape(b * n, t, f)) + self.pos
            h = self.encoder(y)[:, -1, :].reshape(b, n, -1)
        else:
            h = self.encoder(x.reshape(b, n, t * f))
        if self.graph is not None:
            h = h + self.graph(h, a)
        return self.head(h).squeeze(-1)


def fit(name, train, steps, epochs, seed):
    torch.manual_seed(seed)
    model = Scorer(name, steps)
    opt = torch.optim.AdamW(model.parameters(), lr=0.005, weight_decay=0.01)
    # Group by graph size, no padding or global service vocabulary.
    batches = []
    for n in sorted({len(c.obs.names) for c in train}):
        rows = [c for c in train if len(c.obs.names) == n]
        batches.append(
            (
                torch.stack([c.obs.z for c in rows]),
                torch.stack([c.obs.adj for c in rows]),
                torch.tensor([c.target for c in rows]),
            )
        )
    losses = []
    for _ in range(epochs):
        opt.zero_grad()
        loss = sum(
            F.cross_entropy(model(z, a), y, reduction="sum") for z, a, y in batches
        ) / len(train)
        if not torch.isfinite(loss):
            raise ValueError("Нечисловая функция потерь")
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(float(loss.detach()))
    return model.eval(), losses


@torch.inference_mode()
def score(name, model, obs):
    if name in CLASSICAL:
        return classic(name, obs).tolist()
    values = model(obs.z.unsqueeze(0), obs.adj.unsqueeze(0))[0]
    if not values.isfinite().all():
        raise ValueError("Нечисловой прогноз")
    return values.tolist()
