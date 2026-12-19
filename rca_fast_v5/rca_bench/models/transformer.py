import torch
from torch import nn
from ..data import T


class Model(nn.Module):
    """Attention over the nine observed windows of each node separately."""

    def __init__(self, width, edge_dim, hidden):
        super().__init__()
        self.embed = nn.Linear(width, hidden)
        self.pos = nn.Parameter(torch.randn(1, T, hidden) * 0.02)
        self.encoder = nn.TransformerEncoderLayer(
            hidden, 2, 2 * hidden, dropout=0.0, batch_first=True
        )
        self.head = nn.Linear(hidden, 1)

    def forward(self, b):
        h = self.encoder(self.embed(b.x) + self.pos)
        return self.head(h[:, -1]).squeeze(-1)[b.candidates]
