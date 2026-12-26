from torch import nn

from .common import Base


class Model(Base):
    steps = 1

    def setup(self, h, e):
        self.rnn = nn.LSTM(h, h, batch_first=True)

    def encode(self, h, b):
        _, (last, _) = self.rnn(h)
        return last[-1]
