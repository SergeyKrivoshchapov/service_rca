from torch.nn import functional as F

from .common import Aggregator


class Model(Aggregator):
    attention = False
    activation = staticmethod(F.relu)
