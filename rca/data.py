import csv
import hashlib
from dataclasses import dataclass

import numpy as np
import torch

from rca.features import SERVICES

N = len(SERVICES)
T = 29
PROFILES = ("red", "extended")


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    with path.open("rb") as f:
        return (
            hashlib.file_digest(f, "sha256").hexdigest()
            if hasattr(hashlib, "file_digest")
            else hashlib.sha256(f.read()).hexdigest()
        )


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


@dataclass
class Inputs:
    x: torch.Tensor
    links: torch.Tensor
    attr: torch.Tensor
    candidates: torch.Tensor


@dataclass
class Raw:
    red: torch.Tensor
    p95: torch.Tensor
    dst: torch.Tensor
    adj: torch.Tensor
    micro: object = None


@dataclass
class Case:
    info: dict
    raw: Raw
    inputs: dict


def make_input(x, t, u, v, attr):
    links = np.stack((u * T + t, v * T + t)).astype(np.int64)
    require(np.isfinite(x).all() and np.isfinite(attr).all(), "Нечисловые признаки")
    return Inputs(
        torch.from_numpy(np.ascontiguousarray(x.transpose(1, 0, 2))),
        torch.from_numpy(links),
        torch.from_numpy(attr),
        torch.arange(N)[None, :],
    )


def batch(cases, profile):
    blocks = [c.inputs[profile] for c in cases]
    offsets = np.cumsum([0] + [len(b.x) for b in blocks[:-1]])
    x = torch.cat([b.x for b in blocks])
    links = torch.cat(
        [b.links + int(o) * b.x.shape[1] for b, o in zip(blocks, offsets)], dim=1
    )
    attr = torch.cat([b.attr for b in blocks])
    ids = torch.cat([b.candidates + int(o) for b, o in zip(blocks, offsets)])
    return Inputs(x, links, attr, ids), torch.tensor(
        [int(c.info["target"]) for c in cases]
    )
