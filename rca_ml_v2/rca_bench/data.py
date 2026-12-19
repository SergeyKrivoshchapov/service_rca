"""One observation per incident. Keep outcomes outside of graph batches."""

import csv
import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import torch

from rca_features import model_input, SERVICES
from rca_features.schema import RED, SPLITS, EDGE_KEY, MSG_KEY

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
    x: torch.Tensor  # [nodes, steps, features]
    links: torch.Tensor  # [2, observed operations], flattened node * steps + t
    attr: torch.Tensor  # [observed operations, features]
    candidates: torch.Tensor  # [incidents, 18]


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


def pool(t, idx, values, n):
    """Mean over observed operations of one direction per service and time."""
    sums = np.zeros((T, n, values.shape[1]), np.float32)
    count = np.zeros((T, n, 1), np.float32)
    np.add.at(sums, (t, idx), values)
    np.add.at(count, (t, idx), 1.0)
    return sums / np.maximum(count, 1.0)


def make_input(x, t, u, v, attr):
    links = np.stack((u * T + t, v * T + t)).astype(np.int64)
    require(np.isfinite(x).all() and np.isfinite(attr).all(), "Нечисловые признаки")
    return Inputs(
        torch.from_numpy(np.ascontiguousarray(x.transpose(1, 0, 2))),
        torch.from_numpy(links),
        torch.from_numpy(attr),
        torch.arange(N)[None, :],
    )


def convert(d):
    require(
        tuple(d["names"][:N]) == SERVICES
        and np.array_equal(d["candidates"], np.arange(N)),
        "Проверьте порядок кандидатов в NPZ",
    )
    n = len(d["names"])
    require(
        d["node_z"].shape[:2] == (T, n) and tuple(d["node_fields"][:3]) == RED,
        "Нужны 29 окон и схема RED rca_features",
    )
    require(
        d["normal_adj"].shape == (n, n) and d["edge_seen"].shape[0] == T,
        "Размерность графа",
    )
    # Classical scores use the original, unclipped z values.
    good = np.isin(d["edge_keys"][:, 3], ["sync", "client_only"]) & d[
        "edge_normal_seen"
    ].any(axis=0)
    p95 = list(d["edge_fields"]).index("p95_ms")
    raw = Raw(
        torch.from_numpy(d["node_z"][:, :N, :3].copy()),
        torch.from_numpy(d["edge_z"][:, :, p95][:, good].copy()),
        torch.from_numpy(d["edge_index"][1, good].copy()),
        torch.from_numpy(d["normal_adj"][:N, :N].copy()),
    )

    red = model_input(d, "red")
    src, dst = np.where(red["normal_adj"] & ~np.eye(n, dtype=bool))
    ts = np.repeat(np.arange(T), len(src))
    inputs = {
        "red": make_input(
            red["x"],
            ts,
            np.tile(src, T),
            np.tile(dst, T),
            np.empty((len(ts), 0), np.float32),
        )
    }
    schema = {"red": dict(x=red["x_fields"], edge=[])}

    view = model_input(d, "with_pods")
    t, e = np.where(view["edge_seen"])
    u, v = view["edge_index"][:, e]
    attr = view["edge_attr"][t, e]
    mt, m = np.where(view["message_seen"])
    mi = view["message_index"][m]
    msg = view["message_attr"][mt, m]
    extra = np.concatenate(
        (pool(t, u, attr, n), pool(t, v, attr, n), pool(mt, mi, msg, n)), axis=2
    )
    extra_names = [
        prefix + "." + name for prefix in ("out", "in") for name in view["edge_fields"]
    ]
    extra_names += ["messaging." + name for name in view["message_fields"]]
    for profile in PROFILES[1:]:
        excluded = set()
        if profile == "extended":
            excluded.update(("cpu_cores", "memory_bytes"))
        cols = [
            i
            for i, name in enumerate(view["x_fields"])
            if name.split(".", 1)[1] not in excluded
        ]
        x = np.concatenate([view["x"][:, :, cols], extra], axis=2)
        inputs[profile] = make_input(x, t, u, v, attr)
        schema[profile] = dict(
            x=[view["x_fields"][i] for i in cols] + extra_names,
            edge=view["edge_fields"],
        )
    return raw, inputs, schema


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
