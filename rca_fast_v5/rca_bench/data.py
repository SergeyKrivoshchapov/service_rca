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
T = 9
PROFILES = ("red", "extended", "resources")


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
        tuple(d["names"][:N]) == SERVICES and np.array_equal(d["candidates"], np.arange(N)),
        "Проверьте порядок кандидатов в NPZ",
    )
    n = len(d["names"])
    require(
        d["node_z"].shape[:2] == (T, n) and tuple(d["node_fields"][:3]) == RED,
        "Нужны 9 окон и схема RED rca_features",
    )
    require(d["normal_adj"].shape == (n, n) and d["edge_seen"].shape[0] == T, "Размерность графа")
    # Classical scores use the original, unclipped z values.
    good = np.isin(d["edge_keys"][:, 3], ["sync", "client_only"]) & d["edge_normal_seen"].any(
        axis=0
    )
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
            red["x"], ts, np.tile(src, T), np.tile(dst, T), np.empty((len(ts), 0), np.float32)
        )
    }
    schema = {"red": dict(x=red["x_fields"], edge=[])}

    view = model_input(d, "extended")
    t, e = np.where(view["edge_seen"])
    u, v = view["edge_index"][:, e]
    attr = view["edge_attr"][t, e]
    mt, m = np.where(view["message_seen"])
    mi = view["message_index"][m]
    msg = view["message_attr"][mt, m]
    extra = np.concatenate((pool(t, u, attr, n), pool(t, v, attr, n), pool(mt, mi, msg, n)), axis=2)
    extra_names = [prefix + "." + name for prefix in ("out", "in") for name in view["edge_fields"]]
    extra_names += ["messaging." + name for name in view["message_fields"]]
    for profile in PROFILES[1:]:
        excluded = {"pod_count", "ready", "has_server_metrics", "restarts"}
        if profile == "extended":
            excluded.update(("cpu_cores", "memory_bytes"))
        cols = [
            i for i, name in enumerate(view["x_fields"]) if name.split(".", 1)[1] not in excluded
        ]
        x = np.concatenate([view["x"][:, :, cols], extra], axis=2)
        inputs[profile] = make_input(x, t, u, v, attr)
        schema[profile] = dict(
            x=[view["x_fields"][i] for i in cols] + extra_names, edge=view["edge_fields"]
        )
    return raw, inputs, schema


def batch(cases, profile):
    blocks = [c.inputs[profile] for c in cases]
    offsets = np.cumsum([0] + [len(b.x) for b in blocks[:-1]])
    x = torch.cat([b.x for b in blocks])
    links = torch.cat([b.links + int(o) * b.x.shape[1] for b, o in zip(blocks, offsets)], dim=1)
    attr = torch.cat([b.attr for b in blocks])
    ids = torch.cat([b.candidates + int(o) for b, o in zip(blocks, offsets)])
    return Inputs(x, links, attr, ids), torch.tensor([int(c.info["target"]) for c in cases])


def read_series(folder, campaign):
    summary = json.loads((folder / "summary.json").read_text())
    require(
        summary["prepared"]
        and summary["schema_version"] == 1
        and not summary["invalid"]
        and not summary["unknown"],
        "Проверьте summary.json подготовленной серии",
    )
    require(
        tuple(summary["candidates"]) == SERVICES
        and tuple(summary["edge_columns"]) == EDGE_KEY
        and tuple(summary["message_columns"]) == MSG_KEY,
        "Изменилась схема признаков",
    )
    require(
        json.loads((campaign / "complete.json").read_text()) == summary["input_sha256"],
        "campaigns_rca и results/features_rca принадлежат разным сериям",
    )
    info = read_csv(folder / "index.csv")
    coverage = read_csv(campaign / "coverage.csv")
    signals = {(r["split"], f"{int(r['id']):04d}/{r['trial']}"): r for r in coverage}
    require(
        len(info) == len(signals) == len(coverage) == 432 and len({r["file"] for r in info}) == 432,
        "Нужен полный набор из 432 разных опытов",
    )
    labels = {}
    for part in SPLITS:
        require(
            sha(campaign / part / "dataset.jsonl")
            == summary["input_sha256"][part]["dataset.jsonl"],
            f"Изменён датасет {part}",
        )
        path = campaign / part / "labels.csv"
        require(sha(path) == summary["input_sha256"][part]["labels.csv"], f"Изменён {path}")
        for r in read_csv(path):
            if r["phase"] == "incident":
                key = (part, r["trial"])
                labels.setdefault(key, []).append(r)
    sets = {sp: [] for sp in SPLITS}
    schema = None
    files = {"index.csv": sha(folder / "index.csv"), "coverage.csv": sha(campaign / "coverage.csv")}
    for r in info:
        split, trial = r["split"], r["trial"]
        key = (split, trial)
        signal = signals.pop(key)
        ls = labels.pop(key)
        require(
            len(ls) == T
            and all(
                all(
                    x[k] == r[k]
                    for k in ("source", "cohort", "status", "scenario", "reference", "variant")
                )
                for x in ls
            ),
            f"Разметка {key} отличается от labels.csv",
        )
        require(
            signal["fault"] == r["cohort"]
            and signal["signal"] in ("True", "False", "")
            and all(signal[k] == r[k] for k in ("source", "status", "variant"))
            and SERVICES.index(r["source"]) == int(r["target"]),
            f"Ошибка разметки {key}",
        )
        name = Path(r["file"])
        require(
            len(name.parts) == 2 and name.parts[0] == split and name.suffix == ".npz",
            f"Неверный путь {name}",
        )
        path = folder / name
        files[str(name)] = sha(path)
        with np.load(path, allow_pickle=False) as archive:
            d = {k: archive[k] for k in archive.files}
        raw, inputs, s = convert(d)
        if schema is None:
            schema = s
        require(schema == s, f"Несовместимые признаки {path}")
        sets[split].append(Case(dict(r, signal=signal["signal"]), raw, inputs))
    require(not labels and not signals, "Есть неиспользованные строки разметки")
    for split, rows in sets.items():
        pairs = Counter((c.info["source"], c.info["cohort"]) for c in rows)
        require(
            len(rows) == (216 if split=="train" else 108)
            and all(pairs[s, f] == (6 if split=="train" else 3) for s in SERVICES for f in ("outage", "delay")),
            f"Неполная выборка {split}",
        )
        print(
            f"{split:12} {len(rows)} опытов, подтверждено {sum(c.info['signal'] == 'True' for c in rows)}, "
            f"review {sum(c.info['status'] == 'review' for c in rows)}",
            flush=True,
        )
    return sets, schema, files
