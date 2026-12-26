from rescore import ROOT, BASE, KEEP, SEEDS, SERVICES, ensure, output, score
import sys, argparse, random, json
from pathlib import Path

sys.path[:0] = [str(ROOT / "rca_flow_v2"), str(ROOT / "rca_flow")]
import torch, numpy as np
from torch import nn
from torch.nn import functional as F
from rca_bench.data import batch, Case, Inputs, sha
from rca_bench.modalities import load_log, log_features, LOG_FIELDS
from rca_bench.net import Ranker
from rca_bench.evaluate import evaluate, save_json, table
from rca_features.schema import SPAN
from rca_features.prepare import moments
from features import events, logs, masked
from network import EventAttention
from ingest import manifest, read, stamp
from aggregate import aggregate

PROFILE = "local_only"
METHODS = ("mlp", "lstm", "transformer")
FIELDS = [
    "p95_ms",
    "error_fraction",
    "requests_per_second",
    "p50_ms",
    "p99_ms",
    "restarts",
    "pod_count",
    "ready",
    "has_server_metrics",
]
TRACE = ["trace." + kind + "." + f for kind in ("SERVER", "INTERNAL") for f in SPAN]
N = len(SERVICES)


def windows(path, a, b, width, step):
    normal, incident = [
        np.full((1 + (duration - width) // step, N, len(FIELDS + TRACE)), np.nan)
        for duration in (120, 60)
    ]
    seen = set()
    with path.open() as f:
        for line in f:
            row = json.loads(line)
            phase = row["phase"]
            if phase not in ("normal", "incident"):
                continue
            data, start = (normal, a) if phase == "normal" else (incident, b)
            left = stamp(row["window_start_utc"])
            i = int((left - start) // step)
            ensure(
                left == start + i * step
                and stamp(row["window_end_utc"]) == left + width
                and 0 <= i < len(data)
                and (phase, i) not in seen,
                str(path),
            )
            seen.add((phase, i))
            touched = set()
            for node in row["nodes"]:
                s = node["service"]
                if s not in SERVICES:
                    continue
                ensure(s not in touched, s)
                touched.add(s)
                activity = node.get("trace_activity") or {}
                values = [node.get(k) for k in FIELDS] + [
                    (activity.get(kind) or {}).get(k)
                    for kind in ("SERVER", "INTERNAL")
                    for k in SPAN
                ]
                data[i, SERVICES.index(s)] = values
    ensure(
        any(p == "normal" for p, _ in seen) and any(p == "incident" for p, _ in seen),
        str(path),
    )
    _, mu, sd = moments(normal, FIELDS + TRACE)
    return incident, ((incident - mu) / sd).clip(-10, 10)


def build(root, ref, info, vocab, fit):
    a, b = info["a"], info["b"]
    raw, z = windows(root / "fine/dataset/snapshots.jsonl", a, b, 4, 2)
    _, slow = windows(root / "combined/dataset/snapshots.jsonl", a, b, 20, 5)
    coarse = np.full_like(z, np.nan)
    for i in range(8, 29):
        coarse[i] = slow[(2 * i - 16) // 5]
    norm, _ = load_log(ref, "normal", a, a + 120, set())
    inc, _ = load_log(root, "incident", b, b + 60, set())
    log, _ = log_features(norm, inc, b, N)
    values = np.concatenate(
        (np.log1p(raw), z, coarse, log.numpy().transpose(1, 0, 2)), 2
    )
    names = [
        prefix + "." + f for prefix in ("log", "z", "coarse") for f in FIELDS + TRACE
    ] + LOG_FIELDS
    x, cols = masked(values, np.isfinite(values), names)
    obj = Inputs(
        torch.from_numpy(x.transpose(1, 0, 2).copy()),
        torch.empty((2, 0), dtype=torch.long),
        torch.empty((0, 0)),
        torch.arange(N)[None],
    )

    def code(k):
        if fit and k not in vocab and len(vocab) < 8192:
            vocab[k] = len(vocab) + 1
        return vocab.get(k, 0)

    obj.logs = events(
        logs(norm, inc, b, {s: i for i, s in enumerate(SERVICES)}), code, 7
    )
    return obj, cols


def dataset(base, part, vocab, out, seen):
    cases = []
    checked = {}
    for root, ref, info, done in manifest(base, part):
        if part == "test" and info["source"] not in KEEP:
            continue
        ensure(info["b"] not in seen, "Повтор опыта")
        seen.add(info["b"])
        for path in [
            root / "fine/dataset/snapshots.jsonl",
            root / "combined/dataset/snapshots.jsonl",
            root / "incident.json",
            root / "audit.json",
        ] + [
            d / "modalities" / (p + ext)
            for d, p in ((ref, "normal"), (root, "incident"))
            for ext in (".json", ".jsonl.gz")
        ]:
            ensure(path.resolve().is_relative_to((base / part).resolve()), str(path))
            if path not in checked:
                checked[path] = sha(path)
            ensure(
                checked[path] == done["sha256"][str(path.relative_to(base / part))],
                str(path),
            )
        x, cols = build(root, ref, info, vocab, part == "train")
        cases.append(Case(info, None, {PROFILE: x}))
        if len(cases) % 24 == 0:
            print(part, len(cases), flush=True)
    ensure(len(cases) == dict(train=216, validation=108, test=96)[part], part)
    save_json(out / (part + "_index.json"), [c.info for c in cases])
    return cases, cols


class Local(nn.Module):
    def __init__(self, m, width, size):
        super().__init__()
        ensure(m in METHODS, m)
        self.log_event = EventAttention(size + 1, 7)
        self.model = Ranker(m, width + 12, 0, 24)

    def forward(self, b):
        x = torch.cat([b.x, self.log_event(b.logs, b.x)], -1)
        return self.model(Inputs(x, b.links, b.attr, b.candidates))


def join(cases):
    b, y = batch(cases, PROFILE)
    parts = []
    for i, c in enumerate(cases):
        z = c.inputs[PROFILE].logs.clone()
        z[:, 0] += i * N * 29
        parts.append(z)
    b.logs = torch.cat(parts)
    return b, y


def fit(m, seed, train, val, cols, vocab, folder):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = Local(m, len(cols), len(vocab))
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
    best = float("inf")
    chosen = 0
    hist = []
    for epoch in range(1, 61):
        order = list(range(len(train)))
        rng.shuffle(order)
        model.train()
        for i in range(0, len(order), 12):
            b, y = join([train[j] for j in order[i : i + 12]])
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(b), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
        model.eval()
        with torch.no_grad():
            total = 0.0
            for i in range(0, len(val), 12):
                b, y = join(val[i : i + 12])
                total += F.cross_entropy(model(b), y, reduction="sum").item()
        value = total / len(val)
        ensure(np.isfinite(value), "NaN")
        hist.append(dict(epoch=epoch, validation_ce=value))
        if value < best:
            chosen = epoch
            best = value
            state = {k: v.clone() for k, v in model.state_dict().items()}
        if epoch - chosen >= 10:
            break
    table(folder / (m + "_loss.csv"), hist)
    torch.save(
        dict(state=state, seed=seed, method=m, epoch=chosen), folder / (m + ".pt")
    )
    print(seed, m, "эпоха", chosen, "CE", round(best, 5), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, default=BASE)
    p.add_argument("--campaign", type=Path, default=ROOT / "campaigns_rca/stable_v5")
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out = output()
    print("Результаты", out, flush=True)
    score(a.base, out)
    ensure(
        read(a.base / "run.json")["series"] == sha(a.campaign / "series.json"),
        "Другая серия",
    )
    saved = read(a.base / "contract.json")
    vocab = {}
    seen = set()
    tr, cols = dataset(a.campaign, "train", vocab, out, seen)
    va, _ = dataset(a.campaign, "validation", vocab, out, seen)
    for key, cases in [("train", tr), ("validation", va)]:
        ensure([c.info["marker"] for c in cases] == saved[key], key + " изменён")
    save_json(out / "schema.json", dict(x=cols, edge=[], candidates=list(SERVICES)))
    save_json(out / "vocab.json", vocab)
    save_json(
        out / "run.json",
        dict(
            base=str(a.base.resolve()),
            series=sha(a.campaign / "series.json"),
            methods=list(METHODS),
            seeds=list(SEEDS),
            profile=PROFILE,
        ),
    )
    local = out / "local"
    local.mkdir()
    for seed in SEEDS:
        folder = local / f"seed-{seed}"
        folder.mkdir()
        for m in METHODS:
            fit(m, seed, tr, va, cols, vocab, folder)
    del tr
    test, _ = dataset(a.campaign, "test", vocab, out, seen)
    for part, cases in [("validation", va), ("test", test)]:
        rows = []
        for seed in SEEDS:
            folder = local / f"seed-{seed}"
            models = {}
            for m in METHODS:
                net = Local(m, len(cols), len(vocab))
                net.load_state_dict(
                    torch.load(
                        folder / (m + ".pt"), map_location="cpu", weights_only=True
                    )["state"]
                )
                models[m, PROFILE] = net.eval()
            rows += evaluate(part, cases, models, folder, 5, False)
        table(local / (part + "_summary.csv"), aggregate(rows))
    score(a.base, out, local)


if __name__ == "__main__":
    main()
