from pathlib import Path
import sys, random, argparse, tempfile, time, statistics, os

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(ROOT / k) for k in ("rca_flow_v2", "rca_flow_v3", "rca_ml_v2", "rca_flow", "")
]
import run as v
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from inputs import ACTIVE, IDS, KEY, N, FIXED, MODES, schedule, prepare
from rca_bench.data import sha, require, Case, Inputs
from rca_bench.evaluate import table, save_json
from rca_bench.metrics import ranking, measures, summary
from network import EventAttention, Ranker
from aggregate import aggregate
from flow3 import Flow3

PLAIN = ("mlp", "lstm", "transformer", "flow_v2_local")
METHODS = (
    *PLAIN,
    "mlp_pool",
    "graphsage",
    "gat",
    "graph_transformer",
    "flow_v1",
    "flow_v2",
    "flow_v2_ce",
    "flow_v3",
)
PROFILE = {
    m: (
        "local_only"
        if m in PLAIN
        else "local+pool" if m == "mlp_pool" else "edges_only"
    )
    for m in METHODS
}


class Control(nn.Module):
    """Shared MLP encoder, fixed mean pooling. No neighbor states or adjacency in the MLP."""

    def __init__(self, s, voc, h):
        super().__init__()
        self.logs = EventAttention(len(voc["logs"]) + 1, 7)
        self.ops = nn.Embedding(len(voc["ops"]) + 1, 8, padding_idx=0)
        self.mlp = Ranker("mlp", len(s["x"]) + 24 + 2 * (len(s["edge"]) + 9), 0, h)

    def forward(self, b):
        n, t, _ = b.x.shape
        data = torch.cat([b.attr, self.ops(b.ops)], 1)
        parts = [b.x, self.logs(b.logs, b.x), b.x.new_zeros(n, t, 12)]
        for idx in b.links:
            counts = torch.bincount(idx, minlength=n * t).to(b.x.dtype)[:, None]
            sums = b.x.new_zeros(n * t, data.shape[1]).index_add_(0, idx, data)
            parts.extend(
                [
                    (sums / counts.clamp_min(1)).reshape(n, t, -1),
                    counts.log1p().view(n, t, 1),
                ]
            )
        return self.mlp(Inputs(torch.cat(parts, 2), None, None, b.candidates))


def model(m, s, voc):
    if m == "mlp_pool":
        return Control(s, voc, 24)
    if m == "flow_v3":
        return Flow3(s, voc, h=24)
    return v.Network(m, s, voc, 24)


def local(cs):
    result = []
    for c in cs:
        b = c.inputs[KEY]
        z = Inputs(b.x, b.links[:, :0], b.attr[:0], b.candidates)
        z.ops, z.logs, z.calls = b.ops[:0], b.logs, b.calls
        result.append(Case(c.info, None, {KEY: z}))
    return result


def fit(m, seed, tr, va, s, voc, dest, epochs):
    path = dest / (m + ".pt")
    digest = path.with_suffix(".sha256")
    if path.exists() and digest.exists() and digest.read_text() == sha(path):
        return
    if m in PLAIN:
        tr, va = local(tr), local(va)
    torch.manual_seed(seed)
    net = model(m, s, voc)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.01)
    rng = random.Random(seed)
    best = float("inf")
    chosen = 0
    history = []
    aux = m in ("flow_v2", "flow_v2_local", "flow_v3")
    for ep in range(1, epochs + 1):
        ids = list(range(len(tr)))
        rng.shuffle(ids)
        net.train()
        total = 0.0
        for i in range(0, len(ids), 12):
            b, y, f = v.join([tr[j] for j in ids[i : i + 12]])
            opt.zero_grad(set_to_none=True)
            z, q = net(b, True) if aux else (net(b), None)
            l1, l2 = (
                (0.1, 0.1) if m == "flow_v3" else (0.2, 0.15) if aux else (0.0, 0.0)
            )
            loss, _ = v.objective(z, y, q, f, l1, l2)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
            opt.step()
            total += len(y) * loss.item()
        net.eval()
        with torch.no_grad():
            ce = 0.0
            for j in range(0, len(va), 12):
                b, y, _ = v.join(va[j : j + 12])
                ce += F.cross_entropy(net(b), y, reduction="sum").item()
        ce /= len(va)
        require(np.isfinite(ce), "validation")
        history.append(dict(epoch=ep, train=total / len(tr), validation=ce))
        if ce < best:
            chosen, best = ep, ce
            state = {k: x.detach().clone() for k, x in net.state_dict().items()}
        if ep - chosen >= 10:
            break
    table(dest / (m + "_history.csv"), history)
    v.atomic(
        path, dict(method=m, seed=seed, epoch=chosen, state=state, validation=best)
    )
    digest.write_text(sha(path))
    print(seed, m, "эпоха", chosen, "CE", round(best, 5), flush=True)


@torch.inference_mode()
def evaluate(test, s, voc, out, seeds, methods):
    by = []
    loc = local(test)
    for seed in seeds:
        dest = out / f"seed-{seed}"
        incidents = []
        predictions = []
        for m in methods:
            path = dest / (m + ".pt")
            require(sha(path) == path.with_suffix(".sha256").read_text(), str(path))
            net = model(m, s, voc)
            net.load_state_dict(
                torch.load(path, weights_only=True, map_location="cpu")["state"]
            )
            net.eval()
            rows = []
            for c in (loc if m in PLAIN else test):
                b = c.inputs[KEY]
                net(b)
                times = []
                for _ in range(5):
                    start = time.perf_counter_ns()
                    scores = net(b)[0]
                    times.append((time.perf_counter_ns() - start) / 1e6)
                require(len(scores) == 16 and scores.isfinite().all(), m)
                order = ranking(ACTIVE, scores.tolist())
                res, votes = measures(order, c.info["source"])
                meta = dict(method=m, profile=PROFILE[m], trial=c.info["trial"])
                predictions.extend(dict(**meta, **p) for p in order)
                row = dict(
                    **meta, source=c.info["source"], ms=statistics.median(times), **res
                )
                rows.append(dict(**row, votes=votes))
                incidents.append(row)
            by.append(
                dict(
                    seed=seed,
                    split="test",
                    group="all",
                    method=m,
                    profile=PROFILE[m],
                    n=len(rows),
                    **summary(rows),
                )
            )
        table(dest / "test_incidents.csv", incidents)
        table(dest / "test_predictions.csv", predictions)
    table(out / "by_seed.csv", by)
    return sorted(aggregate(by), key=lambda r: -r["accuracy"])


def plan(base):
    seen = set()
    parts = {}
    masks = {}
    for part in ("train", "validation", "test"):
        entries = []
        for entry in v.manifest(base, part):
            r = entry[2]
            if r["source"] not in ACTIVE:
                continue
            require(r["marker"] not in seen and r["b"] not in seen, "Повтор инцидента")
            seen.update((r["marker"], r["b"]))
            entries.append(entry)
        parts[part] = entries
        masks[part] = schedule([x[2] for x in entries], part)
    return parts, masks


def hidden(mode, mask, trial):
    return {"full": (), "fixed": FIXED, "variable": mask[trial]}[mode]


def load(part, entries, mode, mask, voc, s, out, checked):
    cases = []
    audit = []
    for i, (root, ref, info, done) in enumerate(entries, 1):
        v.verify(root, ref, done, checked)
        h = hidden(mode, mask, info["trial"])
        c, layout, stats = prepare(root, ref, info, h, voc, part == "train")
        if s is None:
            s = layout
        require(layout == s, "Изменилась схема")
        cases.append(c)
        audit.append(dict(trial=info["trial"], hidden=" ".join(h), **stats))
        if i % 12 == 0:
            print(mode, part, i, "/", len(entries), flush=True)
    table(out / (part + "_coverage.csv"), audit)
    require(sum(r["paired"] for r in audit) > 0, "Не найдено пар CLIENT/SERVER")
    print(
        mode,
        part,
        "вызовов к скрытым сервисам по peer",
        sum(r["hidden_peer"] for r in audit),
        "нераспознанных CLIENT",
        sum(r["unresolved"] for r in audit),
        flush=True,
    )
    if mode != "full" and not any(r["hidden_peer"] for r in audit):
        print(
            "Внимание. Нет подтверждённых CLIENT к скрытым сервисам. Проверьте peer в спанах.",
            flush=True,
        )
    return cases, s


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--campaign", type=Path, default=ROOT / "campaigns_rca/stable_v5"
    )
    parser.add_argument("--resume", type=Path)
    opt = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    parts, masks = plan(opt.campaign)
    rows = [
        dict(
            split=part,
            trial=r["trial"],
            source=r["source"],
            fault=r["cohort"],
            variant=r["variant"],
            marker=r["marker"],
            **{m: " ".join(hidden(m, masks[part], r["trial"])) for m in MODES},
        )
        for part, entries in parts.items()
        for _, _, r, _ in entries
    ]
    code = {
        str(p.relative_to(ROOT)): sha(p)
        for name in (
            "rca_observe",
            "rca_flow_v2",
            "rca_flow_v3",
            "rca_flow",
            "rca_ml_v2",
        )
        for p in (ROOT / name).rglob("*.py")
    }
    settings = dict(
        series=sha(opt.campaign / "series.json"),
        code=code,
        torch=str(torch.__version__),
        numpy=np.__version__,
        python=sys.version,
        methods=list(METHODS),
        seeds=v.SEEDS,
        profiles=PROFILE,
        candidates=list(ACTIVE),
        plan=rows,
    )
    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    if opt.resume:
        out = opt.resume.resolve()
        require(
            out.parent == results.resolve()
            and out.name.startswith("observe-")
            and v.read(out / "settings.json") == settings,
            "Для продолжения нужны те же данные, план и код",
        )
    else:
        out = Path(tempfile.mkdtemp(dir=results, prefix="observe-"))
        save_json(out / "settings.json", settings)
        table(out / "masks.csv", rows)
    print("Результаты", out, flush=True)
    checked = {}
    # Freeze all three scenarios before reading test features.
    for mode in MODES:
        folder = out / mode
        folder.mkdir(exist_ok=True)
        if (
            all(
                (folder / f"seed-{seed}" / (m + ".pt")).exists()
                and (folder / f"seed-{seed}" / (m + ".sha256")).exists()
                and sha(folder / f"seed-{seed}" / (m + ".pt"))
                == (folder / f"seed-{seed}" / (m + ".sha256")).read_text()
                for m in METHODS
                for seed in v.SEEDS
            )
            and (folder / "contract.json").exists()
        ):
            continue
        voc = dict(ops={}, logs={}, calls={})
        tr, s = load(
            "train", parts["train"], mode, masks["train"], voc, None, folder, checked
        )
        va, _ = load(
            "validation",
            parts["validation"],
            mode,
            masks["validation"],
            voc,
            s,
            folder,
            checked,
        )
        contract = dict(schema=s, vocab=voc)
        if (folder / "contract.json").exists():
            require(v.read(folder / "contract.json") == contract, "Контракт")
        save_json(folder / "contract.json", contract)
        for seed in v.SEEDS:
            dest = folder / f"seed-{seed}"
            dest.mkdir(exist_ok=True)
            for m in METHODS:
                print(mode, seed, m, flush=True)
                fit(m, seed, tr, va, s, voc, dest, 60)
        del tr, va
    totals = []
    for mode in MODES:
        folder = out / mode
        contract = v.read(folder / "contract.json")
        voc, s = contract["vocab"], contract["schema"]
        te, _ = load(
            "test", parts["test"], mode, masks["test"], voc, s, folder, checked
        )
        rows = evaluate(te, s, voc, folder, v.SEEDS, METHODS)
        table(folder / "summary.csv", rows)
        totals.append((mode, rows))
        del te
    for mode, rows in totals:
        v.display("test", mode, rows)
    print("Готово", out)


if __name__ == "__main__":
    main()
