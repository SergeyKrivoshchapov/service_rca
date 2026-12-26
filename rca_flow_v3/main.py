from pathlib import Path
import sys, tempfile, argparse, random, time, statistics
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(ROOT / k) for k in ("rca_flow_v2", "rca_ml_v2", "rca_flow", "rca_robust", "")
]
import run as v
import torch, numpy as np
from torch.nn import functional as F
from rca_bench.data import require, sha, SERVICES
from rca_bench.metrics import ranking, measures, summary
from rca_bench.evaluate import table, save_json
from aggregate import aggregate
from flow3 import Flow3
from missing import attach, plan, mask_case, IDS, KEY

NAMES = [SERVICES[i] for i in IDS]
REF = [
    "mlp",
    "lstm",
    "transformer",
    "graphsage",
    "gat",
    "graph_transformer",
    "flow_v1",
    "flow_v2",
    "flow_v2_ce",
    "flow_v2_local",
]


def model(name, s, voc):
    if name == "mlp_aug":
        return v.Network("mlp", s, voc, 24)
    return Flow3(
        s, voc, depth={"flow_v3": 3, "flow_v3_local": 0, "flow_v3_one": 1}[name]
    )


def fit(name, seed, tr, va, s, voc, dest, epochs):
    path = dest / (name + ".pt")
    digest = path.with_suffix(".sha256")
    if digest.exists() and path.exists() and digest.read_text() == sha(path):
        return
    torch.manual_seed(seed)
    net = model(name, s, voc)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0015, weight_decay=0.01)
    rng = random.Random(seed)
    hist = []
    best = float("inf")
    chosen = 0
    for ep in range(1, epochs + 1):
        ids = list(range(len(tr)))
        rng.shuffle(ids)
        net.train()
        total = 0.0
        for start in range(0, len(ids), 12):
            cases = []
            for j in ids[start : start + 12]:
                kind = rng.choice(["full", "full", "metrics", "loss", "loss", "loss"])
                hidden = rng.sample(IDS, rng.choice([1, 4, 8, 12]))
                cases.append(mask_case(tr[j], s, kind, hidden))
            b, y, f = v.join(cases)
            opt.zero_grad(set_to_none=True)
            z, aux = net(b, True) if name != "mlp_aug" else (net(b), None)
            loss, _ = v.objective(z, y, aux, f, 0.1, 0.1)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
            opt.step()
            total += len(y) * loss.item()
        net.eval()
        vals = []
        with torch.no_grad():
            for subset in va:
                tot = 0.0
                for i in range(0, len(subset), 12):
                    b, y, _ = v.join(subset[i : i + 12])
                    tot += F.cross_entropy(net(b), y, reduction="sum").item()
                vals.append(tot / len(subset))
        score = 0.4 * vals[0] + 0.6 * vals[1]
        require(np.isfinite(score), "validation CE")
        hist.append(
            dict(
                epoch=ep,
                train=total / len(tr),
                full=vals[0],
                loss=vals[1],
                criterion=score,
            )
        )
        table(dest / (name + "_history.csv"), hist)
        if score < best:
            chosen, best = ep, score
            state = {k: t.detach().clone() for k, t in net.state_dict().items()}
        if ep == 1 or ep % 5 == 0:
            print(seed, name, ep, round(score, 4), flush=True)
        if ep - chosen >= 10:
            break
    v.atomic(path, dict(state=state, epoch=chosen, score=best, seed=seed, method=name))
    digest.write_text(sha(path))
    print(seed, name, "выбрана эпоха", chosen, flush=True)


def validation(va, s):
    masked = []
    for i, c in enumerate(va):
        rng = random.Random(571 + i)
        masked.append(mask_case(c, s, "loss", rng.sample(IDS, [4, 8, 12][i % 3])))
    return [va, masked]


@torch.inference_mode()
def evaluate(nets, test, s, cycles, out):
    groups = defaultdict(list)
    detail = []
    for i, c in enumerate(test):
        scenarios = list(plan(i, cycles))
        for start in range(0, len(scenarios), 5):
            part = scenarios[start : start + 5]
            b, _, _ = v.join([mask_case(c, s, k, h) for k, r, h in part])
            for (seed, m), net in nets.items():
                t = time.perf_counter()
                scores = net(b)[:, IDS].tolist()
                ms = (time.perf_counter() - t) * 1000 / len(part)
                for (k, r, h), scores1 in zip(part, scores):
                    require(np.isfinite(scores1).all(), m)
                    order = ranking(NAMES, scores1)
                    value, votes = measures(order, c.info["source"])
                    label = (
                        k
                        if k in ("full", "single")
                        else k + "_" + str(len(h) * 100 // len(IDS))
                    )
                    state = "hidden" if c.info["target"] in h else "visible"
                    row = dict(
                        seed=seed,
                        method=m,
                        scenario=label,
                        rep=r,
                        hidden=" ".join(SERVICES[j] for j in h),
                        state=state,
                        trial=c.info["trial"],
                        block=c.info["block"],
                        source=c.info["source"],
                        cohort=c.info["cohort"],
                        top=order[0]["service"],
                        ms=ms,
                        **value,
                    )
                    detail.append(row)
                    for sub in ["all", row["cohort"]] + ([state] if h else []):
                        groups[seed, m, label, sub].append(dict(**row, votes=votes))
        if (i + 1) % 6 == 0:
            print("test", i + 1, "/", len(test), flush=True)
    by = []
    for (seed, m, label, sub), g in groups.items():
        by.append(
            dict(
                seed=seed,
                method=m,
                profile=label,
                split="test16",
                group=sub,
                n=len(set(x["trial"] for x in g)),
                **summary(g),
            )
        )
    totals = aggregate(by)
    table(out / "incidents.csv", detail)
    table(out / "by_seed.csv", by)
    table(out / "summary.csv", totals)
    paired(groups, out)
    for sub in ("all", "hidden", "visible"):
        print("\nAccuracy, % ·", sub)
        labels = [
            "full",
            "metrics_50",
            "loss_0",
            "single",
            "loss_25",
            "loss_50",
            "loss_75",
        ]
        print("Метод".ljust(20), *(l.rjust(11) for l in labels))
        for m in dict.fromkeys(m for _, m in nets):
            pts = {
                r["profile"]: r["accuracy"]
                for r in totals
                if r["method"] == m and r["group"] == sub
            }
            print(
                m.ljust(20),
                *(
                    ("%11.2f" % (100 * pts[l]) if l in pts else "          —")
                    for l in labels
                ),
            )


def paired(groups, out):
    scores = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for (seed, m, label, sub), g in groups.items():
        for r in g:
            scores[label, sub][m][r["block"], r["trial"]].append(r["accuracy"])
    rows = []
    for (label, sub), data in scores.items():
        idx = sorted(data["flow_v3"])
        blocks = np.array([i[0] for i in idx])
        keys = np.unique(blocks)
        w = np.random.default_rng(42).multinomial(
            len(keys), np.ones(len(keys)) / len(keys), 10000
        ) @ (keys[:, None] == blocks)
        w = w / w.sum(1, keepdims=True)

        def means(m):
            return np.array([statistics.mean(data[m][i]) for i in idx])

        for m in data:
            if m == "flow_v3":
                continue
            delta = (means("flow_v3") - means(m)) * 100
            lo, hi = np.percentile(w @ delta, [2.5, 97.5])
            rows.append(
                dict(
                    scenario=label,
                    group=sub,
                    vs=m,
                    n=len(idx),
                    accuracy_pp=delta.mean(),
                    lo=lo,
                    hi=hi,
                )
            )
    if rows:
        table(out / "paired.csv", rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, default=ROOT / "results/flow-v2-zrpzyrb2")
    p.add_argument("--campaign", type=Path, default=ROOT / "campaigns_rca/stable_v5")
    p.add_argument("--resume", type=Path)
    p.add_argument("--cycles", type=int, default=1)
    p.add_argument("--controls", action="store_true")
    p.add_argument("--pilot", action="store_true")
    a = p.parse_args()
    require(a.cycles > 0, "cycles")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg = v.read(a.base / "run.json")
    require(
        cfg["series"] == sha(a.campaign / "series.json")
        and cfg["seeds"] == v.SEEDS
        and list(SERVICES) == cfg["candidates"],
        "Серия или кандидаты",
    )
    for f, h in cfg["code"].items():
        require(sha(ROOT / f) == h, "Изменён код " + f)
    for seed in v.SEEDS:
        for m in REF:
            f = f"seed-{seed}/{m}.pt"
            require(sha(a.base / f) == cfg["files"][f], f)
    methods = ["flow_v3"] + (
        ["flow_v3_local", "flow_v3_one", "mlp_aug"] if a.controls else []
    )
    files = [*Path(__file__).resolve().parent.glob("*.py"), ROOT / "rca_robust/mask.py"]
    settings = dict(
        methods=methods,
        series=cfg["series"],
        reference=sha(a.base / "run.json"),
        pilot=a.pilot,
        cycles=a.cycles,
        torch=str(torch.__version__),
        numpy=np.__version__,
        code={f.name: sha(f) for f in files},
    )
    if a.resume:
        out = a.resume.resolve()
        require(
            out.parent == (ROOT / "results").resolve()
            and out.name.startswith("flow3-")
            and v.read(out / "settings.json") == settings,
            "Несовместимый запуск",
        )
    else:
        out = Path(tempfile.mkdtemp(dir=ROOT / "results", prefix="flow3-"))
        save_json(out / "settings.json", settings)
    print("Результаты", out, flush=True)
    seen = set()
    voc = dict(ops={}, calls={}, logs={})
    tr, s = v.split(a.campaign, "train", out, voc, None, seen)
    va, _ = v.split(a.campaign, "validation", out, voc, s, seen)
    contract = dict(
        schema=s,
        vocab=voc,
        train=[c.info["marker"] for c in tr],
        validation=[c.info["marker"] for c in va],
    )
    require(contract == v.read(a.base / "contract.json"), "Контракт данных")
    save_json(out / "contract.json", contract)
    if a.pilot:
        tr, va = tr[:24], va[:12]
    for i, c in enumerate(tr + va):
        attach(c, a.campaign, s)
        if i % 24 == 0:
            print("CLIENT", i + 1, flush=True)
    val = validation(va, s)
    for seed in (v.SEEDS[:1] if a.pilot else v.SEEDS):
        dest = out / f"seed-{seed}"
        dest.mkdir(exist_ok=True)
        for name in methods:
            fit(name, seed, tr, val, s, voc, dest, 1 if a.pilot else 60)
    if a.pilot:
        return
    del tr, va, val
    test, _ = v.split(a.campaign, "test", out, voc, s, seen)
    old = {r["trial"]: r["marker"] for r in v.read_csv(a.base / "test_coverage.csv")}
    require(
        all(old[c.info["trial"]] == c.info["marker"] for c in test), "Изменился test"
    )
    test = [c for c in test if c.info["target"] in IDS]
    require(len(test) == 96, "96 опытов")
    for c in test:
        attach(c, a.campaign, s)
    nets = {}
    for seed in v.SEEDS:
        for m in methods:
            net = model(m, s, voc)
            net.load_state_dict(
                torch.load(
                    out / f"seed-{seed}" / (m + ".pt"),
                    weights_only=True,
                    map_location="cpu",
                )["state"]
            )
            nets[seed, m] = net.eval()
        for m in REF:
            nets[seed, m] = v.restore(a.base / f"seed-{seed}" / (m + ".pt"), s, voc)
    evaluate(nets, test, s, a.cycles, out)
    print("Готово", out)


if __name__ == "__main__":
    main()
