"""Train, freeze, then evaluate on a held-out campaign split."""

from pathlib import Path
import sys, tempfile, time, random, argparse, json, os

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "rca_ml_v2"), str(ROOT / "rca_flow")]
import torch
import torch.nn.functional as F
import numpy as np
from rca_bench.data import batch, Case, Inputs, sha, require, read_csv, SERVICES
from rca_bench.evaluate import evaluate, table, save_json, display
from aggregate import aggregate
from ingest import manifest, verify, read
from features import prepare
from network import Network, objective
from analysis_v2 import compare

METHODS = [
    "flow_v2",
    "flow_v2_ce",
    "flow_v2_local",
    "flow_v1",
    "mlp",
    "lstm",
    "transformer",
    "graphsage",
    "gat",
    "graph_transformer",
]
PROFILE = "extended_v2"
SEEDS = [42, 43, 44]


def join(cases):
    b, y = batch(cases, PROFILE)
    blocks = [c.inputs[PROFILE] for c in cases]
    b.ops = torch.cat([v.ops for v in blocks])
    for key in ("calls", "logs"):
        offset = 0
        parts = []
        for v in blocks:
            a = getattr(v, key).clone()
            a[:, 0] += offset
            offset += len(v.x) * v.x.shape[1]
            parts.append(a)
        setattr(b, key, torch.cat(parts))
    return b, y, torch.tensor([int(c.info["cohort"] == "delay") for c in cases])


def atomic(path, obj):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def split(base, part, out, vocab, schema, seen):
    entries = list(manifest(base, part))
    cases = []
    coverage = []
    checked = {}
    for i, (root, ref, info, done) in enumerate(entries, 1):
        require(
            info["marker"] not in seen and info["b"] not in seen, "Повтор инцидента"
        )
        seen.update((info["marker"], info["b"]))
        verify(root, ref, done, checked)
        z, s, a = prepare(root, ref, info, vocab, part == "train")
        if schema is None:
            schema = s
        require(schema == s, "Изменение признаков")
        cases.append(Case(info, None, {PROFILE: z}))
        coverage.append(dict(**info, **a))
        if i == 1 or i % 12 == 0:
            print(part, i, "/", len(entries), flush=True)
    table(out / (part + "_coverage.csv"), coverage)
    print(
        part,
        "пар",
        sum(r["pairs"] for r in coverage),
        "доставок",
        sum(r["deliveries"] for r in coverage),
        "логов",
        sum(r["logs"] for r in coverage),
        flush=True,
    )
    require(sum(r["pairs"] for r in coverage) > 0, "Не найдены пары CLIENT–SERVER")
    require(
        sum(r["deliveries"] for r in coverage) > 0,
        "Не найдены доставки Kafka. Проверьте async_timing.csv",
    )
    require(sum(r["logs"] for r in coverage) > 0, "Отсутствуют логи")
    return cases, schema


def fit(method, seed, train, val, schema, vocab, dest, args):
    torch.manual_seed(seed)
    net = Network(method, schema, vocab, args.hidden)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.01)
    rng = random.Random(seed)
    hist = []
    best = float("inf")
    chosen = 0
    use_aux = method in ("flow_v2", "flow_v2_local")
    l1, l2 = (args.lambda_fault, args.lambda_rank) if use_aux else (0.0, 0.0)
    for ep in range(1, args.epochs + 1):
        net.train()
        order = list(range(len(train)))
        rng.shuffle(order)
        sums = np.zeros(4)
        for i in range(0, len(order), args.batch):
            b, y, f = join([train[j] for j in order[i : i + args.batch]])
            opt.zero_grad(set_to_none=True)
            z, aux = net(b, True) if use_aux else (net(b), None)
            loss, pieces = objective(z, y, aux, f, l1, l2)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            sums += len(y) * np.array([loss.item(), *(v.item() for v in pieces)])
        net.eval()
        with torch.no_grad():
            result = 0
            for i in range(0, len(val), args.batch):
                b, y, _ = join(val[i : i + args.batch])
                result += F.cross_entropy(net(b), y, reduction="sum").item()
        value = result / len(val)
        require(np.isfinite(value), "Ошибка validation")
        hist.append(
            dict(
                epoch=ep,
                validation_ce=value,
                **dict(zip(["loss", "rca", "fault", "rank"], sums / len(train))),
            )
        )
        if value < best:
            chosen = ep
            best = value
            state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        if ep - chosen >= args.patience:
            break
    table(dest / (method + "_loss.csv"), hist)
    atomic(
        dest / (method + ".pt"),
        dict(
            state=state,
            method=method,
            seed=seed,
            epoch=chosen,
            validation_ce=best,
            lambda_fault=l1,
            lambda_rank=l2,
            hidden=args.hidden,
        ),
    )
    print(seed, method, "эпоха", chosen, "CE", round(best, 5), flush=True)


def restore(path, schema, vocab):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    net = Network(ck["method"], schema, vocab, ck["hidden"])
    net.load_state_dict(ck["state"])
    return net.eval()


def assess(out, trained, part, cases, schema, vocab, seeds, methods):
    rows = []
    for seed in seeds:
        dest = out / f"seed-{seed}"
        dest.mkdir(exist_ok=True)
        models = {
            (m, PROFILE): restore(trained / f"seed-{seed}" / (m + ".pt"), schema, vocab)
            for m in methods
        }
        rows.extend(
            dict(seed=seed, **r) for r in evaluate(part, cases, models, dest, 5, False)
        )
    totals = aggregate(rows)
    table(out / (part + "_by_seed.csv"), rows)
    table(out / (part + "_summary.csv"), totals)
    for group in ("all", "outage", "delay", "signal"):
        g = [r for r in totals if r["group"] == group]
        if g:
            display(part, group, g)
    compare(out, part, cases, seeds, methods, totals)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["all", "train", "test"], nargs="?", default="all")
    p.add_argument("--campaign", type=Path, default=ROOT / "campaigns_rca/stable_v5")
    p.add_argument("--weights", type=Path)
    p.add_argument("--resume", type=Path)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--hidden", type=int, default=24)
    p.add_argument("--lr", type=float, default=0.002)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--lambda-fault", type=float, default=0.2)
    p.add_argument("--lambda-rank", type=float, default=0.15)
    p.add_argument(
        "--pilot",
        action="store_true",
        help="Одна эпоха, один seed, только train и validation",
    )
    args = p.parse_args()
    require(
        bool(args.weights) == (args.action == "test"),
        "Для test задайте --weights. Для обучения он не нужен",
    )
    require(
        not args.pilot or args.action == "train", "Для пилота используйте train --pilot"
    )
    require(
        min(args.batch, args.hidden, args.epochs, args.lr, args.patience) > 0
        and args.hidden % 2 == 0
        and min(args.lambda_fault, args.lambda_rank) >= 0,
        "Параметры обучения",
    )
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    base = args.campaign
    series = sha(base / "series.json")
    code = {
        str(f.relative_to(ROOT)): sha(f)
        for folder in ("rca_flow_v2", "rca_ml_v2")
        for f in (ROOT / folder).rglob("*.py")
    }
    code["rca_flow/model.py"] = sha(ROOT / "rca_flow/model.py")
    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    settings = dict(
        series=series,
        code=code,
        torch=str(torch.__version__),
        numpy=np.__version__,
        options={k: str(v) for k, v in vars(args).items() if k != "resume"},
    )
    if args.resume:
        out = args.resume.resolve()
        require(
            out.parent == results.resolve()
            and out.name.startswith("flow-v2-")
            and args.action != "test"
            and read(out / "settings.json") == settings,
            "Для продолжения нужны те же параметры и код",
        )
    else:
        out = Path(tempfile.mkdtemp(dir=results, prefix="flow-v2-"))
        save_json(out / "settings.json", settings)
    print("Результаты", out, flush=True)
    seen = set()
    if args.action != "test":
        vocab = dict(ops={}, calls={}, logs={})
        train, schema = split(base, "train", out, vocab, None, seen)
        val, _ = split(base, "validation", out, vocab, schema, seen)
        contract = dict(
            schema=schema,
            vocab=vocab,
            train=[c.info["marker"] for c in train],
            validation=[c.info["marker"] for c in val],
        )
        if (out / "contract.json").exists():
            require(read(out / "contract.json") == contract, "Изменены данные обучения")
        else:
            save_json(out / "contract.json", contract)
        save_json(out / "schema.json", schema)
        save_json(out / "vocab.json", vocab)
        trained = out
        seeds = SEEDS[:1] if args.pilot else SEEDS
        if args.pilot:
            args.epochs = 1
        for seed in seeds:
            dest = out / f"seed-{seed}"
            dest.mkdir(exist_ok=True)
            for m in METHODS:
                path = dest / (m + ".pt")
                digest = dest / (m + ".sha256")
                if (
                    args.resume
                    and digest.exists()
                    and path.exists()
                    and digest.read_text().strip() == sha(path)
                ):
                    print(seed, m, "уже готово", flush=True)
                    continue
                print("Обучение", seed, m, flush=True)
                fit(m, seed, train, val, schema, vocab, dest, args)
                digest.write_text(sha(path))
        del train
        files = {
            str(f.relative_to(out)): sha(f)
            for f in [out / "schema.json", out / "vocab.json", *out.glob("seed-*/*.pt")]
        }
        save_json(
            out / "run.json",
            dict(
                series=series,
                code=code,
                methods=METHODS,
                seeds=seeds,
                files=files,
                seen=sorted(seen, key=str),
                candidates=list(SERVICES),
                torch=str(torch.__version__),
                numpy=np.__version__,
                args={k: str(v) for k, v in vars(args).items()},
            ),
        )
        assess(out, trained, "validation", val, schema, vocab, seeds, METHODS)
        del val
    else:
        trained = args.weights
    if args.action != "train":
        cfg = read(trained / "run.json")
        require(
            cfg["series"] == series
            and cfg["code"] == code
            and cfg["seeds"] == SEEDS
            and cfg["methods"] == METHODS,
            "Несовместимая серия, код или пилотные веса",
        )
        for path, h in cfg["files"].items():
            require(sha(trained / path) == h, path)
        schema = read(trained / "schema.json")
        vocab = read(trained / "vocab.json")
        test, _ = split(base, "test", out, vocab, schema, set(cfg["seen"]))
        assess(out, trained, "test", test, schema, vocab, SEEDS, METHODS)
        save_json(
            out / "test_run.json",
            dict(
                weights=str(trained.resolve()),
                digest=sha(trained / "run.json"),
                series=series,
            ),
        )
    print("Готово", out)


if __name__ == "__main__":
    main()
