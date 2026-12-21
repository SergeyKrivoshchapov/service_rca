import os, sys

sys.dont_write_bytecode = True
os.umask(0o077)
os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
import argparse, tempfile, hashlib
from pathlib import Path
import numpy as np
import torch
from ingest import read, dataset, sha, require, SERVICES
from rca_bench.models import ALGORITHMS, NETWORKS, diagfusion_otel as diag
from rca_bench.data import batch
from rca_bench.train import train
from rca_bench.net import Ranker
from rca_bench.evaluate import display, table, save_json, evaluate
from aggregate import aggregate
from rca_features.policy import POLICY, DEFAULT_RESULTS


def run(args):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    base = args.campaign.resolve(strict=True)
    dest = args.results.resolve()
    require(
        not dest.is_relative_to(base) and not base.is_relative_to(dest),
        "Результаты должны быть вне исходной серии",
    )
    require((base / "series.json").is_file(), "Нет series.json")
    code = Path(__file__).resolve().parent
    version = hashlib.sha256(
        b"".join(
            p.read_bytes()
            for p in sorted(code.glob("**/*.py"))
            if not p.is_relative_to(dest) and not p.is_relative_to(base)
        )
    ).hexdigest()
    series = sha(base / "series.json")
    testing = args.action == "test"
    trained = args.weights
    old = []
    if testing:
        require(trained is not None, "Укажите --weights с каталогом train")
        saved = read(trained / "run.json")
        require(
            saved["action"] == "train"
            and saved.get("feature_policy") == POLICY
            and saved["version"] == version
            and saved["series"] == series,
            "Другая серия или версия признаков. Обучите модели заново без k6.",
        )
        for k, v in saved["files"].items():
            require(sha(trained / k) == v, "Изменены веса или схема " + k)
        old = read(trained / "index.json")
        args.seeds = saved["seeds"]
    elif trained:
        raise ValueError("--weights только для test")
    cache = dest / ("cache-" + version[:16])
    require(not cache.is_symlink(), "Недопустимый путь кэша")
    cache.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix=args.action + "-", dir=dest))
    print("Результаты", out, flush=True)
    parts = ["test"] if testing else ["train", "validation"]
    sets, schema, cov, records = dataset(base, parts, cache, old)
    table(out / "coverage.csv", cov)
    save_json(out / "index.json", records)
    part = parts[-1]
    cases = sets[part]
    if testing:
        vocab = read(trained / "vocab.json")
        require(read(trained / "schema.json") == schema, "Изменилась схема")
    else:
        vocab = diag.fit_vocab(sets["train"])
        require(vocab["words"], "Нет событий для DiagFusion")
    save_json(out / "vocab.json", vocab)
    save_json(out / "schema.json", schema)
    if args.action == "prepare":
        return
    for group in sets.values():
        for c in group:
            diag.encode(c, vocab)
    allrows = []
    for seed in args.seeds:
        folder = out / f"seed-{seed}"
        folder.mkdir()
        models = {(m, p): None for m, (p, _) in ALGORITHMS.items()}
        history = []
        for profile in (
            [*args.profiles, "events"]
            if not testing
            else [*saved["profiles"], "events"]
        ):
            if not testing:
                tr = [
                    batch(sets["train"][i : i + 12], profile)
                    for i in range(0, len(sets["train"]), 12)
                ]
                va = [
                    batch(cases[i : i + 12], profile) for i in range(0, len(cases), 12)
                ]
            for method in (["diagfusion_otel"] if profile == "events" else NETWORKS):
                name = f"{method}-{profile}.pt"
                if testing:
                    ck = torch.load(
                        trained / folder.name / name,
                        weights_only=True,
                        map_location="cpu",
                    )
                    model = Ranker(**ck["config"])
                    model.load_state_dict(ck["state"])
                else:
                    torch.manual_seed(seed)
                    config = dict(
                        method=method,
                        width=tr[0][0].x.shape[-1],
                        edge_dim=tr[0][0].attr.shape[-1],
                        hidden=16,
                    )
                    model = Ranker(**config)
                    faults = None
                    if profile == "events":
                        model.embedding.weight.copy_(
                            diag.supervised_embedding(sets["train"], vocab, 16)
                        )
                        faults = torch.tensor(
                            [int(c.info["cohort"] == "delay") for c in sets["train"]]
                        )
                    epoch, logs = train(model, tr, va, args.epochs, faults)
                    torch.save(
                        dict(state=model.state_dict(), config=config, epoch=epoch),
                        folder / name,
                    )
                    history.extend(
                        dict(method=method, profile=profile, **l) for l in logs
                    )
                    print(seed, profile, method, "лучшая эпоха", epoch, flush=True)
                models[method, profile] = model.eval()
            if not testing:
                del tr, va
        if history:
            table(folder / "loss.csv", history)
        rows = evaluate(part, cases, models, folder, args.repeats, False)
        allrows.extend(dict(seed=seed, **r) for r in rows)
        table(out / "by_seed.csv", allrows)
    totals = aggregate(allrows)
    table(out / "summary.csv", totals)
    for group in ["all", "signal", "outage", "delay"]:
        block = [r for r in totals if r["group"] == group]
        if block:
            display(part, group, block)
    files = {
        str(f.relative_to(out)): sha(f)
        for f in [
            *out.glob("seed-*/*.pt"),
            out / "schema.json",
            out / "vocab.json",
            out / "index.json",
        ]
    }
    save_json(
        out / "run.json",
        dict(
            action=args.action,
            feature_policy=POLICY,
            signal_group="original_collector_audit; may include k6; not a model feature",
            version=version,
            series=series,
            seeds=args.seeds,
            profiles=saved["profiles"] if testing else args.profiles,
            epochs=None if testing else args.epochs,
            weights=str(trained) if testing else None,
            files=files,
            candidates=SERVICES,
            torch=str(torch.__version__),
            numpy=np.__version__,
            repeats=args.repeats,
        ),
    )
    print("Готово", out, flush=True)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["prepare", "train", "test", "all"])
    p.add_argument("--campaign", type=Path, default=Path("campaigns_rca/stable_v5"))
    p.add_argument("--results", type=Path, default=Path(DEFAULT_RESULTS))
    p.add_argument("--weights", type=Path)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument(
        "--profiles", choices=["red", "extended"], nargs="+", default=["red", "extended"]
    )
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--repeats", type=int, default=5)
    a = p.parse_args()
    if (
        min(a.epochs, a.repeats) < 1
        or len(a.seeds) != len(set(a.seeds))
        or len(a.profiles) != len(set(a.profiles))
    ):
        p.error("Проверьте параметры")
    if a.action == "all":
        if a.weights:
            p.error("--weights только для test")
        trained = run(argparse.Namespace(**(vars(a) | {"action": "train"})))
        run(argparse.Namespace(**(vars(a) | {"action": "test", "weights": trained})))
    else:
        run(a)
