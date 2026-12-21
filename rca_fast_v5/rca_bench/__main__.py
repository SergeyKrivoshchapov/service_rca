"""Fixed train/validation/test evaluation. All paths refer to the current project."""

from pathlib import Path
import argparse, sys, os
from datetime import datetime
import statistics
import numpy as np
import torch
from .data import batch, read_series, SERVICES
from .models import ALGORITHMS, NETWORKS, SPECIAL, diagfusion_otel as diag
from .modalities import attach
from .net import Ranker
from .train import train
from .evaluate import save_json, table, evaluate, display
from . import robustness


def aggregate(rows):
    groups = {}
    keys = ("split", "group", "method", "profile", "n")
    for r in rows:
        groups.setdefault(tuple(r[k] for k in keys), []).append(r)
    result = []
    for k, items in groups.items():
        row = dict(zip(keys, k), seeds=len(items))
        for name in ("accuracy", "macro_f1", "auroc", "mean_rank", "median_ms"):
            if name in items[0]:
                values = [r[name] for r in items]
                row[name] = statistics.mean(values)
                row[name + "_sd"] = statistics.stdev(values) if len(values) > 1 else 0.0
        result.append(row)
    return result


def one_seed(args, sets, schema, ready, folder, seed, vocab):
    folder.mkdir()
    selected, history = {}, []
    models = {
        (name, profile): None
        for name, (profile, _) in ALGORITHMS.items()
        if name != "microrank" or ready["microrank"]
    }
    for profile in schema:
        tr = batch(sets["train"], profile)
        va = batch(sets["validation"], profile)
        for method in SPECIAL if profile == "events" else NETWORKS:
            torch.manual_seed(seed)
            config = dict(
                method=method, width=tr[0].x.shape[-1], edge_dim=tr[0].attr.shape[-1], hidden=16
            )
            model = Ranker(**config)
            faults = None
            if profile == "events":
                weight = diag.supervised_embedding(sets["train"], vocab, config["hidden"])
                model.embedding.weight.copy_(weight)
                faults = torch.tensor([int(c.info["cohort"] == "delay") for c in sets["train"]])
            epoch, logs = train(model, tr, va, args.epochs, faults)
            models[method, profile] = model.eval()
            key = method + "_" + profile
            selected[key] = epoch
            history.extend(dict(method=method, profile=profile, **r) for r in logs)
            torch.save(
                dict(
                    state_dict=model.state_dict(),
                    config=config,
                    profile=profile,
                    epoch=epoch,
                    candidates=SERVICES,
                ),
                folder / f"{key}.pt",
            )
            print(
                f"{seed} {method:18} {profile:13} эпоха {epoch:3}/{args.epochs}  "
                f"validation loss {logs[epoch - 1]['validation']:.4f}",
                flush=True,
            )
    table(folder / "loss.csv", history)
    save_json(folder / "selection.json", selected)
    rows = []
    for part in ("validation", "test"):
        rows.extend(evaluate(part, sets[part], models, folder, args.repeats, verbose=False))
    stress = [] if args.no_stress else robustness.run(sets["test"], models, schema, vocab)
    return [dict(seed=seed, **r) for r in rows], [dict(seed=seed, **r) for r in stress]


def run(args):
    if not args.audit_only:
        raise SystemExit("Исторический оценщик использует старые признаки. "
                         "Для оценки выполните python -B rca_ml_v2/run.py all")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out = args.out or Path("results") / datetime.now().strftime("suite-%Y%m%d-%H%M%S-%f")
    if out.exists():
        raise ValueError(f"{out} уже существует")
    if not args.features.exists():
        from rca_features.__main__ import run as build

        if build(args.campaign, args.features):
            raise ValueError("Серия не прошла проверку")
    sets, schema, files = read_series(args.features, args.campaign)
    out.mkdir(parents=True)
    print("Результаты", out, flush=True)
    ready = attach(sets, schema, files, args, out, table, save_json)
    vocab = None
    if ready["diagfusion_otel"]:
        vocab = diag.fit_vocab(sets["train"])
        save_json(out / "event_vocab.json", vocab)
        inventory = []
        for split, group in sets.items():
            for case in group:
                seen = diag.encode(case, vocab)
                inventory.append(
                    dict(
                        split=split,
                        trial=case.info["trial"],
                        events=len(case.events),
                        unknown=len(case.events) - int(seen.sum()),
                        empty_services=int((seen.sum(1) == 0).sum()),
                    )
                )
        table(out / "event_coverage.csv", inventory)
        schema["events"] = dict(x=vocab["words"], edge=[])
    save_json(out / "features.json", schema)
    save_json(out / "checksums.json", files)
    if args.audit_only:
        return
    rows, stress = [], []
    for seed in args.seeds:
        trial, robust = one_seed(args, sets, schema, ready, out / f"seed-{seed}", seed, vocab)
        rows += trial
        stress += robust
        table(out / "by_seed.csv", rows)
        if stress:
            table(out / "stress_by_seed.csv", stress)
    totals = aggregate(rows)
    table(out / "summary.csv", totals)
    if stress:
        table(out / "stress.csv", aggregate(stress))
    for part in ("validation", "test"):
        for group in ("all", "signal"):
            block = [r for r in totals if r["split"] == part and r["group"] == group]
            if block:
                display(part, group, block)
    save_json(
        out / "run.json",
        dict(
            seeds=args.seeds,
            epochs=args.epochs,
            repeats=args.repeats,
            features=str(args.features),
            series=str(args.campaign),
            torch=str(torch.__version__),
            numpy=str(np.__version__),
            python=sys.version,
            threads=1,
            stress=bool(stress),
            selection="min validation service cross entropy",
            candidates=SERVICES,
            complete=True,
        ),
    )
    print("Сводка", out / "summary.csv")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--campaign", type=Path, default=Path("campaigns_rca/stable_v5"))
    p.add_argument("--features", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--seeds", "--seed", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--no-stress", action="store_true")
    p.add_argument("--audit-only", action="store_true")
    args = p.parse_args(argv)
    if args.features is None:
        args.features = Path(
            "results/features_v5"
            if args.campaign == Path("campaigns_rca/stable_v5")
            else "results/features_v5_other"
        )
    if min(args.epochs, args.repeats) < 1 or len(set(args.seeds)) != len(args.seeds):
        p.error("Проверьте число эпох, повторов и уникальность seed")
    run(args)


if __name__ == "__main__":
    os.umask(0o077)
    main()
