"""Offline baseline comparison, training and inference."""

import argparse
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
import torch

from . import data
from .features import prepare
from .methods import DEFAULT, EXTRA, CLASSICAL, Scorer, fit
from .evaluation import timed, ranking, measures, summary


def dump(path, obj):
    path.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def table(path, rows, columns=None):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def train(methods, train_cases, args, out):
    out.mkdir(parents=True, exist_ok=True)
    models = {}
    losses = []
    for name in methods:
        if name in CLASSICAL:
            models[name] = None
        else:
            models[name], history = fit(
                name, train_cases, args.steps, args.epochs, args.seed
            )
            torch.save(models[name].state_dict(), out / f"{name}.pt")
            losses.extend(
                dict(method=name, epoch=i, loss=v) for i, v in enumerate(history, 1)
            )
    dump(
        out / "models.json",
        dict(
            methods=methods,
            steps=args.steps,
            width=train_cases[0].width,
            seed=args.seed,
            epochs=args.epochs,
            train=[c.uid for c in train_cases],
        ),
    )
    if losses:
        table(out / "loss.csv", losses)
    return models


def predict(args, out):
    cfg = json.loads((args.models / "models.json").read_text())
    path = args.trial
    if path.is_dir():
        path = path / "combined/dataset/snapshots.jsonl"
    samples = list(data.rows(path))
    obs, _, width = prepare(
        [x for x in samples if x["phase"] == "normal"],
        [x for x in samples if x["phase"] == "incident"],
        cfg["steps"],
    )
    if width != cfg["width"]:
        raise ValueError("Ширина окна отличается от обучающей")
    output = []
    for name in cfg["methods"]:
        model = None
        if name not in CLASSICAL:
            model = Scorer(name, cfg["steps"])
            model.load_state_dict(
                torch.load(
                    args.models / f"{name}.pt", map_location="cpu", weights_only=True
                )
            )
            model.eval()
        scores, ms = timed(name, model, obs, args.timing)
        order = ranking(obs.names, scores)
        print(
            name,
            ", ".join(r["service"] for r in order if r["top_weight"]) or "нет оценок",
        )
        output.extend(dict(method=name, ms=ms, **r) for r in order)
    table(out / "predictions.csv", output)


def evaluate(cases, args, out):
    methods = args.methods
    if len(cases) == 1 and set(methods) <= CLASSICAL and not args.holdout:
        parts = [([], cases)]
    else:
        parts = list(data.folds(cases, args.holdout))
    pilot = len({c.batch for c in cases}) == 1
    if pilot:
        print(
            "ПИЛОТ. Одна серия, общая норма возможна. Это не независимая проверка по сериям."
        )
    protocol = (
        "one-series pilot"
        if pilot
        else "held-out batch" if args.holdout else "leave-one-batch-out"
    )
    dump(
        out / "splits.json",
        dict(
            protocol=protocol,
            folds=[
                dict(fold=i, train=[c.uid for c in tr], test=[c.uid for c in te])
                for i, (tr, te) in enumerate(parts, 1)
            ],
        ),
    )
    predictions = []
    results = []
    for i, (tr, te) in enumerate(parts, 1):
        print(
            f"Разбиение {i}/{len(parts)}. Обучение {len(tr)}, проверка {len(te)}",
            flush=True,
        )
        models = (
            train(methods, tr, args, out / "folds" / f"{i:03d}")
            if tr
            else dict.fromkeys(methods)
        )
        for case in te:
            for name in methods:
                scores, ms = timed(name, models[name], case.obs, args.timing)
                order = ranking(case.obs.names, scores)
                key = dict(fold=i, trial=case.uid, method=name)
                predictions.extend(dict(**key, **r) for r in order)
                metrics, votes = measures(order, case.source)
                results.append(
                    dict(
                        **key,
                        source=case.source,
                        scenario=case.scenario,
                        status=case.status,
                        candidates=len(order),
                        ms=ms,
                        **metrics,
                        votes=votes,
                    )
                )
    table(out / "predictions.csv", predictions)
    table(
        out / "incidents.csv",
        [{k: v for k, v in r.items() if k != "votes"} for r in results],
    )
    report = [
        dict(method=name, **summary([r for r in results if r["method"] == name]))
        for name in methods
    ]
    table(out / "summary.csv", report)
    print(
        f"{'Метод':<18} {'Accuracy':>9} {'Macro-F1':>9} {'AUROC':>8} {'Место':>8} {'мс':>9}"
    )
    for r in report:
        print(
            "{method:<18} {accuracy:9.3f} {macro_f1:9.3f} {auroc:8.3f} {mean_rank:8.2f} {median_ms:9.4f}".format(
                **r
            )
        )


def positive(x):
    v = int(x)
    if v < 1:
        raise argparse.ArgumentTypeError("Нужно положительное число")
    return v


def main():
    parser = argparse.ArgumentParser(
        prog="python -m rca_baselines", description=__doc__
    )
    sub = parser.add_subparsers(dest="action", required=True)
    for act in ("evaluate", "inspect", "train", "predict"):
        p = sub.add_parser(act)
        p.add_argument("--out", type=Path)
        if act in ("predict", "evaluate"):
            p.add_argument("--timing", type=positive, default=11)
        if act == "predict":
            p.add_argument("models", type=Path)
            p.add_argument("trial", type=Path)
            continue
        p.add_argument("batches", nargs="+", type=Path)
        p.add_argument("--steps", type=positive, default=2)
        p.add_argument("--captured-only", action="store_true")
        if act == "inspect":
            continue
        p.add_argument("--epochs", type=positive, default=60)
        p.add_argument("--seed", type=int, default=42)
        p.add_argument(
            "--methods", nargs="+", choices=DEFAULT + EXTRA, default=list(DEFAULT)
        )
        if act == "evaluate":
            p.add_argument("--holdout", help="Имя тестовой серии без пути")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out = args.out or Path("results") / (
        args.action + "-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    )
    if args.action == "predict":
        out.mkdir(parents=True)
        predict(args, out)
        print(out)
        return
    if hasattr(args, "methods"):
        args.methods = list(dict.fromkeys(args.methods))
    cases, skipped = data.load(args.batches, args.steps, args.captured_only)
    out.mkdir(parents=True)
    manifest = {
        k: str(v) if isinstance(v, Path) else v
        for k, v in vars(args).items()
        if k != "batches"
    }
    manifest.update(
        torch=str(torch.__version__),
        python=sys.version,
        inputs=[
            dict(
                folder=str(p.resolve()),
                dataset=sha(p / "dataset.jsonl"),
                labels=sha(p / "labels.csv"),
            )
            for p in args.batches
        ],
    )
    dump(out / "config.json", manifest)
    table(
        out / "excluded.csv",
        [dict(batch=b, trial=t, scenario=s, reason=r) for b, t, s, r in skipped],
        ["batch", "trial", "scenario", "reason"],
    )
    table(
        out / "cases.csv",
        [
            dict(
                trial=c.uid,
                reference=c.reference,
                scenario=c.scenario,
                source=c.source,
                status=c.status,
                nodes=len(c.obs.names),
                arcs=int(c.obs.adj.sum()),
                scored_nodes=int(c.obs.z.isfinite().any(2).any(1).sum()),
                slow_targets=int(c.obs.slow.isfinite().any(2).any(1).sum()),
            )
            for c in cases
        ],
        "trial reference scenario source status nodes arcs scored_nodes slow_targets".split(),
    )
    print(
        f"Опытов {len(cases)}, включая review {sum(c.status=='review' for c in cases)}. Исключено {len(skipped)}. Каталог {out}"
    )
    if not cases:
        raise ValueError("Нет подходящих инцидентов. См. excluded.csv")
    if args.action == "evaluate":
        evaluate(cases, args, out)
    elif args.action == "train":
        train(args.methods, cases, args, out)
        print("Готовы веса для predict. Обучение на всех выбранных опытах.")
    print("Готово", out)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as e:
        sys.exit(f"Ошибка: {e}")
