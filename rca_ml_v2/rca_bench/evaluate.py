import statistics, time, csv, json
import torch
from .data import SERVICES
from .net import classic
from .metrics import ranking, measures, summary


def save_json(path, data):
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def table(path, data):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=data[0].keys())
        writer.writeheader()
        writer.writerows(data)


@torch.inference_mode()
def timed(model, method, case, profile, repeats):
    f = (
        (lambda: classic(method, case.raw))
        if model is None
        else (lambda: model(case.inputs[profile])[0])
    )
    f()
    times = []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        scores = f()
        times.append((time.perf_counter_ns() - start) / 1e6)
    if model is not None and not scores.isfinite().all():
        raise ValueError("Нечисловой прогноз")
    return scores.tolist(), statistics.median(times)


def display(part, group, report):
    print(f"\n{part.upper()}  {group}  n={report[0]['n']}")
    print(
        f"{'Метод':18} {'Вход':12} {'Accuracy':>10} {'Macro-F1':>10} {'AUROC':>9} {'Место':>8} {'мс':>10}"
    )
    for r in sorted(report, key=lambda r: (-r["accuracy"], r["mean_rank"])):
        print(
            f"{r['method']:15} {r['profile']:12} {r['accuracy']:10.2%} {r['macro_f1']:10.4f} "
            f"{r['auroc']:9.4f} {r['mean_rank']:8.2f} {r['median_ms']:10.4f}",
            flush=True,
        )


def evaluate(part, cases, models, out, repeats, verbose=True):
    totals, incidents, predictions = [], [], []
    for (method, profile), model in models.items():
        rows = []
        for c in cases:
            scores, ms = timed(model, method, c, profile, repeats)
            order = ranking(SERVICES, scores)
            result, votes = measures(order, c.info["source"])
            meta = dict(method=method, profile=profile, trial=c.info["trial"])
            predictions.extend(dict(**meta, **p) for p in order)
            row = dict(
                answered=bool(votes),
                **meta,
                **{
                    k: c.info[k]
                    for k in (
                        "source",
                        "scenario",
                        "cohort",
                        "variant",
                        "signal",
                        "status",
                    )
                },
                ms=ms,
                **result,
            )
            incidents.append(row)
            rows.append(dict(**row, votes=votes))
        for group, subset in [
            ("all", rows),
            ("signal", [r for r in rows if r["signal"] == "True"]),
            ("outage", [r for r in rows if r["cohort"] == "outage"]),
            ("delay", [r for r in rows if r["cohort"] == "delay"]),
        ]:
            if subset:
                totals.append(
                    dict(
                        split=part,
                        group=group,
                        method=method,
                        profile=profile,
                        n=len(subset),
                        **summary(subset),
                    )
                )
    for group in ("all", "signal") if verbose else ():
        block = [r for r in totals if r["group"] == group]
        if block:
            display(part, group, block)
        else:
            print(part, group, "нет подтверждённых опытов")
    table(out / f"{part}_incidents.csv", incidents)
    table(out / f"{part}_predictions.csv", predictions)
    table(out / f"{part}_summary.csv", totals)
    return totals
