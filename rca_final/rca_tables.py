"""Five TEST tables and chart data. Run from service_rca. No training."""

import argparse, csv, json, tempfile, math
from pathlib import Path
from statistics import mean, median
from collections import Counter, defaultdict
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.17,
        "axes.axisbelow": True,
    }
)
BLUE, ORANGE, GRAY = "#35658b", "#c18b45", "#9aa5ae"
MODES = ("full", "fixed", "variable")
SEEDS = (42, 43, 44)
LABEL = {
    "flow_v3": "FlowRCA v3",
    "flow_v1": "FlowRCA v1",
    "gat": "GAT",
    "graphsage": "GraphSAGE",
    "graph_transformer": "Graph Transformer",
    "mlp": "MLP",
    "lstm": "LSTM",
    "transformer": "Transformer",
    "mlp_pool": "MLP Pool",
}
PROFILE = {
    m: (
        "local_only"
        if m in ("mlp", "lstm", "transformer")
        else "local+pool" if m == "mlp_pool" else "edges_delta"
    )
    for m in LABEL
}
HEAD = ["Метод", "Вход", "Accuracy", "Macro-F1", "AUROC", "Место", "мс"]
GROUPS = ("variable_hidden", "fixed_hidden", *MODES)
METRICS = ("accuracy", "macro_f1", "auroc", "mean_rank", "median_ms")


def check(ok, msg):
    if not ok:
        raise ValueError(str(msg))


def read(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def save(p, head, rows):
    with p.open("x", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(head)
        w.writerows(rows)


def load(run, mode, methods, mask):
    folder = run / mode
    names = sorted({r["source"] for r in mask.values()})
    check(len(names) == 16, "Ожидалось 16 кандидатов")
    allrows = {m: [] for m in methods}
    for seed in SEEDS:
        path = folder / f"seed-{seed}"
        pred = defaultdict(dict)
        for p in read(path / "test_predictions.csv"):
            m = p["method"]
            if m not in methods:
                continue
            t = p["trial"]
            d = pred[m, t]
            check(
                p["profile"] == PROFILE[m] and t in mask and p["service"] not in d,
                (path, m, t),
            )
            d[p["service"]] = float(p["score"])
        for r in read(path / "test_incidents.csv"):
            m, t = r["method"], r["trial"]
            if m not in methods:
                continue
            check(
                r["profile"] == PROFILE[m]
                and all(mask[t][k] == r[k] for k in ("source", "variant", "cohort")),
                (path, m, t),
            )
            y = r["source"]
            d = pred.pop((m, t))
            check(sorted(d) == names and all(map(math.isfinite, d.values())), (m, t))
            top = {s: 1 for s, v in d.items() if v == max(d.values())}
            votes = {s: 1 / len(top) for s in top}
            higher = sum(v > d[y] for v in d.values())
            ties = sum(v == d[y] for v in d.values())
            ks = [min(1, max(0, (k - higher) / ties)) for k in range(1, 6)]
            a, auc, rank, ms = (
                float(r[k]) for k in ("accuracy", "auroc", "rank", "ms")
            )
            check(
                np.allclose(
                    [a, rank, auc], [ks[0], higher + (ties + 1) / 2, (16 - rank) / 15]
                )
                and 0 <= ms < math.inf,
                (path, m, t),
            )
            allrows[m].append(
                dict(
                    seed=seed,
                    t=t,
                    y=y,
                    f=r["cohort"],
                    votes=votes,
                    a=a,
                    auc=auc,
                    rank=rank,
                    ms=ms,
                    ks=ks,
                )
            )
        check(not pred, path)
    for m, rows in allrows.items():
        check(len(rows) == 288 and len({(r["seed"], r["t"]) for r in rows}) == 288, m)
    return allrows


def metrics(rows):
    by = []
    for seed in SEEDS:
        g = [r for r in rows if r["seed"] == seed]
        support = Counter(r["y"] for r in g)
        tp, pred = Counter(), Counter()
        for r in g:
            tp[r["y"]] += r["a"]
            pred.update(r["votes"])
        f = mean(2 * tp[y] / (support[y] + pred[y]) for y in support)
        by.append(
            [
                mean(r["a"] for r in g),
                f,
                mean(r["auc"] for r in g),
                mean(r["rank"] for r in g),
                median(r["ms"] for r in g),
            ]
        )
    return tuple(map(mean, zip(*by)))


def display(group, stats, out):
    title = group.upper().replace("_HIDDEN", " — источник скрыт")
    lines = [
        f'\nTEST · {title} · n={18 if "_" in group else 96}',
        "{:20} {:13} {:>10} {:>10} {:>9} {:>8} {:>10}".format(*HEAD),
    ]
    rows = []
    for m, (a, f, u, r, t) in stats.items():
        row = [
            m,
            PROFILE[m],
            f"{a:.2%}",
            f"{f:.4f}",
            f"{u:.4f}",
            f"{r:.2f}",
            f"{t:.4f}",
        ]
        rows.append(row)
        lines.append("{:20} {:13} {:>10} {:>10} {:>9} {:>8} {:>10}".format(*row))
    save(out / (group + ".csv"), HEAD, rows)
    return "\n".join(lines)


def export(fig, path, name, head, rows):
    fig.tight_layout()
    fig.savefig(path / (name + ".png"), dpi=220, bbox_inches="tight")
    plt.close(fig)
    save(path / (name + ".csv"), head, rows)


def bars(path, name, labels, methods, values):
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(methods))
    w = 0.8 / len(labels)
    for i, lab in enumerate(labels):
        ax.bar(
            x + (i - (len(labels) - 1) / 2) * w,
            [v[i] for v in values],
            w,
            color=[BLUE, ORANGE, GRAY][i],
            label=lab,
        )
    ax.set_xticks(x, [LABEL[m] for m in methods], rotation=25, ha="right")
    ax.set(ylim=(0, 110), ylabel="Accuracy (%)")
    ax.legend(
        frameon=False, ncol=len(labels), loc="lower center", bbox_to_anchor=(0.5, 1)
    )
    export(
        fig, path, name, ["method", *labels], [[m, *v] for m, v in zip(methods, values)]
    )


def charts(path, stats, data):
    path.mkdir()
    ms = list(stats)

    def acc(m, key, val):
        g = [r["a"] for r in data[m] if r[key] == val]
        return mean(g) * 100 if g else np.nan

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(
        [LABEL[m] for m in ms],
        [100 * stats[m][0] for m in ms],
        color=[
            BLUE if PROFILE[m] == "edges_delta" else ORANGE if m == "mlp_pool" else GRAY
            for m in ms
        ],
    )
    ax.invert_yaxis()
    ax.set(xlabel="Top-1 accuracy (%)", xlim=(0, 100))
    export(
        fig,
        path,
        "01_baselines",
        ["method", "profile", "accuracy_pct"],
        [[m, PROFILE[m], 100 * stats[m][0]] for m in ms],
    )
    bars(
        path,
        "03_faults",
        ["Outage", "Delay"],
        ms,
        [[acc(m, "f", k) for k in ("outage", "delay")] for m in ms],
    )
    names = sorted({r["y"] for r in data[ms[0]]})
    val = [[acc(m, "y", s) for m in ms] for s in names]
    fig, ax = plt.subplots(figsize=(9, max(3.5, len(names) * 0.36 + 2)))
    im = ax.imshow(val, aspect="auto", vmin=0, vmax=100, cmap="Blues")
    ax.grid(False)
    ax.set_xticks(range(len(ms)), [LABEL[m] for m in ms], rotation=35, ha="right")
    ax.set_yticks(range(len(names)), names)
    fig.colorbar(im, ax=ax, label="Accuracy (%)")
    export(
        fig, path, "04_services", ["source", *ms], [[s, *v] for s, v in zip(names, val)]
    )
    fig, ax = plt.subplots(figsize=(10, 5))
    v = np.array([[acc(m, "seed", k) for k in SEEDS] for m in ms])
    x = np.arange(len(ms))
    ax.vlines(x, v.min(1), v.max(1), color=GRAY)
    for i, k in enumerate(SEEDS):
        ax.scatter(
            x + (i - 1) * 0.07,
            v[:, i],
            color=[BLUE, ORANGE, "#538479"][i],
            label=str(k),
        )
    ax.set_xticks(x, [LABEL[m] for m in ms], rotation=25, ha="right")
    ax.set(ylabel="Accuracy (%)", ylim=(0, 103))
    ax.legend(ncol=3, frameon=False)
    export(
        fig, path, "05_seeds", ["method", *SEEDS], [[m, *row] for m, row in zip(ms, v)]
    )
    fig, ax = plt.subplots(figsize=(10, 5))
    for m in ms:
        ax.scatter(stats[m][4], 100 * stats[m][0], label=LABEL[m], s=60)
    ax.set(
        xscale="log",
        xlabel="Median inference latency (ms)",
        ylabel="Accuracy (%)",
        ylim=(-3, 105),
    )
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1, 0.5))
    export(
        fig,
        path,
        "06_latency",
        ["method", "median_ms", "accuracy_pct"],
        [[m, stats[m][4], 100 * stats[m][0]] for m in ms],
    )
    fig, ax = plt.subplots(figsize=(10, 5))
    values = []
    for m in ms:
        z = np.mean([r["ks"] for r in data[m]], axis=0) * 100
        values.append([m, *z])
        ax.plot(range(1, 6), z, marker="o", label=LABEL[m])
    ax.set(xlabel="K", ylabel="Top-K accuracy (%)", xticks=range(1, 6), ylim=(-3, 103))
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1, 0.5))
    export(fig, path, "08_topk", ["method", *range(1, 6)], values)
    for m in ("gat", "flow_v3"):
        candidates = sorted(
            {r["y"] for r in data[m]} | {s for r in data[m] for s in r["votes"]}
        )
        candidates = sorted(set(candidates) | set(ALL_NAMES))
        mat = [
            [
                mean(r["votes"].get(c, 0) for r in data[m] if r["y"] == s)
                for c in candidates
            ]
            for s in names
        ]
        fig, ax = plt.subplots(figsize=(10, max(4, len(names) * 0.38 + 2)))
        im = ax.imshow(mat, vmin=0, vmax=1, cmap="Blues", aspect="auto")
        ax.set_xticks(range(len(candidates)), candidates, rotation=70, ha="right")
        ax.set_yticks(range(len(names)), names)
        ax.set(xlabel="Predicted service", ylabel="True service")
        ax.grid(False)
        fig.colorbar(im, ax=ax, label="Fraction")
        export(
            fig,
            path,
            "09_confusion_" + m,
            ["source", *candidates],
            [[s, *v] for s, v in zip(names, mat)],
        )


def learning(path, folder, ms):
    fig, axes = plt.subplots(3, 3, figsize=(12, 8), sharex=True)
    records = []
    for ax, m in zip(axes.flat, ms):
        epochs = defaultdict(list)
        for seed in SEEDS:
            for r in read(folder / f"seed-{seed}" / (m + "_history.csv")):
                epochs[int(r["epoch"])].append(
                    [float(r["train"]), float(r["validation"])]
                )
        for ep in sorted(epochs):
            records.append([m, ep, len(epochs[ep]), *np.mean(epochs[ep], axis=0)])
        z = np.array([r[1:] for r in records if r[0] == m])
        ax.plot(z[:, 0], z[:, 2], ls="--", color=GRAY, label="Training objective")
        ax.plot(z[:, 0], z[:, 3], color=BLUE, label="Validation CE")
        ax.set_title(LABEL[m], fontsize=10)
    for ax in list(axes.flat)[len(ms) :]:
        ax.axis("off")
    fig.legend(
        *axes.flat[0].get_legend_handles_labels(),
        loc="upper center",
        frameon=False,
        ncol=2,
    )
    fig.suptitle(" ", fontsize=16)
    fig.supxlabel("Epoch")
    export(
        fig,
        path,
        "10_learning",
        ["method", "epoch", "seeds", "train_objective", "validation_ce"],
        records,
    )


def report(run, campaign, eight=False, csv_only=False):
    global ALL_NAMES
    run = Path(run).resolve()
    methods = [m for m in LABEL if not eight or m != "mlp_pool"]
    raw = [r for r in read(run / "masks.csv") if r["split"] == "test"]
    mask = {r["trial"]: r for r in raw}
    check(len(raw) == len(mask) == 96, "Нужно 96 тестовых опытов")
    ALL_NAMES = sorted({r["source"] for r in raw})
    out = Path(tempfile.mkdtemp(prefix="five-", dir=run.parent))
    print("Отчёт", out, flush=True)
    tab = out / "tables"
    tab.mkdir()
    fig = out / "figures"
    fig.mkdir()
    all_stats = {}
    groups = {}
    notes = []
    for mode in MODES:
        dataset = load(run, mode, methods, mask)
        hidden = {t for t, r in mask.items() if r["source"] in r[mode].split()}
        check(len(hidden) == (0 if mode == "full" else 18), mode)
        groups[mode] = dataset
        if hidden:
            groups[mode + "_hidden"] = {
                m: [r for r in g if r["t"] in hidden] for m, g in dataset.items()
            }
    text = []
    for name in GROUPS:
        st = {m: metrics(rows) for m, rows in groups[name].items()}
        if name in MODES:
            orig = {
                r["method"]: r
                for r in read(run / name / "summary.csv")
                if r["group"] == "all" and r["split"] == "test"
            }
            for m in methods:
                check(
                    np.allclose(
                        st[m], [float(orig[m][k]) for k in METRICS], atol=1e-7, rtol=0
                    ),
                    (name, m, "summary.csv"),
                )
        st = dict(sorted(st.items(), key=lambda x: -x[1][0]))
        all_stats[name] = st
        text.append(display(name, st, tab))
    content = "\n".join(text)
    (out / "report.txt").write_text(content + "\n", encoding="utf-8")
    print(content, flush=True)
    for name in GROUPS:
        charts(fig / name, all_stats[name], groups[name])
    bars(
        fig,
        "02_profiles",
        ["Full", "Fixed", "Variable"],
        methods,
        [[100 * all_stats[k][m][0] for k in MODES] for m in methods],
    )
    for mode in MODES:
        folder = run / mode
        path = fig / mode
        if all(
            (folder / f"seed-{s}" / (m + "_history.csv")).exists()
            for s in SEEDS
            for m in methods
        ):
            learning(path, folder, methods)
        else:
            notes.append(mode + " нет полной истории эпох для 10_learning")
        val = folder / "validation_accuracy.csv"
        if not val.exists() and not csv_only:
            try:
                import rca_train as train

                val = path / "validation_accuracy.csv"
                train.restore_validation(run, Path(campaign), mode, methods, val)
            except (Exception, SystemExit) as exc:
                notes.append(f"{mode} 07_generalization недоступна: {exc}")
        if val.exists():
            d = {(r["method"], int(r["seed"])): float(r["accuracy"]) for r in read(val)}
            bars(
                path,
                "07_generalization",
                ["Validation", "Test"],
                methods,
                [
                    [100 * mean(d[m, s] for s in SEEDS), 100 * all_stats[mode][m][0]]
                    for m in methods
                ],
            )
        elif csv_only:
            notes.append(
                mode + " нет validation_accuracy.csv, пропущена 07_generalization"
            )
    (out / "info.txt").write_text(
        str(run)
        + "\n02 compares observation scenarios. 04 and 05 in %. 09 row fractions.\n"
        + "\n".join(notes),
        encoding="utf-8",
    )
    for note in notes:
        print("Внимание:", note)
    print("Сохранено", out, flush=True)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, default=Path("results/observe4-84g9x03x"))
    p.add_argument("--campaign", type=Path, default=Path("campaigns_rca/stable_v5"))
    p.add_argument("--eight", action="store_true", help="Без MLP Pool")
    p.add_argument(
        "--csv-only",
        action="store_true",
        help="Не восстанавливать отсутствующие validation-прогнозы по весам",
    )
    report(**vars(p.parse_args()))
