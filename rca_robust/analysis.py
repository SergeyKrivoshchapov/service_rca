import numpy as np
from rca_bench.evaluate import table
from rca_bench.data import SERVICES

methods = [
    "flow_rca",
    "flow_local",
    "lstm",
    "transformer",
    "graph_transformer",
    "mlp",
    "gat",
    "graphsage",
]
titles = dict(
    full="Полные данные",
    red_target="Без RED источника",
    local_target="Без локальных данных источника",
    random_25="Скрыто 25 %",
    random_50="Скрыто 50 %",
    random_75="Скрыто 75 %",
)


def metrics(s, y):
    v = np.take_along_axis(s, y[:, None, None, None, None], axis=-1)
    better = (s > v).sum(-1)
    ties = (s == v).sum(-1)
    rank = better + (ties + 1) / 2
    votes = s == s.max(-1, keepdims=True)
    return dict(
        accuracy=np.clip((1 - better) / ties, 0, 1),
        top3=np.clip((3 - better) / ties, 0, 1),
        top5=np.clip((5 - better) / ties, 0, 1),
        mean_rank=rank,
        auroc=(len(SERVICES) - rank) / (len(SERVICES) - 1),
    ), votes / votes.sum(-1, keepdims=True)


def report(out, rows, plans, scores, seeds, mode):
    y = np.array([r["target"] for r in rows])
    blocks = np.array([r["block"] for r in rows])
    ids = np.unique(blocks)
    rng = np.random.default_rng(20261223)
    weights = rng.multinomial(len(ids), np.ones(len(ids)) / len(ids), size=10000)
    sums = []
    ci = []
    details = []
    byseed = []
    masks = []
    byservice = []
    for row, p in zip(rows, plans):
        for j, (k, r, h) in enumerate(p):
            masks.append(
                dict(
                    trial=row["trial"],
                    index=j,
                    scenario=k,
                    repeat=r,
                    hidden=" ".join(SERVICES[i] for i in h),
                    source_hidden=row["target"] in h,
                )
            )
    table(out / "masks.csv", masks)
    table(out / "test.csv", rows)
    for k in titles:
        indices = [j for j, (key, _, _) in enumerate(plans[0]) if key == k]
        hide = np.array([[a in p[j][2] for j in indices] for a, p in zip(y, plans)])
        stats, votes = metrics(scores[:, indices], y)
        if k == "full":
            base = stats["accuracy"][:, 0].mean(-1)
        groups = {"all": np.ones_like(hide)}
        for key in ["outage", "delay", "signal", "50ms", "150ms", "300ms", "review"]:
            field = (
                "signal"
                if key == "signal"
                else (
                    "status"
                    if key == "review"
                    else "variant" if key.endswith("ms") else "cohort"
                )
            )
            groups[key] = np.broadcast_to(
                np.array(
                    [
                        str(r[field]) == ("True" if key == "signal" else key)
                        for r in rows
                    ]
                )[:, None],
                hide.shape,
            )
        if k.startswith("random"):
            groups.update(hidden=hide, visible=~hide)
        for group, mask in groups.items():
            use = mask.any(1)
            if not use.any():
                continue
            w = mask[use] / mask[use].sum(1, keepdims=True)
            mean = {
                key: np.einsum("ir,irms->ims", w, val[use])
                for key, val in stats.items()
            }
            vote = np.einsum("ir,irmsc->imsc", w, votes[use])
            hot = np.eye(len(SERVICES))[y[use]]
            support = hot.sum(0)
            tp = np.einsum("ic,imsc->msc", hot, vote)
            f1 = (2 * tp / np.maximum(support + vote.sum(0), 1e-12))[
                :, :, support > 0
            ].mean(-1)
            acc = mean["accuracy"].mean(-1)
            diff = acc[:, :1] - acc
            delta = acc - base[use]
            interaction = delta[:, :1] - delta
            membership = (blocks[use, None] == ids).astype(float)
            boot = weights @ membership.T
            boot = boot[boot.sum(1) > 0]
            boot /= boot.sum(1, keepdims=True)
            for label, matrix in [
                ("flow_minus_model", diff),
                ("change_from_full", delta),
                ("relative_change", interaction),
            ]:
                lo, hi = np.percentile(boot @ matrix * 100, [2.5, 97.5], axis=0)
                for j, m in enumerate(methods):
                    ci.append(
                        dict(
                            scenario=k,
                            group=group,
                            method=m,
                            contrast=label,
                            pp=matrix[:, j].mean() * 100,
                            lo=lo[j],
                            hi=hi[j],
                            blocks=int((membership.sum(0) > 0).sum()),
                        )
                    )
            for j, m in enumerate(methods):
                common = dict(
                    scenario=k,
                    group=group,
                    method=m,
                    n=int(use.sum()),
                    masks=int(mask.sum()),
                )
                sums.append(
                    dict(
                        **common,
                        **{a: v[:, j].mean() for a, v in mean.items()},
                        macro_f1=f1[j].mean(),
                        change_pp=100 * delta[:, j].mean(),
                    )
                )
                for b, seed in enumerate(seeds):
                    byseed.append(
                        dict(
                            **common,
                            seed=seed,
                            **{a: v[:, j, b].mean() for a, v in mean.items()},
                            macro_f1=f1[j, b],
                        )
                    )
                if group == "all":
                    for i, r in enumerate(rows):
                        details.append(
                            dict(
                                scenario=k,
                                method=m,
                                trial=r["trial"],
                                source=r["source"],
                                variant=r["variant"],
                                **{a: v[i, j].mean() for a, v in mean.items()},
                            )
                        )
                    for b, name in enumerate(SERVICES):
                        sel = y == b
                        if sel.any():
                            byservice.append(
                                dict(
                                    scenario=k,
                                    method=m,
                                    service=name,
                                    n=int(sel.sum()),
                                    accuracy=acc[sel, j].mean(),
                                    change_pp=delta[sel, j].mean() * 100,
                                )
                            )
    for file, data in [
        ("summary", sums),
        ("paired", ci),
        ("incidents", details),
        ("by_seed", byseed),
        ("by_service", byservice),
    ]:
        table(out / (file + ".csv"), data)
    render(out, sums, ci, mode)


def render(out, sums, ci, mode):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    import base64

    def val(k, m, g="all"):
        return next(
            r for r in sums if (r["scenario"], r["method"], r["group"]) == (k, m, g)
        )

    def pair(k, m, g="all", c="flow_minus_model"):
        return next(
            r
            for r in ci
            if (r["scenario"], r["method"], r["group"], r["contrast"]) == (k, m, g, c)
        )

    def interval(r):
        return f"{r['pp']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}]"

    def matrix(g, keys):
        html = (
            "<table><tr><th>Модель</th>"
            + "".join(f"<th>{titles[k]}</th>" for k in keys)
            + "</tr>"
        )
        for m in methods:
            html += (
                "<tr><td>"
                + m
                + "</td>"
                + "".join(f"<td>{100*val(k,m,g)['accuracy']:.2f}</td>" for k in keys)
                + "</tr>"
            )
        return html + "</table>"

    keys = list(titles)
    print("TEST · Accuracy, %")
    print(f"{'model':18}" + "".join(f"{k:>14}" for k in keys))
    for m in methods:
        print(f"{m:18}" + "".join(f"{100*val(k,m)['accuracy']:14.2f}" for k in keys))
    html = """<!doctype html><meta charset="utf-8"><title>RCA · Устойчивость</title><style>body{font:16px/1.5 sans-serif;max-width:1080px;margin:3% auto;padding:10px}table{border-collapse:collapse;width:100%;font-size:14px}td,th{border-bottom:1px solid #ccc;padding:6px;text-align:right}td:first-child,th:first-child{text-align:left}img{width:100%}tr,figure{break-inside:avoid}h2{break-after:avoid}</style><h1>Локализация источника сбоя при потере телеметрии</h1>"""
    html += (
        "<p>Режим CLIENT. Входящие вызовы к скрытым сервисам восстановлены по доступным клиентским спанам.</p>"
        if mode == "client"
        else "<p>Упрощённый режим кэша. Парные вызовы к скрытым сервисам удалены без реконструкции.</p>"
    )
    html += f"<p>Тестовых инцидентов — {val('full','flow_rca')['n']}. Три инициализации. Веса фиксированы. В каждом опыте сравниваются одинаковые маски. Историческая норма сохранена.</p>"
    html += "<h2>Accuracy, %</h2>" + matrix("all", keys)
    html += "<p>В двух целевых сценариях маска указывает на источник. Высокая точность может отражать реакцию на сам пропуск. Для оценки устойчивости при независимых потерях используйте случайные маски.</p>"
    html += "<h2>Случайные потери при скрытом источнике</h2><p>Вклад обмена сообщениями оценивается по разности FlowRCA и Flow Local. Изменение разности относительно полных данных показывает, как меняется преимущество при потере телеметрии.</p>"
    for k in keys[3:]:
        r = pair(k, "flow_local", "hidden")
        change = pair(k, "flow_local", "hidden", "relative_change")
        leader = max(methods, key=lambda m: val(k, m, "hidden")["accuracy"])
        text = (
            "Выше у FlowRCA"
            if r["lo"] > 0
            else "Выше у Flow Local" if r["hi"] < 0 else "Интервал включает ноль"
        )
        html += f"<p><b>{titles[k]}</b>. Наибольшая Accuracy у {leader} ({100*val(k,leader,'hidden')['accuracy']:.2f} %). Разность FlowRCA и Flow Local {interval(r)} п.п. {text}. Изменение разности {interval(change)} п.п.</p>"

    def figsave(fig, name):
        fig.tight_layout()
        for ext in ["png", "svg"]:
            fig.savefig(out / (name + "." + ext), dpi=170, bbox_inches="tight")
        plt.close(fig)
        return (
            '<img alt="'
            + name
            + '" src="data:image/png;base64,'
            + base64.b64encode((out / (name + ".png")).read_bytes()).decode()
            + '">'
        )

    fig, ax = plt.subplots(figsize=(11, 4.7))
    a = np.array([[val(k, m)["accuracy"] * 100 for k in keys] for m in methods])
    ax.imshow(a, aspect="auto", vmin=0, vmax=100, cmap="Blues")
    ax.set_xticks(
        range(6),
        [
            "Полные",
            "Без RED\nисточника",
            "Без данных\nисточника",
            "25 %",
            "50 %",
            "75 %",
        ],
    )
    ax.set_yticks(range(8), methods)
    for (i, j), v in np.ndenumerate(a):
        ax.text(
            j,
            i,
            f"{v:.1f}",
            color="white" if v >= 60 else "black",
            ha="center",
            va="center",
        )
    html += figsave(fig, "accuracy")
    html += "<h2>Парное сравнение, п.п.</h2><p>Разность Accuracy с 95 % процентильным интервалом. 10 000 выборок блоков с возвращением. Интервалы без поправки на множественные сравнения. Интервал, включающий ноль, не подтверждает преимущество.</p><table><tr><th>Условия</th><th>FlowRCA − Flow Local</th><th>FlowRCA − LSTM</th><th>FlowRCA относительно полных данных</th></tr>"
    for k in keys:
        d = interval(pair(k, "flow_local"))
        print(k, "FlowRCA − Flow Local", d)
        html += f"<tr><td>{titles[k]}</td><td>{d}</td><td>{interval(pair(k,'lstm'))}</td><td>{interval(pair(k,'flow_rca',c='change_from_full'))}</td></tr>"
    html += "</table><h2>Случайные потери</h2>"
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7), sharey=True)
    for ax, g, title in zip(
        axes, ["hidden", "visible"], ["Источник скрыт", "Источник наблюдается"]
    ):
        for i, m in enumerate(methods):
            ax.plot(
                [25, 50, 75],
                [100 * val(k, m, g)["accuracy"] for k in keys[3:]],
                marker="o",
                label=m,
                lw=2 if i < 3 else 1,
                ls="-" if i < 3 else "--",
            )
        ax.set(
            title=title,
            xticks=[25, 50, 75],
            ylim=(-2, 102),
            xlabel="Скрытые сервисы, %",
        )
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("Accuracy, %")
    axes[1].legend(loc="center left", bbox_to_anchor=(1, 0.5), fontsize=8)
    html += figsave(fig, "random")
    for g, t in [
        ("hidden", "Источник скрыт"),
        ("visible", "Источник наблюдается"),
        ("outage", "Изоляция"),
        ("delay", "Задержка"),
        ("signal", "Подтверждённый эффект"),
    ]:
        html += f"<h2>{t} · Accuracy, %</h2>" + matrix(
            g, keys[3:] if g in ("hidden", "visible") else keys
        )
    html += "<p>Flow Local сохраняет агрегаты рёбер и характеристики графа в признаках узлов. Сравнение с FlowRCA оценивает добавление обмена сообщениями. Результаты относятся к данному стенду и выбранным маскам.</p>"
    (out / "report.html").write_text(html, encoding="utf-8")
