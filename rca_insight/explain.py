"""Local attribution of the ensemble's top-two margin. No access to incident labels."""

import torch
from dataclasses import replace
from collections import defaultdict


def category(name):
    if name.startswith("edge."):
        return "Атрибуты рёбер"
    if name.startswith(("L:", "logs.")):
        return "Логи"
    if name.startswith(("T:", "M:")):
        return "События трасс" if name[0] == "T" else "События метрик"
    if name.startswith(("messaging.", "async.")):
        return "Сообщения и Kafka"
    if name.startswith("probe."):
        return "Клиент k6"
    if name.startswith("in."):
        return "Входящие вызовы"
    if name.startswith("out."):
        return "Исходящие вызовы"
    if ".trace." in name:
        return "Спаны сервиса"
    if name.split(".")[-1] in (
        "in_degree",
        "out_degree",
        "pagerank",
        "betweenness",
        "closeness",
    ):
        return "Топология"
    if name.split(".")[-1] in ("pod_count", "ready", "restarts"):
        return "Состояние Pod"
    return "Задержка, ошибки и RPS"


def ordered(items):
    return sorted(
        ((str(k), float(v)) for k, v in items if v != 0), key=lambda p: -abs(p[1])
    )


def explain(models, inp, names, fields, edge_fields, rows, steps=32):
    # DiagFusion encodes events in an inference-mode block. Clone before autograd.
    b = replace(inp, **{k: v.detach().clone() for k, v in vars(inp).items()})
    n, t, d = b.x.shape
    if len(names) != n or len(fields) != d or b.attr.shape[1] != len(edge_fields):
        raise ValueError("Размерности входа не совпали")
    first, second = rows[:2]
    i, j = names.index(first["service"]), names.index(second["service"])

    def margin(x):
        scores = torch.stack([m(x)[0] for m in models]).mean(0)
        return scores[i] - scores[j]

    with torch.no_grad():
        gap = margin(b).item()
        zero = margin(
            replace(b, x=torch.zeros_like(b.x), attr=torch.zeros_like(b.attr))
        ).item()
    if abs(gap - (first["score"] - second["score"])) > 1e-4:
        raise ValueError("Изменился исходный прогноз")
    gx = torch.zeros_like(b.x)
    ge = torch.zeros_like(b.attr)
    for k in range(steps):
        alpha = (k + 0.5) / steps
        x = (b.x * alpha).requires_grad_()
        e = (b.attr * alpha).requires_grad_()
        dx, de = torch.autograd.grad(
            margin(replace(b, x=x, attr=e)), (x, e), allow_unused=True
        )
        if dx is not None:
            gx += dx
        if de is not None:
            ge += de
    X = gx * b.x / steps
    E = ge * b.attr / steps
    if not torch.isfinite(X).all() or not torch.isfinite(E).all():
        raise ValueError("Нечисловые вклады")
    f = list(zip(fields, X.sum((0, 1)).tolist())) + list(
        zip(["edge." + s for s in edge_fields], E.sum(0).tolist())
    )
    group = defaultdict(float)
    for name, val in f:
        group[category(name)] += val
    node = ordered(zip(names, X.sum((1, 2)).tolist()))
    time = X.sum((0, 2))
    if E.numel():
        time.index_add_(0, b.links[0] % t, E.sum(1))
    by_pair = []
    graph = type(models[0]).__module__.split(".")[-1] in (
        "graphsage",
        "gat",
        "graph_transformer",
        "diagfusion_otel",
    )
    if graph:
        u, v = b.links // t
        ids = u * n + v
        with torch.no_grad():
            for code in ids.unique().tolist():
                keep = ids != code
                change = (
                    gap
                    - margin(
                        replace(b, links=b.links[:, keep], attr=b.attr[keep])
                    ).item()
                )
                by_pair.append((names[code // n] + " → " + names[code % n], change))
    errors = abs(gap - zero - float(X.sum() + E.sum()))
    # Keep the largest concrete location per input feature for drill-down.
    loc = {}
    for layer, z in [("node", X), ("edge", E)]:
        if not z.numel():
            continue
        flat = z.flatten(0, 1) if layer == "node" else z
        peak = flat.abs().argmax(0).tolist()
        for col, k in enumerate(peak):
            if layer == "node":
                key = fields[col]
                service = names[k // t]
                w = k % t
            else:
                key = "edge." + edge_fields[col]
                src, dst = b.links[:, k].tolist()
                service = names[src // t] + " → " + names[dst // t]
                w = src % t
            if flat[k, col] != 0:
                loc[key] = [service, 2 * w, float(flat[k, col])]
    return dict(
        first=first["service"],
        second=second["service"],
        gap=gap,
        zero=zero,
        residual=errors,
        steps=steps,
        groups=ordered(group.items()),
        nodes=node,
        features=ordered(f),
        edges=ordered(by_pair),
        timeline=time.tolist() if t > 1 else [],
        loc=loc,
        graph=graph,
    )


def explain_case(model, record, key):
    c, names, results = record
    method, profile = key.split("/")
    if profile == "events":
        from protocol import SERVICES

        fields = model.vocab["words"]
        edges = []
        names = list(SERVICES)
    else:
        fields = model.schema[profile]["x"]
        edges = model.schema[profile]["edge"]
    return explain(
        model.models[method, profile],
        c.inputs[profile],
        names,
        fields,
        edges,
        results[key],
    )
