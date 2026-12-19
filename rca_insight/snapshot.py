"""v5 export for a rolling window. No label, recovery phase or training writes."""

from pathlib import Path
import gzip, json, tempfile
from types import SimpleNamespace
import timing as tm
from offline import (
    read,
    lines,
    graph,
    dataset,
    app_logs,
    audit_load,
    add_clients,
    prom,
    dump,
    load,
    save,
)


def materialize(root, folder, a, job=None, b=None, c=None, ref=None):
    root.mkdir(parents=True, exist_ok=True)
    phases = [("normal", a, a + tm.BASE)]
    if job:
        phases.append(("incident", b, b + tm.DURATION))
    meta = dict(
        mode="incident" if job else "normal",
        segmented=bool(job),
        baseline_start=prom.iso(a),
        baseline_end=prom.iso(a + tm.BASE),
        start=prom.iso(b if job else a + tm.BASE),
        end=prom.iso(b + tm.DURATION if job else a + tm.BASE),
        off_confirmed=prom.iso(c if job else a + tm.BASE),
        capture_end=prom.iso(phases[-1][2]),
        window_seconds=tm.WIDTH,
        step_seconds=tm.STEP,
        session=folder.name,
        reference=ref.name if ref else root.name,
        **(job or {}),
    )
    dump(root / "incident.json", meta)
    podrows = []
    metrics = []
    k6 = []
    for phase, x, y in phases:
        samples = list(read(folder, "pods", x, y))
        if (
            not samples
            or max(
                v - u
                for u, v in zip(
                    [x] + [r["t"] for r in samples], [r["t"] for r in samples] + [y]
                )
            )
            > 4
        ):
            raise Incomplete("Пропуски Kubernetes " + phase)
        for r in samples:
            podrows.append(dict(r, phase=phase, time=prom.iso(r["t"])))
        k6.extend(
            audit_load(root, phase, x, y, folder, app_logs.roster(samples[0]["pods"]))
        )
        grid = set(range(x + tm.WIDTH, y + 1, tm.STEP))
        for r in read(folder, "metrics", x + tm.WIDTH, y + 1):
            t = r.pop("t")
            if t in grid:
                metrics.append(r)
    save(root / "kubernetes.jsonl", lines(podrows))
    if not metrics:
        raise Incomplete("Нет данных Prometheus")
    prom.write_csv(root / "metrics.csv", metrics)
    period, _ = graph.read_run(root)
    target = root / "combined/graph"
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        path = Path(tmp) / "input.jsonl"
        with path.open("w") as f:
            for phase, x, y in phases:
                for r in read(folder, "spans", x - 3, y + 0.00001):
                    if r["t"] <= x and r["kind"] != "PRODUCER":
                        continue
                    r.pop("t")
                    print(json.dumps(r, ensure_ascii=False), file=f)
        graph.run(SimpleNamespace(run=root, file=path, out=target, dual=True))
    meta_graph = load(target / "summary.json")
    meta_graph["source"] = {
        "provider": "OTLP HTTP JSON",
        "session": folder.name,
        "extra_client_metrics": "k6",
        "graph_svg": "OTLP only",
    }
    dump(target / "summary.json", meta_graph)
    fine = root / "fine"
    fine.mkdir()
    dump(fine / "incident.json", dict(meta, window_seconds=4, step_seconds=2))
    fine_rows = []
    for phase, x, y in phases:
        grid = set(range(x + 4, y + 1, 2))
        for r in read(folder, "metrics4", x + 4, y + 1):
            t = r.pop("t")
            if t in grid:
                fine_rows.append(r)
    if not fine_rows:
        raise Incomplete("Нет метрик коротких окон")
    prom.write_csv(fine / "metrics.csv", fine_rows)
    (fine / "kubernetes.jsonl").hardlink_to(root / "kubernetes.jsonl")
    fg = target / "fine"
    for name in ("spans.jsonl", "topics.csv", "nodes.csv"):
        (fg / name).hardlink_to(target / name)
    dump(fg / "summary.json", dict(meta_graph, window_seconds=4, step_seconds=2))
    grid, _ = graph.read_run(fine)
    add_clients(fg, k6, grid)
    dataset.build(fine, fg, fine / "dataset")
    add_clients(target, k6, period)
    quality = dataset.build(root, target, root / "combined/dataset")
    import shutil

    with (
        (target / "spans.jsonl").open("rb") as f,
        gzip.open(target / "spans.jsonl.gz", "wb", compresslevel=1) as out,
    ):
        shutil.copyfileobj(f, out)
    (fg / "spans.jsonl").unlink()
    (target / "spans.jsonl").unlink()
    return quality
