from collections import Counter, defaultdict
from contextlib import redirect_stdout
import csv, gzip, json, time, math, statistics
from types import SimpleNamespace
from capture import dump, save, load
import journal, app_logs, bundle, dataset, jaeger_graph as graph, otel_rca_v2 as prom
from protocol import PARTS, coverage
from stream import read, kstats
import timing as tm
from pathlib import Path
import tempfile

import quality as checks
from quality import Incomplete


def lines(rows):
    return "".join(
        json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in rows
    ).encode()


def request_peer(r):
    return (
        r["scenario"]
        if r["scenario"] in ("agent", "mcp", "chatbot")
        else "frontend-proxy"
    )


def audit_load(root, phase, start, end, folder, state):
    logs = sorted(read(folder, "logs", start, end), key=lambda r: r["time_ns"])
    counts = Counter(r["service"] for r in logs)
    k6 = list(read(folder, "k6", start, end))
    probes = [
        dict(
            service=request_peer(r),
            code=r["code"],
            start_ns=int((r["t"] - r["value"] / 1000) * 1e9),
            end_ns=int(r["t"] * 1e9),
        )
        for r in k6
        if r["metric"] == "http_req_duration"
    ]
    modalities = root / "modalities"
    save(modalities / (phase + ".jsonl.gz"), gzip.compress(lines(logs), 1, mtime=0))
    dump(
        modalities / (phase + ".json"),
        dict(
            version=1,
            phase=phase,
            start=start,
            end=end,
            placements=state,
            absent=[],
            records={s: counts[s] for s in state},
            templates=len({r["template"] for r in logs}),
            probes=probes,
            k6=kstats(k6),
        ),
    )
    return k6


def add_clients(path, k6, period):

    seen = set()
    with (path / "edges.csv").open("a", newline="") as f:
        writer = csv.writer(f)
        for a, b, phase in period.windows():
            groups = defaultdict(list)
            for row in k6:
                if (
                    row["metric"] == "http_req_duration"
                    and a / 1e9 <= row["t"] < b / 1e9
                ):
                    groups[request_peer(row), row["name"]].append(row)
            for key, rows in groups.items():
                target, op = key
                n = len(rows)
                ms = sorted(r["value"] for r in rows)
                errors = sum(not 200 <= r["code"] < 300 for r in rows)
                writer.writerow(
                    [
                        graph.utc(b),
                        "rca-load",
                        target,
                        "k6/" + op,
                        "client_only",
                        "",
                        "",
                        "",
                        phase,
                        n,
                        ms[math.ceil(0.95 * n) - 1],
                        n * 1e9 / period.width,
                        errors / n,
                        statistics.mean(ms),
                        statistics.median(ms),
                        errors,
                        ms[math.ceil(0.99 * n) - 1],
                        None,
                        None,
                    ]
                )
                if phase == "normal":
                    seen.add(key)
    with (path / "topology.csv").open("a", newline="") as f:
        for target, op in sorted(seen):
            n = sum(
                r["metric"] == "http_req_duration"
                and r["name"] == op
                and r["t"] < period.normal_stop / 1e9
                for r in k6
            )
            csv.writer(f).writerow(
                ["rca-load", target, "k6/" + op, n, "client_only", "", "", ""]
            )


def materialize(root, folder, a, job=None, b=None, c=None, ref=None):
    root.mkdir(parents=True, exist_ok=True)
    phases = [("normal", a, a + tm.BASE)]
    if job:
        phases.extend(
            [("incident", b, b + tm.DURATION), ("recovery", c, c + tm.RECOVERY)]
        )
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
        if not job or phase != "normal":
            k6.extend(
                audit_load(
                    root, phase, x, y, folder, app_logs.roster(samples[0]["pods"])
                )
            )
        else:
            k6.extend(read(folder, "k6", x, y))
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
    if quality["issues"]:
        raise Incomplete(quality["issues"])
    for out in (root / "combined/dataset", fine / "dataset"):
        with (out / "tail_support.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(
                [
                    "phase",
                    "end",
                    "kind",
                    "service",
                    "operation",
                    "n",
                    "p95_n_ge_20",
                    "p99_n_ge_100",
                ]
            )
            for line in (out / "snapshots.jsonl").read_text().splitlines():
                row = json.loads(line)
                for node in row["nodes"]:
                    n = node["trace_activity"].get("SERVER", {}).get("observed", 0)
                    w.writerow(
                        [
                            row["phase"],
                            row["window_end_utc"],
                            "trace_server",
                            node["service"],
                            "",
                            n,
                            n >= 20,
                            n >= 100,
                        ]
                    )
                for e in row["edges"]:
                    n = e["observed_spans"]
                    w.writerow(
                        [
                            row["phase"],
                            row["window_end_utc"],
                            e["kind"],
                            e["callee"],
                            e["operation"],
                            n,
                            n >= 20,
                            n >= 100,
                        ]
                    )
    checks.support_tables(root, folder, phases, period, target)
    import shutil

    with (
        (target / "spans.jsonl").open("rb") as f,
        gzip.open(target / "spans.jsonl.gz", "wb", compresslevel=1) as out,
    ):
        shutil.copyfileobj(f, out)
    (fg / "spans.jsonl").unlink()
    (target / "spans.jsonl").unlink()
    return quality


def audit(root, job, ref):
    source = job["source"]
    snap = [
        json.loads(line)
        for line in (root / "combined/dataset/snapshots.jsonl").read_text().splitlines()
    ]
    stats = {}
    notes = []
    delivery = load(root / "combined/graph/delivery.json")
    if delivery["conflicts"] or delivery["ambiguous"]:
        notes.append("Конфликт связей Kafka")
    fine = load(root / "fine/dataset/quality.json")
    if fine["issues"] or fine["empty_windows"]:
        notes.append("Неполные окна 4 с")
    for phase in ("normal", "incident", "recovery"):
        samples = [r for r in snap if r["phase"] == phase]
        idx = load(
            (ref if phase == "normal" else root) / "modalities" / (phase + ".json")
        )
        nodes = [next(n for n in r["nodes"] if n["service"] == source) for r in samples]
        calls = [
            e
            for r in samples[:: tm.WIDTH // tm.STEP]
            for e in r["edges"]
            if e["callee"] == source
        ]
        times = [e["p95_ms"] for e in calls if e["p95_ms"] is not None]
        stats[phase] = dict(
            windows=len(samples),
            calls=sum(e["observed_spans"] for e in calls),
            errors=sum(e["error_count"] for e in calls),
            incoming_p95_median=statistics.median(times) if times else None,
            resources=sum(
                n["cpu_cores"] != None and n["memory_bytes"] != None for n in nodes
            ),
            logs=idx["records"][source],
            dropped=sum(x["dropped"] for x in idx["k6"].values()),
        )
    b, a = stats["normal"], stats["incident"]
    if source in ("accounting", "fraud-detection"):
        meta = load(root / "incident.json")
        with (root / "combined/graph/async_timing.csv").open() as f:
            entries = [r for r in csv.DictReader(f) if r["callee"] == source]
        for phase, x, y in [
            ("normal", "baseline_start", "baseline_end"),
            ("incident", "start", "end"),
        ]:
            l, h = graph.timestamp(meta[x]), graph.timestamp(meta[y])
            times = [
                float(r["start_delta_ms"])
                for r in entries
                if l <= int(r["publish_start_ns"]) < int(r["consume_end_ns"]) <= h
                and float(r["start_delta_ms"]) >= 0
            ]
            stats[phase]["publish_to_consumer_ms"] = (
                statistics.median(times) if len(times) >= 10 else None
            )

    if b["calls"] < 10:
        notes.append("Мало входящих вызовов в норме")
    if a["resources"] < 7:
        notes.append("Мало ресурсных данных")
    if any(v["dropped"] for v in stats.values()):
        notes.append("Пропуски k6")
    if job["cohort"] == "outage":
        signal = b["calls"] >= 10 and (
            a["calls"] < b["calls"] * tm.DURATION / tm.BASE / 4
            or a["errors"] / max(a["calls"], 1) > b["errors"] / b["calls"] + 0.2
        )
    else:
        if a["calls"] < 10:
            notes.append("Менее 10 входящих вызовов")
        signal = bool(
            a["incoming_p95_median"] is not None
            and b["incoming_p95_median"] is not None
            and b["calls"] >= 10
            and a["calls"] >= 10
            and a["incoming_p95_median"]
            >= b["incoming_p95_median"] + int(job["variant"][:-2]) * 0.35
        )
        if (
            a.get("publish_to_consumer_ms") is not None
            and b.get("publish_to_consumer_ms") is not None
        ):
            signal = (
                signal
                or a["publish_to_consumer_ms"]
                >= b["publish_to_consumer_ms"] + int(job["variant"][:-2]) * 0.35
            )
    if not signal:
        notes.append("Эффект не подтверждён")
    report = dict(
        status="review" if notes else "captured",
        signal=signal,
        issues=[],
        notes=notes,
        details=stats,
        windows={k: v["windows"] for k, v in stats.items()},
        baseline_calls=b["calls"],
        incident_calls=a["calls"],
        resources=a["resources"],
    )
    dump(root / "audit.json", report)
    return report


def build_one(base, record):
    try:
        return _build_one(base, record)
    except Incomplete:
        folder = base / record["split"] / f"{record['id']:04d}"
        marker = folder / "record.json"
        if marker.is_file() and not (folder / "done.json").exists():
            marker.rename(folder / ("incomplete-" + str(time.time_ns()) + ".json"))
        raise


def _build_one(base, record):
    tm.select(record["job"]["duration"] == 60)
    split = base / record["split"]
    parent = split / f"{record['id']:04d}"
    j = record["job"]
    if journal.verify(parent, j, {}):
        return
    ref = split / record["reference"]
    folder = base / "sessions" / record["session"]
    if not (ref / "built.json").exists():
        with tempfile.TemporaryDirectory(dir=split) as tmp:
            new = Path(tmp) / ref.name
            materialize(new, folder, record["a"])
            dump(new / "built.json", dict(session=folder.name, start=record["a"]))
            new.rename(ref)
    if load(ref / "built.json") != dict(session=folder.name, start=record["a"]):
        raise ValueError("Чужая норма")
    root = parent / ("try-" + str(time.time_ns()))
    dump(root / "job.json", j)
    materialize(root, folder, record["a"], j, record["b"], record["c"], ref)
    if "recovered" in record:
        lo, hi = record["c"], record["recovered"]["t"]
        dump(
            root / "recovery_full.json",
            dict(start=lo, end=hi, confirmation=record["recovered"]),
        )
        with gzip.open(root / "recovery_full.jsonl.gz", "wt") as out:
            for kind in (
                "pods",
                "spans",
                "metrics",
                "metrics4",
                "logs",
                "k6",
                "prom_raw",
            ):
                for row in read(folder, kind, lo, hi):
                    print(json.dumps([kind, row], ensure_ascii=False), file=out)
    outcome = audit(root, j, ref)
    if "unique_cpu" in record:
        outcome["unique_cpu"] = record["unique_cpu"]
        if record["unique_cpu"] < tm.DURATION / 2:
            outcome["notes"].append("Низкая частота счётчика CPU")
        outcome["k6"] = record["k6_incident"]
        rates = load(base / "series.json")["rates"]
        if any(
            outcome["k6"].get(k, {}).get("iterations", 0) < v * tm.DURATION * 0.85
            for k, v in rates.items()
        ):
            outcome["notes"].append("Недостаточная интенсивность k6")
        if any(outcome["k6"].get(k, {}).get("dropped", 0) for k in rates):
            outcome["notes"].append("Пропуски k6 в инциденте")
        outcome["capture_check"] = record.get("checks", {})
        if outcome["notes"]:
            outcome["status"] = "review"
        dump(root / "audit.json", outcome)
    journal.commit(root, j, ref)


def build(base):
    tm.series(base)
    hashes = {}
    seen = {}
    for part in PARTS:
        path = base / part
        if not (path / "plan.json").exists():
            continue
        plan = load(path / "plan.json")
        for i, j in enumerate(plan["jobs"], 1):
            folder = path / f"{i:04d}"
            if journal.verify(folder, j, seen):
                continue
            if not (folder / "record.json").exists():
                continue
            print("Обработка", part, i, j["scenario"], flush=True)
            with (folder / "build.log").open("w") as out, redirect_stdout(out):
                build_one(base, load(folder / "record.json"))
        if all(
            (path / f"{i:04d}" / "done.json").exists()
            for i in range(1, len(plan["jobs"]) + 1)
        ):
            bundle.build(path, plan)
            hashes[part] = {
                n: journal.checksum(path / n) for n in ["labels.csv", "dataset.jsonl"]
            }
    coverage(base)
    if len(hashes) == 3:
        dump(base / "complete.json", hashes)
    checks.summarize(base)
