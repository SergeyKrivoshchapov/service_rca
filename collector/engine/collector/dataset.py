import csv
import json
from collections import defaultdict, Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import math

from capture import dump, load
from jaeger_graph import read_run, utc, timestamp

KEY = "caller callee operation kind system topic consumer_group".split()
NODE = ["p50_ms", "p99_ms", "p95_ms", "requests_per_second", "error_fraction"]
EDGE = "observed_spans p95_ms observed_per_second error_fraction mean_ms median_ms error_count p99_ms server_p95_ms server_error_fraction".split()


def read(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        yield from csv.DictReader(file)


def values(row, fields):
    result = {}
    for key in fields:
        value = row[key]
        if value == "":
            result[key] = None
            continue
        x = int(value) if key in ("observed_spans", "error_count") else float(value)
        if not math.isfinite(x) or x < 0 or ("fraction" in key and x > 1):
            raise ValueError(f"{key}={value}")
        result[key] = x
    return result


def activity(graph, period):

    from bisect import bisect_left

    ends = sorted(t for _, t, p in period.windows() if p != "mixed")
    grouped = defaultdict(list)
    with (graph / "spans.jsonl").open() as f:
        for line in f:
            span = json.loads(line)
            t = span["end_ns"]
            for i in range(bisect_left(ends, t), bisect_left(ends, t + period.width)):
                grouped[ends[i], span["service"], span["kind"]].append(
                    ((t - span["start_ns"]) / 1e6, int(span["status"] == "ERROR"))
                )
    out = defaultdict(dict)
    for (end, service, kind), values in grouped.items():
        durations = sorted(v for v, e in values)
        count = len(values)
        out[end, service][kind] = dict(
            observed=count,
            observed_per_second=count * 1e9 / period.width,
            error_fraction=sum(e for v, e in values) / count,
            **{
                f"p{q}_ms": durations[math.ceil(q * count / 100) - 1]
                for q in (50, 95, 99)
            },
        )
    return out


def build(root, graph, out):
    if out.exists():
        raise ValueError(f"Каталог уже существует: {out}")
    period, candidates = read_run(root)
    summary = load(graph / "summary.json")
    if (
        timestamp(summary["begin"]),
        timestamp(summary["onset"]),
        timestamp(summary["end"]),
        timestamp(summary.get("fault_end", summary["end"])),
    ) != (period.begin, period.onset, period.end, period.fault_end):
        raise ValueError("Границы графа и метрик различаются")
    windows = {stop: (left, phase) for left, stop, phase in period.windows()}
    coverage = {
        timestamp(r["window_end_utc"]): (r["phase"], int(r["completed_spans"]))
        for r in read(graph / "coverage.csv")
    }
    if {t: v[0] for t, v in coverage.items()} != {t: v[1] for t, v in windows.items()}:
        raise ValueError("Разные окна графа и метрик")
    by_kind = activity(graph, period)
    node_data = defaultdict(dict)
    for row in read(root / "metrics.csv"):
        node_data[timestamp(row["window_end_utc"])][row["service"]] = values(row, NODE)
    topology = [{k: row[k] for k in KEY} for row in read(graph / "topology.csv")]
    known = {tuple(r[k] for k in KEY) for r in topology}
    from protocol import SERVICES

    nodes = (
        set(SERVICES) | {r["service"] for r in read(graph / "nodes.csv")} | candidates
    )
    matched_nodes = set()
    for r in topology:
        matched_nodes.update([r["caller"], r["callee"]])
    edge_data = defaultdict(list)
    messaging = defaultdict(list)
    for name, mapping in [("edges", edge_data), ("messaging", messaging)]:
        for r in read(graph / (name + ".csv")):
            t = timestamp(r["window_end_utc"])
            if t not in windows or windows[t][1] != r["phase"]:
                raise ValueError(f"Несогласованное окно в {name}")
            if name == "edges":
                edge = {k: r[k] for k in KEY}
                edge["in_baseline"] = tuple(r[k] for k in KEY) in known
                mapping[t].append(edge | values(r, EDGE))
            else:
                fields = (
                    "service kind system topic consumer_group operation action".split()
                )
                mapping[t].append({k: r[k] for k in fields} | values(r, EDGE[:-2]))
    warnings = list(summary["warnings"])
    failures = []
    if not topology:
        failures.append("Нет подтверждённых межсервисных рёбер в норме")
    if summary["stats"].get("saturated_intervals"):
        failures.append("Есть интервалы с возможным усечением Jaeger")
    if not matched_nodes.intersection(candidates):
        failures.append("Нет пересечения сервисов метрик с рёбрами графа")
    counts = Counter()
    empty = defaultdict(list)
    missing = Counter()
    full = defaultdict(set)
    observed = set()
    history = [
        json.loads(line)
        for line in (root / "kubernetes.jsonl").read_text().splitlines()
    ]
    with TemporaryDirectory(dir=out.parent) as tmp:
        folder = Path(tmp)

        dump(
            folder / "topology.json",
            dict(
                nodes=sorted(nodes),
                edges=topology,
                topics=list(read(graph / "topics.csv")),
            ),
        )
        with (folder / "snapshots.jsonl").open("w", encoding="utf-8") as file:
            for t, (left, phase) in windows.items():
                counts[phase] += 1
                if phase == "mixed":
                    continue
                names = nodes | set(node_data[t]) | {r["service"] for r in messaging[t]}
                for e in edge_data[t]:
                    names.update([e["caller"], e["callee"]])
                observed.update(names)
                row_nodes = []
                for n in sorted(names):
                    data = node_data[t].get(n, dict.fromkeys(NODE))
                    row_nodes.append(
                        dict(service=n, trace_activity=by_kind.get((t, n), {}), **data)
                    )
                    if all(v is not None for v in data.values()):
                        full[phase].add(n)
                    if n in candidates:
                        missing.update(k for k in NODE if data[k] is None)
                if not any(r["p95_ms"] is not None for r in row_nodes):
                    empty["p95"].append(utc(t))
                if not coverage[t][1]:
                    empty["traces"].append(utc(t))
                if not edge_data[t]:
                    empty["edges"].append(utc(t))
                sample = dict(
                    window_start_utc=utc(left),
                    window_end_utc=utc(t),
                    phase=phase,
                    nodes=row_nodes,
                    edges=edge_data[t],
                    messaging=messaging[t],
                )
                enrich(sample, history)
                print(
                    json.dumps(sample, ensure_ascii=False, allow_nan=False), file=file
                )
        for k, times in empty.items():
            outage = load(root / "incident.json").get("cohort") == "outage"
            broken = [
                t
                for t in times
                if windows[timestamp(t)][1] == "normal"
                or (windows[timestamp(t)][1] == "incident" and not outage)
            ]
            (failures if broken else warnings).append(f"Пустые окна {k}: {len(times)}")
        for phase in (
            ("normal", "incident") if period.onset < period.end else ("normal",)
        ):
            if not counts[phase] or (
                not full[phase]
                and not (
                    phase == "incident"
                    and load(root / "incident.json").get("cohort") == "outage"
                )
            ):
                failures.append(f"Нет полных измерений узлов в фазе {phase}")
        if missing:
            warnings.append("Есть пропуски метрик. См. missing_cells")
        source = load(root / "incident.json").get("source")
        if source and source not in observed:
            failures.append("Источник сбоя не представлен среди узлов")
        elif source and source not in full["incident"]:
            warnings.append(
                "Для источника нет полного набора SERVER-метрик во время сбоя"
            )
        if source and source not in matched_nodes:
            warnings.append("Источник отсутствует на рёбрах штатного графа")
        report = dict(
            schema_version=4,
            mode=summary["mode"],
            windows=counts,
            snapshots=sum(counts.values()) - counts["mixed"],
            baseline_edges=len(topology),
            client_only_edges=sum(e["kind"] == "client_only" for e in topology),
            sync_edges=sum(e["kind"] == "sync" for e in topology),
            async_edges=sum(e["kind"] == "async" for e in topology),
            baseline_nodes=sorted(nodes),
            metrics_services=sorted(candidates),
            graph_only=sorted(observed - candidates),
            without_baseline_edges=sorted(candidates - matched_nodes),
            complete_services={k: sorted(v) for k, v in full.items()},
            missing_cells=missing,
            empty_windows=empty,
            warnings=warnings,
            issues=failures,
            coverage_guaranteed=False,
        )
        dump(folder / "quality.json", report)
        folder.rename(out)
    print(
        f"Окон в датасете: {report['snapshots']}, смешанных исключено: {counts['mixed']}"
    )
    print(
        f"Рёбра в норме по операциям: sync={report['sync_edges']}, async={report['async_edges']}"
    )
    print("Рёбра client_only:", report["client_only_edges"])
    print("Только в графе:", ", ".join(report["graph_only"]) or "—")
    for issue in failures:
        print("Проверьте:", issue)
    print("Контроль качества:", out / "quality.json")
    return report


def enrich(sample, history):
    from structure import centralities

    left, right = map(timestamp, (sample["window_start_utc"], sample["window_end_utc"]))
    valid = [
        h
        for h in history
        if h["phase"] == sample["phase"] and left <= timestamp(h["time"]) <= right
    ]
    names = [n["service"] for n in sample["nodes"]]
    structural = centralities(names, sample["edges"])
    for edge in sample["edges"] + sample["messaging"]:
        edge["p50_ms"] = edge["median_ms"]
    for node in sample["nodes"]:
        name = node["service"]
        node.update(structural[name])
        node.update(
            has_server_metrics=node.get("requests_per_second") is not None,
            pod_count=None,
            cpu_cores=None,
            memory_bytes=None,
            ready=None,
            restarts=None,
        )
        if not valid:
            continue
        row = valid[-1]
        pods = [
            k for k in row["pods"] if k.rsplit("-", 2)[0] == name or k == name + "-0"
        ]
        node["pod_count"] = len(pods)
        if not pods:
            continue
        node["ready"] = all(row["pods"][p]["ready"] for p in pods)
        node["restarts"] = sum(row["pods"][p]["restarts"] for p in pods)
        for field, key, scale in [
            ("cpu_cores", "cpu_nanocores", 1e-9),
            ("memory_bytes", "memory_bytes", 1),
        ]:
            vals = [row.get("resources", {}).get(p, {}).get(key) for p in pods]
            if None not in vals:
                node[field] = sum(vals) * scale
