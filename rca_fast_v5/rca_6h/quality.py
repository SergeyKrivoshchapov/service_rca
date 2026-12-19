"""Technical checks are independent of whether the injected fault produced an anomaly."""

from contextlib import closing
from collections import Counter, defaultdict
import math, csv, io
import stream
from protocol import SERVICES, PARTS
from capture import dump, load, save
from otel_rca_v2 import COUNTER


class Incomplete(RuntimeError):
    pass


def covered(intervals, start, end):
    edge = start
    for a, b in sorted(intervals):
        if a > edge:
            return False
        edge = max(b, edge)
        if edge >= end:
            return True
    return False


def check_pods(folder,start,end):
    times=[start]+[x["t"] for x in stream.read(folder,"pods",start,end)]+[end]
    gap,left=max((b-a,a) for a,b in zip(times,times[1:]))
    if len(times)==2 or gap>4:
        raise Incomplete(f"Kubernetes {gap:.3f} с с отметки {left}, интервал {start}–{end}")
    return gap


def verify_interval(folder, start, end, rates, roster):
    """Reject missing source intervals. Missing activity at one service is valid during an outage."""
    gap=check_pods(folder,start,end)
    issues = []
    with closing(stream.db(folder)) as db:
        for name in ("logs", "metrics", "metrics4", "prom_raw"):
            parts = list(
                db.execute(
                    "select lo,hi from packets where kind=? and lo<=? and hi>=?", (name, end, start)
                )
            )
            if name in ("metrics", "metrics4"):
                parts = [(a - 1, b) for a, b in parts]
            if not covered(parts, start, end):
                issues.append("разрыв " + name)
    present = {k: set() for k in ("k6", "spans", "prom_raw", "pods")}
    for name in present:
        # Inspect actual event times, including rows in a packet whose last
        # event falls after this interval. Packet maxima are not event coverage.
        for r in stream.read(folder, name, start, end):
            present[name].add(int(r["t"]))
    for k, data in present.items():
        ts = sorted(data)
        if not ts or max(b - a for a, b in zip([start] + ts, ts + [end])) > 5:
            issues.append("пауза " + k)
    ks = stream.kstats(stream.read(folder, "k6", start, end))
    if set(rates) - set(ks):
        issues.append("отсутствуют сценарии k6")
    if issues:
        raise Incomplete(", ".join(issues))
    return dict(
        max_pod_gap_s=gap,
        observed_seconds={k: len(v) for k, v in present.items()},
        seconds=end - start,
        log_sources=sorted(roster),
        k6=ks,
    )


def raw_support(folder, a, z, grid):
    # Raw per-series positive increments, with reset handling. No extrapolation across missing samples.
    hist = defaultdict(list)
    for r in stream.read(folder, "prom_raw", a, z + 1):
        for labels, value in r["values"]:
            if labels.get("__name__") != COUNTER or labels.get("span_kind") != "SPAN_KIND_SERVER":
                continue
            val = float(value)
            if math.isfinite(val):
                hist[(labels["service_name"], tuple(sorted(labels.items())))].append((r["t"], val))
    support = {}
    for (name, _), values in hist.items():
        values.sort()
        for start, end, phase in grid:
            points = [v for ts, v in values if start < ts <= end]
            if not points:
                continue
            rec = support.setdefault((phase, end, name), [0, 0])
            rec[0] = max(rec[0], len(points))
            rec[1] += sum(y - x if y >= x else y for x, y in zip(points, points[1:]))
    return support


def support_tables(root, folder, phases, period, graph):
    import jaeger_graph as jg
    import dataclasses

    full = []
    for grid in (period, dataclasses.replace(period, width=4 * jg.NS, step=2 * jg.NS)):
        width = grid.width // jg.NS
        raw = {}
        for phase, x, y in phases:
            raw.update(
                raw_support(
                    folder,
                    x,
                    y,
                    [
                        (l // jg.NS, r // jg.NS, q)
                        for l, r, q in grid.windows()
                        if x <= l / jg.NS < y
                    ],
                )
            )
        for l, r, q in grid.windows():
            for service in SERVICES:
                samples, n = raw.get((q, r // jg.NS, service), (0, 0))
                full.append([q, jg.utc(r), width, service, samples, n, n >= 20, n >= 100])
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(
        [
            "phase",
            "end",
            "width",
            "service",
            "max_samples_per_counter",
            "observed_count_delta",
            "p95_n_ge_20",
            "p99_n_ge_100",
        ]
    )
    w.writerows(full)
    save(root / "support.csv", buf.getvalue().encode())


def summarize(base):
    records = []
    groups = defaultdict(list)
    notes = Counter()
    for part in PARTS:
        for marker in sorted((base / part).glob("[0-9][0-9][0-9][0-9]/done.json")):
            d = load(marker)
            root = marker.parent / d["trial"]
            result = load(root / "audit.json")
            job = d["job"]
            notes.update(result["notes"])
            key = (part, job["source"], job["cohort"], job["variant"])
            groups[key].append(result)
            records.append(result)
    if not records:
        return
    stats = []
    for key, rs in sorted(groups.items()):
        stats.append(
            dict(
                zip(["split", "service", "fault", "variant"], key),
                recorded=len(rs),
                signal=sum(x["signal"] for x in rs),
                review=sum(x["status"] == "review" for x in rs),
                target_log_records=sum(x["details"]["incident"]["logs"] for x in rs),
                k6_dropped=sum(x["details"]["incident"]["dropped"] for x in rs),
            )
        )
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=stats[0].keys())
    w.writeheader()
    w.writerows(stats)
    save(base / "by_variant.csv", buf.getvalue().encode())
    plan = load(base / "series.json")["jobs"]
    required = sum(map(len, plan.values()))
    pilot = set(plan) == {"train"} and required == 3
    complete = len(records) == required and (
        (base / "complete.json").exists() or (pilot and (base / "train/dataset.jsonl").is_file())
    )
    review = sum(r["status"] == "review" for r in records)
    report = dict(
        scope="pilot" if pilot else "main" if required == 432 else "lane",
        recorded=len(records),
        expected=required,
        complete=complete,
        review=review,
        signal=sum(x["signal"] for x in records),
        unconfirmed_groups=[g for g in stats if not g["signal"]],
        notes=notes,
        status="incomplete" if not complete else "review" if review else "checks_passed",
    )
    dump(base / "quality.json", report)
    print(
        "Оценка данных",
        report["status"],
        "сигнал",
        report["signal"],
        "из",
        len(records),
        "групп без эффекта",
        len(report["unconfirmed_groups"]),
    )
