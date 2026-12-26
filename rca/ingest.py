import csv
import json
from collections import Counter

import numpy as np

from rca import timing as tm
from rca.data import require, sha
from rca.features import SERVICES, pack
from rca.features.policy import excluded_service
from rca.features.source import stamp, validate


def read(p):
    return json.loads(p.read_bytes())


def windows(path, a, b, width, step):
    groups = {"normal": {}, "incident": {}}
    with path.open() as src:
        for line in src:
            row = json.loads(line)
            group = row["phase"]
            if group not in groups:
                continue
            validate(row, str(path))
            lo = stamp(row["window_start_utc"])
            require(
                stamp(row["window_end_utc"]) == lo + width and lo not in groups[group],
                str(path),
            )
            groups[group][lo] = row
    result = []
    gaps = 0
    for phase, start, seconds in [("normal", a, 120), ("incident", b, 60)]:
        keys = range(start, start + seconds - width + 1, step)
        rows = groups[phase]
        require(rows and set(rows) <= set(keys), f"Сетка {path}")
        gaps += len(keys) - len(rows)
        result.append(
            [rows.get(t, dict(nodes=[], edges=[], messaging=[])) for t in keys]
        )
    return pack(*result), gaps


def extras(root, b, d, coarse):
    names = d["names"].tolist()
    fields = ["async.n", "async.delta", "async.process"]
    x = np.zeros((29, len(names), len(fields)), dtype=np.float32)

    def bins(t):
        return range(max(0, int((t - b - 4) // 2) + 1), min(29, int((t - b) // 2) + 1))

    groups = {}
    with (root / "combined/graph/async_timing.csv").open() as src:
        for row in csv.DictReader(src):
            if excluded_service(row["caller"]) or row["callee"] not in names:
                continue
            start, end = int(row["consume_start_ns"]), int(row["consume_end_ns"])
            for k in bins(end / 1e9):
                groups.setdefault((k, names.index(row["callee"])), []).append(
                    (float(row["start_delta_ms"]), (end - start) / 1e6)
                )
    for (k, i), g in groups.items():
        x[k, i] = [len(g), *np.median(g, axis=0)]
    x = np.log1p(np.maximum(x, 0))

    z = np.zeros((29, len(names), len(coarse["node_fields"])), np.float32)
    for k in range(8, 29):
        for j, s in enumerate(coarse["names"]):
            if s in names:
                z[k, names.index(s)] = np.nan_to_num(
                    coarse["node_z"][(4 + 2 * k - 20) // 5, j], nan=0
                ).clip(-10, 10)
    return np.concatenate([x, z], 2), fields + [
        "coarse." + s for s in coarse["node_fields"]
    ]


def manifest(base, part):
    spec = read(base / "series.json")
    tm.series(base)
    require(tm.DURATION == 60, "Нужна полная v5")
    tm.WIDTH, tm.STEP = 4, 2
    subset = base / part
    jobs = read(subset / "plan.json")["jobs"]
    pairs = Counter((j["source"], j["cohort"]) for j in jobs)
    n = 6 if part == "train" else 3
    require(
        jobs == spec["jobs"][part]
        and len(jobs) == 36 * n
        and all(pairs[s, f] == n for s in SERVICES for f in ("delay", "outage")),
        part,
    )
    for i, job in enumerate(jobs, 1):
        parent = subset / f"{i:04d}"
        marker = parent / "done.json"
        done = read(marker)
        root = parent / done["trial"]
        require(
            root.resolve().parent == parent.resolve()
            and root.name.startswith("try-")
            and done["job"] == job,
            str(marker),
        )
        m = read(root / "incident.json")
        ref = subset / m["reference"]
        require(
            ref.resolve().parent == subset.resolve()
            and ref.name.startswith("reference-")
            and all(m[k] == v for k, v in job.items()),
            str(root),
        )
        a, b = [int(stamp(m[k])) for k in ("baseline_start", "start")]
        require(
            stamp(m["baseline_end"]) == a + 120 <= b and stamp(m["end"]) == b + 60,
            str(root),
        )
        audit = read(root / "audit.json")
        require(
            done["status"] == audit["status"] in ["captured", "review"]
            and not audit["issues"],
            str(root),
        )
        info = dict(
            job,
            split=part,
            trial=str(root.relative_to(subset)),
            reference=ref.name,
            target=SERVICES.index(job["source"]),
            status=audit["status"],
            signal=str(audit["signal"]),
            a=a,
            b=b,
            marker=sha(marker),
        )
        yield root, ref, info, done


def verify(root, ref, done, checked):
    subset = root.parent.parent
    for f in [
        root / x
        for x in (
            "incident.json",
            "audit.json",
            "fine/dataset/snapshots.jsonl",
            "combined/dataset/snapshots.jsonl",
            "combined/graph/spans.jsonl.gz",
            "combined/graph/async_timing.csv",
        )
    ] + [
        p / "modalities" / (phase + ext)
        for p, phase in ((root, "incident"), (ref, "normal"))
        for ext in (".json", ".jsonl.gz")
    ]:
        require(f.resolve().is_relative_to(subset.resolve()), str(f))
        if f not in checked:
            checked[f] = sha(f)
        require(checked[f] == done["sha256"][str(f.relative_to(subset))], f"SHA256 {f}")
