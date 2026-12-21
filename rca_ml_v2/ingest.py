"""Read committed trials only. No Kubernetes access, SQL connection or collector imports."""

import csv, json, tempfile
from pathlib import Path
from collections import Counter
import numpy as np
import torch
import timing as tm
from rca_features.source import validate, stamp
from rca_features import pack, SERVICES
from rca_features.policy import POLICY, excluded_service, check_feature
from rca_bench.data import require, sha, convert, Case
from rca_bench.modalities import load_log, log_features, anomaly_events, LOG_FIELDS
from rca_bench.models.microrank import prepare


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
    # Only use a complete 20s window whose end has already been observed.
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


def build(root, ref, info, folder):
    a, b = info["a"], info["b"]
    d, gaps = windows(root / "fine/dataset/snapshots.jsonl", a, b, 4, 2)
    coarse, g2 = windows(root / "combined/dataset/snapshots.jsonl", a, b, 20, 5)
    normal, _ = load_log(ref, "normal", a, a + 120, set())
    logs, _ = load_log(root, "incident", b, b + 60, set())
    log, tokens = log_features(normal, logs, b, len(d["names"]))
    extra, fields = extras(root, b, d, coarse)
    values = np.concatenate([log.transpose(0, 1).numpy(), extra], 2)
    micro, stats = prepare(
        root / "combined/graph/spans.jsonl.gz", read(root / "incident.json")
    )
    events = sorted(tokens + anomaly_events(d, b))
    arrays = dict(
        **d,
        feature_policy=np.array(POLICY),
        extra=values,
        extra_fields=np.array(LOG_FIELDS + fields),
        events=np.array(json.dumps(events)),
        gaps=np.array([gaps, g2]),
        trace_stats=np.array(json.dumps(stats)),
    )
    arrays.update({"combined_" + k: v for k, v in coarse.items()})
    for i, mat in enumerate(micro):
        if mat is not None:
            for j, item in enumerate(mat):
                arrays[f"micro{i}_{j}"] = np.asarray(item)
    with folder.open("xb") as f:
        np.savez_compressed(f, **arrays)


def loadcase(file, info):
    with np.load(file, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files if not k.startswith("combined_")}
    require("feature_policy" in d and d["feature_policy"].item() == POLICY,
            "Старый кэш: требуется новая подготовка признаков")
    require(not any(excluded_service(s) for s in d["names"]),
            "Служебный узел в кэше")
    require(not any(str(e[2]).lower().startswith("k6/") or
                    excluded_service(e[0]) or excluded_service(e[1]) for e in d["edge_keys"]),
            "Синтетическое ребро в кэше")
    raw, inputs, schema = convert(d)
    mats = []
    for i in range(2):
        k = f"micro{i}_"
        mats.append(
            (
                list(map(tuple, d[k + "0"].tolist())),
                *[d[k + str(j)] for j in range(1, 8)],
            )
            if k + "0" in d
            else None
        )
    raw.micro = tuple(mats)
    x = inputs["extended"]
    x.x = torch.cat([x.x, torch.from_numpy(d["extra"]).transpose(0, 1)], 2)
    require(torch.isfinite(x.x).all(), str(file))
    schema["extended"]["x"] += d["extra_fields"].tolist()
    for profile in schema.values():
        for name in profile["x"] + list(profile["edge"]):
            check_feature(name)
    c = Case(info, raw, inputs)
    c.events = json.loads(d["events"].item())
    require(all(s in SERVICES and "k6/" not in event.lower() and
                "rca-load" not in event.lower() for _, s, event in c.events),
            "Синтетическое событие в кэше")
    cov = dict(
        **info,
        gaps4=int(d["gaps"][0]),
        gaps20=int(d["gaps"][1]),
        events=len(c.events),
        micro_ok=all(m is not None for m in mats),
        nodes=len(d["names"]),
        edges=len(d["edge_keys"]),
        red_fraction=float(np.isfinite(d["node_raw"][:, :18, :3]).mean()),
    )
    return c, schema, cov


def dataset(base, parts, cache, old=()):
    checked = {}
    sets = {}
    schema = None
    coverage = []
    records = list(old)
    for part in parts:
        sets[part] = []
        for n, (root, ref, info, done) in enumerate(list(manifest(base, part)), 1):
            verify(root, ref, done, checked)
            p = cache / (info["marker"] + ".npz")
            digest = p.with_suffix(".sha256")
            if not p.exists() or not digest.exists() or sha(p) != digest.read_text():
                with tempfile.TemporaryDirectory(dir=cache) as tmpdir:
                    tmp = Path(tmpdir) / "features"
                    build(root, ref, info, tmp)
                    check = Path(tmpdir) / "checksum"
                    check.write_text(sha(tmp))
                    tmp.replace(p)
                    check.replace(digest)
            c, s, cov = loadcase(p, info)
            if schema is None:
                schema = s
            require(schema == s, f"Схема {p}")
            for prev in records:
                require(
                    info["b"] + 60 <= prev["b"] or prev["b"] + 60 <= info["b"],
                    "Пересекающиеся инциденты",
                )
                if info["split"] != prev["split"]:
                    require(
                        info["a"] >= prev["b"] + 60 or prev["a"] >= info["b"] + 60,
                        "Пересечение выборок",
                    )
            records.append(info)
            sets[part].append(c)
            coverage.append(cov)
            if n == 1 or n % 12 == 0:
                print(part, n, flush=True)
    return sets, schema, coverage, records
