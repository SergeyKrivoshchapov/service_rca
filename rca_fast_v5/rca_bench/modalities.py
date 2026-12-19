"""Synchronize deployment logs, directed edges, anomaly tokens and trace projections."""

from collections import Counter
import timing as tm
import gzip, json, re
from pathlib import Path
import numpy as np
import torch
from .data import SERVICES, N, T, Inputs, require, sha, read_csv
from .models.microrank import prepare, epoch

LOG_FIELDS = ["logs.count", "logs.warn", "logs.error", "logs.templates", "logs.novel"]
METRICS = (
    "p50_ms",
    "p95_ms",
    "p99_ms",
    "requests_per_second",
    "error_fraction",
    "cpu_cores",
    "memory_bytes",
)


def load_log(root, phase, start, end, expected_absent):
    base = root / "modalities"
    index = json.loads((base / (phase + ".json")).read_text())
    require(
        (index["version"], index["phase"], index["start"], index["end"]) == (1, phase, start, end),
        f"Неверный интервал логов {base}/{phase}",
    )
    places = index["placements"]
    require(
        set(index["absent"]) == expected_absent
        and set(places) == set(SERVICES) - expected_absent
        and set(places) == set(index["records"]),
        f"Неполный реестр Pod {base}",
    )
    with gzip.open(base / (phase + ".jsonl.gz"), "rt", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    counts = Counter()
    for r in rows:
        s = r["service"]
        require(
            start * 10**9 <= r["time_ns"] < end * 10**9
            and all(places[s][k] == r[k] for k in ("uid", "pod", "container"))
            and re.fullmatch("[0-9a-f]{24}", r["template"]),
            f"Неверная запись {base}",
        )
        counts[s] += 1
    require(
        all(counts[k] == v for k, v in index["records"].items()), f"Различается число логов {base}"
    )
    return rows, index


def log_features(norm, rows, start, n):
    known = {(r["service"], r["template"]) for r in norm}
    x = np.zeros((n, T, len(LOG_FIELDS)), np.float32)
    seen = set()
    events = []
    for r in rows:
        s = r["service"]
        key = (s, r["template"])
        severity = r["severity"]
        warn = severity == "WARN"
        error = severity in {"ERROR", "FATAL", "PANIC", "CRITICAL"}
        novel = key not in known
        t = (r["time_ns"] - start * 10**9) // 10**9
        i = SERVICES.index(s)
        for k in range(max(0, (t - tm.WIDTH) // tm.STEP + 1), min(T, t // tm.STEP + 1)):
            x[i, k] += (1, warn, error, (i, k, key) not in seen, novel)
            seen.add((i, k, key))
        if novel or warn or error:
            events.append([r["time_ns"], s, "L:" + severity + ":" + r["template"]])
    return torch.from_numpy(np.log1p(x)), events


def anomaly_events(d, start):
    events = []
    for k in range(T):
        stamp = (start + tm.WIDTH + tm.STEP * k) * 10**9 - 1
        for f in METRICS:
            a = list(d["node_fields"]).index(f)
            z = d["node_z"][k, :N, a]
            for i in np.where(np.abs(z) >= 3)[0]:
                events.append([stamp, SERVICES[i], "M:" + f + ("+" if z[i] > 0 else "-")])
        fields = list(d["edge_fields"])
        for j in np.flatnonzero(d["edge_seen"][k]):
            caller, callee, operation, kind, *_ = d["edge_keys"][j].tolist()
            for f in ("p95_ms", "error_fraction", "observed_per_second"):
                z = d["edge_z"][k, j, fields.index(f)]
                if not (abs(z) >= 3 and (z > 0 or f == "observed_per_second")):
                    continue
                for s in {caller, callee}.intersection(SERVICES):
                    events.append(
                        [
                            stamp,
                            s,
                            f"T:{caller}>{callee}:{kind}:{operation}:{f}" + ("+" if z > 0 else "-"),
                        ]
                    )
            if kind.startswith("failed") or d["edge_raw"][k, j, fields.index("error_count")] > 0:
                for s in {caller, callee}.intersection(SERVICES):
                    events.append([stamp, s, f"T:{caller}>{callee}:{kind}:{operation}:error"])
    return sorted(events)


def read_meta(base, case, strict, files):
    info = case.info
    split = info["split"]
    require(
        re.fullmatch(r"\d{4}/try-\d+", info["trial"])
        and re.fullmatch(r"reference-\d+", info["reference"]),
        "Некорректный путь опыта",
    )
    root = base / split / info["trial"]
    ref = base / split / info["reference"]
    meta_path = root / "incident.json"
    sp = root / "combined/graph/spans.jsonl.gz"
    if not sp.exists():sp = root / "combined/graph/spans.jsonl"
    if not strict and not meta_path.is_file():
        return root, ref, None, None
    m = json.loads(meta_path.read_text())
    require(
        all(m[k] == info[k] for k in ("source", "cohort", "variant", "reference"))
        and epoch(m["end"]) - epoch(m["start"]) == tm.DURATION
        and epoch(m["baseline_end"]) - epoch(m["baseline_start"]) == tm.BASE,
        f"Не совпадает опыт {root}",
    )
    if strict:
        manifest = json.loads((root.parent / "done.json").read_text())
        require(manifest["trial"] == root.name, "Не тот журнал попытки")
        expected = manifest["sha256"]
        required = [sp, meta_path, root / "kubernetes.jsonl", ref / "kubernetes.jsonl"]
        for folder, phases in ((ref, ["normal"]), (root, ["incident", "recovery"])):
            for phase in phases:
                for ext in (".json", ".jsonl.gz"):
                    required.append(folder / "modalities" / (phase + ext))
        require(
            all(str(p.relative_to(base / split)) in expected for p in required), "Неполный журнал"
        )
        for key, digest in expected.items():
            require(".." not in Path(key).parts and not Path(key).is_absolute(), "Неверный путь")
            path = base / split / key
            label = "series/" + split + "/" + key
            if label not in files:
                files[label] = sha(path)
            require(files[label] == digest, "Повреждён " + str(path))
    elif sp.is_file():
        files["series/" + split + "/" + info["trial"] + "/spans.jsonl"] = sha(sp)
    return root, ref, m, sp if sp.is_file() else None


def timeline(folder):
    labels = {int(r["id"]): r for r in read_csv(folder / "labels.csv")}
    bounds = {}
    with (folder / "dataset.jsonl").open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            label = labels.pop(row["id"])
            key = label["trial"], label["phase"]
            start, end = map(epoch, (row["window_start_utc"], row["window_end_utc"]))
            require(end - start == tm.WIDTH, "Неверная ширина окна")
            bounds.setdefault(key, []).append((start, end))
    require(not labels, "Остались метки без окон")
    result = {}
    for key, pairs in bounds.items():
        pairs.sort()
        require(
            len(pairs) == {"normal": tm.REFS, "incident": 9, "recovery": 3}[key[1]]
            and all(x[0] + tm.STEP == y[0] for x, y in zip(pairs, pairs[1:])),
            "Разрыв временного ряда",
        )
        result[key] = (pairs[0][0], pairs[-1][1])
    return result


def attach(sets, schema, files, args, out, table, save_json):
    tm.series(args.campaign)
    version = args.campaign / "series.json"
    logged = version.exists() and json.loads(version.read_text()).get("version") == "rca-20h-v1"
    if not logged and any(args.campaign.glob("*/*/try-*/modalities/incident.json")):
        raise ValueError("Найдены логи без паспорта мультимодальной серии")
    stats = []

    logstats = []
    checks = []
    labels = []
    refs = {}
    totals = Counter()
    for part, cases in sets.items():
        windows = timeline(args.campaign / part)
        print("Проверка спанов и источников", part, flush=True)
        for c in cases:
            root, ref, m, sp = read_meta(args.campaign, c, logged, files)
            ident = dict(split=part, trial=c.info["trial"])
            s = {}
            if m and m.get("reference") != c.info["reference"]:
                raise ValueError(f"Чужая норма {root}")
            if m:
                for key, lo, hi in [
                    ((ref.name, "normal"), "baseline_start", "baseline_end"),
                    ((c.info["trial"], "incident"), "start", "end"),
                    ((c.info["trial"], "recovery"), "off_confirmed", "capture_end"),
                ]:
                    require(windows[key] == (epoch(m[lo]), epoch(m[hi])), f"Сдвиг времени {key}")
            if sp:
                c.raw.micro, s = prepare(sp, m)
            stats.append(
                dict(
                    **ident,
                    available=bool(sp),
                    **{
                        k: s.get(k, 0)
                        for k in (
                            "reference",
                            "regular",
                            "abnormal",
                            "broken",
                            "outside_or_crossing",
                            "unknown_operation",
                        )
                    },
                )
            )
            with np.load(args.features / c.info["file"], allow_pickle=False) as data:
                fields = data["node_fields"].tolist()
                target = int(c.info["target"])
                pods = data["node_raw"][:, :N, fields.index("pod_count")]
                cpu = data["node_raw"][:, :N, fields.index("cpu_cores")]
                ram = data["node_raw"][:, :N, fields.index("memory_bytes")]
                names = data["names"].tolist()
                red = data["node_raw"][:, :N, :3]
                edge = data["adj"][:, target, :].any(1) | data["adj"][:, :, target].any(1)
                ne = data["normal_adj"]
                zero = np.flatnonzero((pods == 0).all(0)).tolist()
                missing = np.flatnonzero((~np.isfinite(cpu) & ~np.isfinite(ram)).all(0)).tolist()
                checks.append(
                    dict(
                        **ident,
                        service=c.info["source"],
                        fault=c.info["cohort"],
                        signal=c.info["signal"],
                        review=c.info["status"] == "review",
                        reference=c.info["reference"],
                        target_red=int(np.isfinite(red[:, target]).sum()),
                        target_edge_windows=int(edge.sum()),
                        normal_edge=bool(ne[target].any() or ne[:, target].any()),
                        unique_absence_hit=zero == [target],
                        unique_cpu_ram_missing_hit=missing == [target],
                    )
                )
                if not logged:
                    continue
                start, end = epoch(m["start"]), epoch(m["end"])
                if ref not in refs:
                    refs[ref] = load_log(
                        ref, "normal", epoch(m["baseline_start"]), epoch(m["baseline_end"]), set()
                    )
                norm, base = refs[ref]
                incident, idx = load_log(
                    root,
                    "incident",
                    start,
                    end,
                    set(),
                )
                _, rec = load_log(
                    root, "recovery", epoch(m["off_confirmed"]), epoch(m["capture_end"]), set()
                )
                for service in SERVICES:
                    pr = [r for r in idx.get("probes", []) if r["service"] == service]
                    logstats.append(
                        dict(
                            **ident,
                            service=service,
                            probe_attempts=len(pr),
                            probe_ok=sum(200 <= r["code"] < 400 for r in pr),
                            normal=base["records"].get(service),
                            incident=idx["records"].get(service),
                            recovery=rec["records"].get(service),
                        )
                    )
                x, events = log_features(norm, incident, start, len(names))
                descriptor = out / "logs" / c.info["file"]
                descriptor.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    descriptor, x=x.transpose(0, 1).numpy(), fields=np.array(LOG_FIELDS)
                )
                files["logs/" + c.info["file"]] = sha(descriptor)
                old = c.inputs["resources"]
                c.inputs["multimodal"] = Inputs(
                    torch.cat([old.x, x], 2), old.links, old.attr, old.candidates
                )
                events = sorted(events + anomaly_events(data, start))
                c.events = events
                totals.update((part, e[2][0]) for e in events)
                # The input file excludes labels, treatment, physical placement and audit flags.
                path = out / "events" / c.info["file"].replace(".npz", ".json")
                path.parent.mkdir(parents=True, exist_ok=True)
                save_json(
                    path,
                    dict(
                        nodes=names[:N],
                        normal_edges=np.argwhere(ne[:N, :N]).tolist(),
                        events=events,
                    ),
                )
                labels.append(
                    dict(
                        **ident,
                        file=str(path.relative_to(out)),
                        target=target,
                        service=c.info["source"],
                        fault=c.info["cohort"],
                        reference=c.info["reference"],
                    )
                )
    table(out / "trace_quality.csv", stats)
    table(out / "data_audit.csv", checks)
    service_coverage = []
    for service in SERVICES:
        subset = [r for r in checks if r["service"] == service]
        logs = [r for r in logstats if r["service"] == service]
        service_coverage.append(
            dict(
                service=service,
                n=len(subset),
                confirmed=sum(r["signal"] == "True" for r in subset),
                review=sum(r["review"] for r in subset),
                without_target_edges=sum(
                    not (r["target_edge_windows"] or r["normal_edge"]) for r in subset
                ),
                target_red_present=sum(r["target_red"] for r in subset),
                target_red_possible=3 * T * len(subset),
                log_trials=sum(bool(r["incident"]) for r in logs) if logged else None,
                log_records=sum(r["incident"] or 0 for r in logs) if logged else None,
            )
        )
    table(out / "service_coverage.csv", service_coverage)
    if logged:
        table(out / "log_coverage.csv", logstats)
        table(out / "event_labels.csv", labels)
        schema["multimodal"] = dict(
            x=schema["resources"]["x"] + LOG_FIELDS, edge=schema["resources"]["edge"]
        )
    readiness = {part: {k: totals[part, k] for k in "MLT"} for part in sets}
    ready = (
        logged
        and all(readiness["train"].values())
        and all(sum(r["incident"] or 0 for r in logstats if r["split"] == p) > 0 for p in sets)
    )
    micro = all(s["available"] for s in stats)
    report = dict(
        microrank=micro,
        logs=logged,
        events=readiness,
        diagfusion_otel=ready,
        micro_abstentions=sum(not (s["regular"] and s["abnormal"]) for s in stats),
        target_without_edges=sum(
            not (x["normal_edge"] or x["target_edge_windows"]) for x in checks
        ),
    )
    for fault in ("outage", "delay"):
        rows = [x for x in checks if x["split"] == "test" and x["fault"] == fault]
        report["test_" + fault] = dict(
            n=len(rows),
            unique_missing_hits=sum(x["unique_cpu_ram_missing_hit"] for x in rows),
            unique_zero_pod_hits=sum(x["unique_absence_hit"] for x in rows),
        )
    save_json(out / "readiness.json", report)
    print("Готовность", report, flush=True)
    if not micro:
        print("MicroRank пропущен. Для части опытов нет исходных спанов.")
    if not ready:
        print("DiagFusion-OTel пропущен. Нужны события M/L/T в train и логи во всех частях.")
    return report
