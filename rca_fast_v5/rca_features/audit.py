"""Counts over original rows, with separate denominators for sparse telemetry."""

import csv
from collections import Counter, defaultdict
from .schema import (
    FIELDS,
    SERVICES,
    KINDS,
    EDGE_TYPES,
    MSG_TYPES,
    EDGE_KEY,
    MSG_KEY,
    RED,
    classify,
    spans,
    identity,
)


def save(path, rows):
    rows = iter(rows)
    with path.open("w", newline="", encoding="utf-8") as f:
        first = next(rows, None)
        if first is None:
            return
        writer = csv.DictWriter(f, fieldnames=list(first))
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(rows)


def pct(n, d):
    return round(100 * n / d, 3) if d else ""


class Stat:
    def __init__(self):
        self.counts = Counter()
        self.lo = self.hi = None

    def add(self, status, value):
        self.counts[status] += 1
        if status == "valid":
            value = float(value)
            self.lo = value if self.lo is None else min(self.lo, value)
            self.hi = value if self.hi is None else max(self.hi, value)
            if value == 0:
                self.counts["zero"] += 1

    def row(self):
        c = self.counts
        eligible = sum(c[k] for k in ("valid", "absent", "null", "invalid"))
        total = eligible + c["na"]
        return dict(
            total=total,
            applicable=eligible,
            valid=c["valid"],
            filled_pct=pct(c["valid"], total),
            applicable_pct=pct(c["valid"], eligible),
            zero=c["zero"],
            null=c["null"],
            absent=c["absent"],
            invalid=c["invalid"],
            not_applicable=c["na"],
            minimum=self.lo,
            maximum=self.hi,
            constant=self.lo == self.hi if self.lo is not None else "",
        )


class Audit:
    def __init__(self):
        self.stats = defaultdict(Stat)
        self.windows = Counter()
        self.presence = Counter()
        self.categories = defaultdict(Counter)
        self.extra = Counter()
        self.invalid = Counter()
        self.targets = []
        self.edges = Counter()
        self.op_stats = defaultdict(Stat)

    def record(self, split, phase, group, kind, service, obj, keys):
        for k in obj.keys() - set(keys) - set(FIELDS[group]):
            self.extra[group, k] += 1
        if group in ("edge", "messaging"):
            for k in keys:
                value = obj.get(k)
                cat = self.categories[split, phase, group, kind, k]
                cat[
                    "absent"
                    if k not in obj
                    else "null"
                    if value is None
                    else "blank"
                    if not str(value).strip()
                    else "filled"
                ] += 1
        for key in FIELDS[group]:
            status = classify(obj, key)
            if status == "invalid":
                self.invalid[group, key] += 1
            by = (split, phase, group, kind)
            self.stats[by + ("*", key)].add(status, obj.get(key))
            if service:
                self.stats[by + (service, key)].add(status, obj.get(key))

    def observe(self, split, phase, row):
        self.windows[split, phase] += 1
        present = set()
        for key in row.keys() - {
            "id",
            "window_start_utc",
            "window_end_utc",
            "nodes",
            "edges",
            "messaging",
        }:
            self.extra["window", key] += 1
        nodes = {n["service"]: n for n in row["nodes"]}
        for service in nodes.keys() | set(SERVICES):
            n = nodes.get(service, {})
            kind = "candidate" if service in SERVICES else "context"
            self.record(split, phase, "node", kind, service, n, ("service", "trace_activity"))
            if n:
                present.add(("node", kind, service))
            for k, s in spans(n).items():
                if k not in KINDS:
                    self.extra["trace.kind", k] += 1
                present.add(("trace", k, service))
                self.record(split, phase, "trace", k, service, s, ())
        for e in row["edges"]:
            k = e["kind"]
            if k not in EDGE_TYPES:
                self.extra["edge.kind", k] += 1
            self.record(split, phase, "edge", k, "", e, EDGE_KEY)
            key = (split, phase, *identity(e, EDGE_KEY))
            self.edges[key] += 1
            for field in FIELDS["edge"]:
                self.op_stats[key, field].add(classify(e, field), e.get(field))
            present.add(("incoming", k, e["callee"]))
            present.add(("outgoing", k, e["caller"]))
            present.add(("edge", k, "*"))
        for e in row["messaging"]:
            k, s = e["kind"], e["service"]
            if k not in MSG_TYPES:
                self.extra["messaging.kind", k] += 1
            self.record(split, phase, "messaging", k, s, e, MSG_KEY)
            present.add(("messaging", k, s))
        for key in present:
            self.presence[(split, phase, *key)] += 1

    def target(self, meta, normal, incident):
        result = dict(meta)
        for tag, rows in (("normal", normal), ("incident", incident)):
            s = meta["source"]
            nodes = [next((n for n in r["nodes"] if n["service"] == s), {}) for r in rows]
            inc = [any(e["callee"] == s for e in r["edges"]) for r in rows]
            out = [any(e["caller"] == s for e in r["edges"]) for r in rows]
            result.update(
                {
                    tag + "_" + k: v
                    for k, v in dict(
                        windows=len(rows),
                        node=sum(bool(n) for n in nodes),
                        red=sum(all(classify(n, k) == "valid" for k in RED) for n in nodes),
                        resources=sum(
                            all(classify(n, k) == "valid" for k in ("cpu_cores", "memory_bytes"))
                            for n in nodes
                        ),
                        no_pod=sum(n.get("pod_count") == 0 for n in nodes),
                        trace=sum(bool(spans(n)) for n in nodes),
                        incoming=sum(inc),
                        outgoing=sum(out),
                        any_edge=sum(a or b for a, b in zip(inc, out)),
                        messaging=sum(any(m["service"] == s for m in r["messaging"]) for r in rows),
                    ).items()
                }
            )
        self.targets.append(result)

    def reports(self, out):
        # Even a completely unobserved type gets a row with an empty denominator.
        for sp, ph in self.windows:
            for g, kinds in (("edge", EDGE_TYPES), ("messaging", MSG_TYPES), ("trace", KINDS)):
                for kind in kinds:
                    for key in FIELDS[g]:
                        self.stats[sp, ph, g, kind, "*", key]
                    if g == "edge":
                        self.presence[(sp, ph, "edge", kind, "*")] += 0
                    for service in SERVICES:
                        for name in ("incoming", "outgoing") if g == "edge" else (g,):
                            self.presence[(sp, ph, name, kind, service)] += 0
            for service in SERVICES:
                self.presence[sp, ph, "node", "candidate", service] += 0
        data = [
            dict(split=s, phase=p, group=g, kind=k, service=n, feature=f, **v.row())
            for (s, p, g, k, n, f), v in sorted(self.stats.items())
        ]
        save(out / "coverage.csv", (d for d in data if d["service"] == "*"))
        save(out / "by_service.csv", (d for d in data if d["service"] != "*"))
        save(
            out / "presence.csv",
            (
                dict(
                    split=s,
                    phase=p,
                    group=g,
                    kind=k,
                    service=n,
                    windows=self.windows[s, p],
                    seen=w,
                    seen_pct=pct(w, self.windows[s, p]),
                )
                for (s, p, g, k, n), w in sorted(self.presence.items())
            ),
        )
        save(
            out / "operations.csv",
            (
                dict(
                    split=s,
                    phase=p,
                    **dict(zip(EDGE_KEY, key)),
                    windows=self.windows[s, p],
                    seen=w,
                    seen_pct=pct(w, self.windows[s, p]),
                )
                for (s, p, *key), w in sorted(self.edges.items())
            ),
        )
        save(
            out / "by_operation.csv",
            (
                dict(split=s, phase=p, **dict(zip(EDGE_KEY, key)), feature=field, **stat.row())
                for ((s, p, *key), field), stat in sorted(self.op_stats.items())
            ),
        )
        save(
            out / "categories.csv",
            (
                dict(
                    split=s,
                    phase=p,
                    group=g,
                    kind=k,
                    field=f,
                    total=sum(v.values()),
                    filled=v["filled"],
                    blank=v["blank"],
                    null=v["null"],
                    absent=v["absent"],
                )
                for (s, p, g, k, f), v in sorted(self.categories.items())
            ),
        )
        save(out / "targets.csv", self.targets)
        print("Заполненность у 18 кандидатов во время инцидентов, % всех ячеек")
        print(f"{'Признак':24} {'train':>10} {'validation':>11} {'test':>10}")
        for f in FIELDS["node"]:
            vals = [
                self.stats[s, "incident", "node", "candidate", "*", f].row()["filled_pct"]
                for s in ("train", "validation", "test")
            ]
            print(f"{f:24} {vals[0]:10.2f} {vals[1]:11.2f} {vals[2]:10.2f}")
        print("Окна с рёбрами каждого типа среди всех окон инцидентов, %")
        for kind in EDGE_TYPES:
            vals = [
                pct(self.presence[s, "incident", "edge", kind, "*"], self.windows[s, "incident"])
                for s in ("train", "validation", "test")
            ]
            print(f"{kind:24} {vals[0]:10.2f} {vals[1]:11.2f} {vals[2]:10.2f}")
        bad = Counter(
            r["source"]
            for r in self.targets
            if not r["normal_any_edge"] and not r["incident_any_edge"]
        )
        print("Без рёбер цели в обоих интервалах по всем окнам", dict(bad))
        return dict(
            windows={f"{s}/{p}": n for (s, p), n in self.windows.items()},
            trials=len(self.targets),
            review=sum(t["status"] == "review" for t in self.targets),
            invalid={f"{g}.{k}": v for (g, k), v in self.invalid.items()},
            unknown={f"{g}.{k}": v for (g, k), v in self.extra.items()},
        )
