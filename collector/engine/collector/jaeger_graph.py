import argparse
from bisect import bisect_right
from dataclasses import replace
from http.client import HTTPException, IncompleteRead
import delivery
import csv
import json
import math
import shutil
import statistics
import subprocess
import sys
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import build_opener, ProxyHandler

NS = 1_000_000_000
KINDS = {
    "1": "INTERNAL",
    "2": "SERVER",
    "3": "CLIENT",
    "4": "PRODUCER",
    "5": "CONSUMER",
}
DEFAULT_URL = "http://localhost:16686/jaeger/ui/api/v3"


def utc(ns):
    seconds, nanos = divmod(ns, NS)
    stamp = datetime.fromtimestamp(seconds, timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
    return f"{stamp}.{nanos:09d}Z"


def timestamp(value):
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        raise ValueError(f"Укажите время с часовым поясом: {value}")
    return round(dt.timestamp() * 1_000_000) * 1000


@dataclass(frozen=True, slots=True)
class Span:
    trace_id: str
    span_id: str
    parent: str
    service: str
    kind: str
    operation: str
    start_ns: int
    end_ns: int
    status: str
    links: tuple
    system: str
    topic: str
    group: str
    peer: str
    message_action: str
    message_id: str = ""
    partition: str = ""
    offset: str = ""
    batch_size: int = 1
    link_ids: tuple = ()
    instance: str = ""
    pod_uid: str = ""
    pod_name: str = ""
    host: str = ""

    @property
    def key(self):
        return self.trace_id, self.span_id

    @property
    def parent_key(self):
        return self.trace_id, self.parent

    @property
    def duration(self):
        return (self.end_ns - self.start_ns) / 1_000_000


def attributes(obj):
    return {
        entry["key"]: str(
            entry["value"].get("stringValue", entry["value"].get("intValue", ""))
        )
        for entry in obj.get("attributes", [])
    }


def decode_span(raw, service, resource=None):
    resource = resource or {}
    attrs = attributes(raw)
    kind = str(raw.get("kind", "")).upper().removeprefix("SPAN_KIND_")
    code = (
        str(raw.get("status", {}).get("code", 0)).upper().removeprefix("STATUS_CODE_")
    )
    status = {"0": "UNSET", "1": "OK", "2": "ERROR"}.get(code, code)
    links = tuple(
        sorted(
            {
                (link["traceId"], link["spanId"])
                for link in raw.get("links", [])
                if link.get("traceId") and link.get("spanId")
            }
        )
    )
    link_ids = []
    for link in raw.get("links", []):
        values = delivery.identifiers(attributes(link))
        if any(values) and link.get("traceId") and link.get("spanId"):
            link_ids.append((link["traceId"], link["spanId"], *values))
    batch = delivery.number(
        attrs, "messaging.batch.message_count", "messaging.batch.message.count"
    )
    return Span(
        raw["traceId"],
        raw["spanId"],
        raw.get("parentSpanId", ""),
        service,
        KINDS.get(kind, kind),
        raw.get("name", ""),
        int(raw["startTimeUnixNano"]),
        int(raw["endTimeUnixNano"]),
        status,
        links,
        attrs.get("messaging.system", ""),
        attrs.get("messaging.destination.name")
        or attrs.get("messaging.destination", ""),
        attrs.get("messaging.consumer.group.name")
        or attrs.get("messaging.kafka.consumer.group", ""),
        attrs.get("peer.service") or attrs.get("server.address", ""),
        attrs.get("messaging.operation.type") or attrs.get("messaging.operation", ""),
        *delivery.identifiers(attrs),
        int(batch or 1),
        tuple(sorted(set(link_ids))),
        resource.get("service.instance.id", ""),
        resource.get("k8s.pod.uid", ""),
        resource.get("k8s.pod.name", ""),
        resource.get("k8s.node.name", resource.get("host.name", "")),
    )


def documents(text):
    decoder = json.JSONDecoder()
    pos = 0
    while pos < len(text):
        if text[pos].isspace():
            pos += 1
            continue
        item, pos = decoder.raw_decode(text, pos)
        yield from item if isinstance(item, list) else [item]


def parse(text):
    for item in documents(text):
        if item.get("error"):
            raise ValueError(f"Ошибка Jaeger: {item['error']}")
        if "trace_id" in item:
            item["links"] = tuple(tuple(x) for x in item["links"])
            item["link_ids"] = tuple(tuple(x) for x in item.get("link_ids", []))
            yield Span(**item)
            continue
        result = item.get("result", item)
        for group in result.get("resourceSpans", []):
            resource = attributes(group.get("resource", {}))
            service = resource.get("service.name")
            if not service:
                raise ValueError("Нет service.name в resource.attributes")
            for scope in group.get("scopeSpans", []):
                for raw in scope.get("spans", []):
                    yield decode_span(raw, service, resource)


def merge(spans, incoming, stats):
    for span in incoming:
        if (
            not span.span_id
            or not span.trace_id
            or span.start_ns <= 0
            or span.end_ns < span.start_ns
        ):
            raise ValueError(f"Некорректный ID или время спана {span.key}")
        prior = spans.get(span.key)
        if prior is None:
            spans[span.key] = span
        elif prior == span:
            stats["duplicates"] += 1
        else:
            raise ValueError(
                f"Противоречащие записи спана {span.key}. Проверьте источник."
            )


def download(args, begin, end, spans, stats, warnings):
    http = build_opener(ProxyHandler({}))

    split_marker = {"rca_split_incomplete_response": 1}

    def network(path, allow_split=False, **params):
        url = args.url.rstrip("/") + "/" + path
        if params:
            url += "?" + urlencode(params)
        for attempt in range(3):
            try:
                with http.open(url, timeout=45) as response:
                    body = response.read().decode()

                    if not body.strip():
                        raise IncompleteRead(b"")
                    if path == "traces":
                        for item in documents(body):
                            if item.get("error"):
                                raise ValueError(f"Ошибка Jaeger: {item['error']}")
                    else:
                        json.loads(body)
                    return body
            except (
                HTTPError,
                URLError,
                TimeoutError,
                ConnectionError,
                HTTPException,
                UnicodeDecodeError,
                json.JSONDecodeError,
            ) as error:
                if (
                    isinstance(error, HTTPError)
                    and error.code < 500
                    and error.code != 429
                ):
                    with error:
                        try:
                            body = error.read(4096).decode(errors="replace")
                        except HTTPException as exc:
                            raise ValueError(
                                f"Jaeger HTTP {error.code}, оборван ответ: {url}"
                            ) from exc
                    if path == "traces" and error.code == 404:
                        try:
                            detail = json.loads(body)["error"]
                        except (ValueError, KeyError, TypeError):
                            detail = None
                        if (
                            isinstance(detail, dict)
                            and detail.get("httpCode") == 404
                            and detail.get("message") == "No traces found"
                        ):
                            return None
                    raise ValueError(f"{url} HTTP {error.code}: {body}") from error
                if isinstance(error, HTTPError):
                    error.close()
                info = f"{params.get('query.serviceName', path)} {params.get('query.startTimeMin', '')}"
                if attempt == 2:
                    if allow_split and isinstance(
                        error,
                        (
                            IncompleteRead,
                            UnicodeDecodeError,
                            json.JSONDecodeError,
                            ConnectionResetError,
                        ),
                    ):
                        print(
                            f"Jaeger: {info}, делю интервал пополам",
                            file=sys.stderr,
                            flush=True,
                        )

                        return split_marker
                    raise ValueError(
                        f"Jaeger: {info}, после 3 попыток {error}. "
                        "Проверьте проброс 16686 и повторите resume."
                    ) from error
                stats["network_retries"] += 1
                print(
                    f"Jaeger: {info}, {type(error).__name__}, повтор {attempt + 2}/3",
                    file=sys.stderr,
                    flush=True,
                )
                time.sleep(2**attempt)

    def get(path, allow_split=False, **params):
        cache = getattr(args, "cache", None)

        def request():
            return network(path, allow_split=allow_split, **params)

        body = cache.request(path, params, request) if cache else request()
        if body is None:
            stats["empty_queries"] += 1
            return "{}"
        return body

    def fetch(service, left, right):
        text = get(
            "traces",
            allow_split=right - left > NS,
            **{
                "query.serviceName": service,
                "query.startTimeMin": utc(left),
                "query.startTimeMax": utc(right),
                "query.searchDepth": args.depth,
                "query.rawTraces": "true",
            },
        )
        stats["api_queries"] += 1
        if text == split_marker:
            if right - left <= NS:
                raise ValueError("Некорректная запись о делении интервала в кэше")
            stats["transport_splits"] += 1
            middle = (left + right) // 2
            fetch(service, left, middle)
            fetch(service, middle, right)
            return
        batch = list(parse(text))
        count = len({s.trace_id for s in batch})
        merge(spans, batch, stats)

        if count >= args.depth:
            if right - left <= NS:
                stats["saturated_intervals"] += 1
                warnings.add(f"Лимит поиска достигнут даже за секунду: {service}")
            else:
                middle = (left + right) // 2
                fetch(service, left, middle)
                fetch(service, middle, right)

    if getattr(args, "stream", False):
        seen = set()
        for left in range(begin, end, 60 * NS):
            right = min(left + 60 * NS, end)
            response = args.cache.request(
                "services", {"from": utc(left)}, lambda: network("services")
            )
            names = sorted(set(json.loads(response)["services"]))
            seen.update(names)
            for name in names:
                fetch(name, left, right)
        return sorted(seen)
    services = sorted(set(json.loads(get("services"))["services"]))
    for index, name in enumerate(services, 1):
        print(f"[{index}/{len(services)}] {name}", flush=True)
        for left in range(begin, end, 60 * NS):
            fetch(name, left, min(left + 60 * NS, end))
    return services


@dataclass(frozen=True)
class Period:
    begin: int
    onset: int
    end: int
    width: int
    step: int
    fault_end: int | None = None

    normal_end: int | None = None
    recovered: int | None = None
    segmented: bool = False

    @property
    def normal_stop(self):
        return self.normal_end if self.normal_end is not None else self.onset

    def segments(self):
        if not self.segmented:
            yield self.begin, self.end, None
            return
        yield self.begin, self.normal_stop, "normal"
        yield self.onset, self.fault_end, "incident"
        yield self.recovered, self.end, "recovery"

    def windows(self):
        if self.segmented:
            for start, end, phase in self.segments():
                for stop in range(start + self.width, end + 1, self.step):
                    yield stop - self.width, stop, phase
            return
        for stop in range(self.begin + self.width, self.end + 1, self.step):
            left = stop - self.width
            phase = (
                "normal"
                if stop <= self.normal_stop
                else "incident"
                if left >= self.onset
                else "mixed"
            )
            if self.fault_end is not None and stop > self.fault_end:
                phase = (
                    "recovery"
                    if left >= (self.recovered or self.fault_end)
                    else "mixed"
                )
            yield left, stop, phase


def read_run(folder):
    meta = json.loads((folder / "incident.json").read_text(encoding="utf-8"))
    period = Period(
        timestamp(meta["baseline_start"]),
        timestamp(meta["start"]),
        timestamp(meta.get("capture_end", meta["end"])),
        int(meta["window_seconds"]) * NS,
        int(meta.get("step_seconds", 60)) * NS,
        timestamp(meta["end"]),
        timestamp(meta.get("baseline_end", meta.get("on_requested", meta["start"]))),
        timestamp(meta.get("off_confirmed", meta["end"])),
        meta.get("segmented", False),
    )
    if (
        not period.begin
        < period.normal_stop
        <= period.onset
        <= period.fault_end
        <= period.recovered
        <= period.end
    ):
        raise ValueError("Пересечение фаз запуска")
    if (
        not (period.begin < period.onset <= period.fault_end <= period.end)
        or (period.onset == period.fault_end and meta.get("mode") != "normal")
        or min(period.width, period.step) <= 0
    ):
        raise ValueError("Некорректные границы запуска или шаг")
    with (folder / "metrics.csv").open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    keys = {(timestamp(r["window_end_utc"]), r["service"]) for r in rows}
    if not keys or len(keys) != len(rows):
        raise ValueError("Пустые метрики или повтор пары (время, сервис)")
    if {t for t, _ in keys} != {stop for _, stop, _ in period.windows()}:
        raise ValueError("Сетка времени в metrics.csv расходится с incident.json")
    return period, {name for _, name in keys}


def producer_refs(consumer, spans, stats):

    refs = {}
    seen = set()
    current = consumer
    while current and current.key not in seen:
        seen.add(current.key)
        for key in current.links:
            target = spans.get(key)
            if target and target.kind == "PRODUCER":
                refs[key] = "link"
            elif not target:
                stats["unresolved_links"] += 1
        parent = spans.get(current.parent_key)
        if not parent:
            break
        if parent.kind == "PRODUCER":
            refs[parent.key] = "parent"
            break
        if parent.service != consumer.service or parent.kind not in (
            "INTERNAL",
            "CONSUMER",
        ):
            break
        current = parent
    return refs


def connect(spans, stats, context=None, matcher=None):
    context = spans if context is None else context
    matcher = matcher or delivery.Matcher(context)
    servers = defaultdict(list)
    for span in spans.values():
        if span.kind == "SERVER" and span.parent:
            servers[span.parent_key].append(span)
    for span in spans.values():
        if span.kind == "CLIENT":
            children = [s for s in servers[span.key] if s.service != span.service]
            if len(children) != 1:
                stats["ambiguous_clients" if children else "unmatched_clients"] += 1
                continue
            stats["matched_clients"] += 1
            server = children[0]
            yield "sync", span, server, "parent", "", ""
        elif span.kind == "CONSUMER":
            refs = producer_refs(span, context, stats)
            matches = matcher.match(span, refs)
            for producer, level, evidence in matches:
                yield (
                    "async",
                    producer,
                    span,
                    evidence,
                    producer.system or span.system,
                    producer.topic or span.topic,
                )
            stats["matched_consumers" if matches else "unmatched_consumers"] += 1


INFRA = {"astronomy-db", "valkey-cart"}


def client_dependencies(selected, context, unmatched):

    server_parents = {
        s.parent_key for s in context.values() if s.kind == "SERVER" and s.parent
    }
    return [
        selected[k]
        for k in sorted(unmatched)
        if k not in server_parents
        and selected[k].peer in INFRA
        and selected[k].peer != selected[k].service
    ]


def write_csv(folder, name, columns, rows):
    with (folder / name).open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(columns.split())
        writer.writerows(rows)


def failed_calls(selected, context, unmatched, events, period):

    from protocol import SERVICES

    parents = {
        s.parent_key for s in context.values() if s.kind == "SERVER" and s.parent
    }
    mapping = defaultdict(set)
    for k, c, d, *rest in events:
        if (
            k == "sync"
            and c.start_ns >= period.begin
            and d.start_ns >= period.begin
            and max(c.end_ns, d.end_ns) <= period.normal_stop
        ):
            mapping[c.service, c.operation].add(d.service)
    for key in sorted(unmatched):
        c = selected[key]
        if key in parents or c.status != "ERROR" or c.peer in INFRA:
            continue
        host = c.peer.lower().split(":")[0].rstrip(".")
        if host.endswith(".otel-demo.svc.cluster.local"):
            host = host.split(".")[0]
        if host in SERVICES and host != c.service:
            yield c, host, "peer"
        elif not c.peer and len(mapping[c.service, c.operation]) == 1:
            dst = next(iter(mapping[c.service, c.operation]))
            if dst in SERVICES:
                yield c, dst, "normal_unique"


def aggregate(folder, period, events, messaging, dependencies=(), failed=()):

    timeline = []
    observed = {}
    calls = defaultdict(list)
    for kind, src, dst, evidence, system, topic in events:
        measure = src if kind == "sync" else dst
        operation = dst.operation
        edge = (src.service, dst.service, operation, kind, system, topic, dst.group)
        calls[edge].append((measure, src, dst))
        if (
            src.start_ns >= period.begin
            and dst.start_ns >= period.begin
            and max(src.end_ns, dst.end_ns) <= period.normal_stop
        ):
            observed.setdefault(edge, set()).add(measure.key)
        timeline.append(
            (
                kind,
                src.service,
                dst.service,
                operation,
                evidence,
                system,
                topic,
                src.trace_id,
                src.span_id,
                dst.trace_id,
                dst.span_id,
                utc(measure.end_ns),
            )
        )
    for src in dependencies:
        edge = (src.service, src.peer, src.operation, "client_only", "", "", "")
        calls[edge].append((src, src, None))
        if src.start_ns >= period.begin and src.end_ns <= period.normal_stop:
            observed.setdefault(edge, set()).add(src.key)
        timeline.append(
            (
                "client_only",
                src.service,
                src.peer,
                src.operation,
                "peer",
                "",
                "",
                src.trace_id,
                src.span_id,
                "",
                "",
                utc(src.end_ns),
            )
        )
    for src, dst, why in failed:
        edge = (src.service, dst, src.operation, "failed_" + why, "", "", "")
        calls[edge].append((src, src, None))
        timeline.append(
            (
                edge[3],
                src.service,
                dst,
                src.operation,
                why,
                "",
                "",
                src.trace_id,
                src.span_id,
                "",
                "",
                utc(src.end_ns),
            )
        )
    write_csv(
        folder,
        "relations.csv",
        "kind caller callee operation evidence system topic from_trace from_span to_trace to_span measured_end_utc",
        sorted(timeline),
    )
    write_csv(
        folder,
        "topology.csv",
        "caller callee operation observed_calls kind system topic consumer_group",
        ((*edge[:3], len(ids), *edge[3:]) for edge, ids in sorted(observed.items())),
    )
    windows = list(period.windows())

    def rows(groups, paired=False):
        for key, group in sorted(groups.items()):
            unique = (
                {s.key: s for s, _, _ in group} if paired else {s.key: s for s in group}
            )
            if paired:
                partners = {s.key: dst for s, _, dst in group}
            ordered = sorted(unique.values(), key=lambda s: s.end_ns)
            stamps = [s.end_ns for s in ordered]
            for left, stop, phase in windows:
                batch = ordered[bisect_right(stamps, left) : bisect_right(stamps, stop)]
                if not batch:
                    continue
                durations = sorted(s.duration for s in batch)
                n = len(batch)
                p95 = durations[math.ceil(0.95 * n) - 1]
                errors = sum(s.status == "ERROR" for s in batch)
                result = (
                    utc(stop),
                    *key,
                    phase,
                    n,
                    p95,
                    n * NS / period.width,
                    errors / n,
                    statistics.fmean(durations),
                    statistics.median(durations),
                    errors,
                    durations[math.ceil(0.99 * n) - 1],
                )
                if paired:
                    server = (
                        [partners[s.key] for s in batch] if key[3] == "sync" else []
                    )
                    server_ms = sorted(s.duration for s in server)
                    result += (
                        server_ms[math.ceil(0.95 * n) - 1] if server else None,
                        sum(s.status == "ERROR" for s in server) / n
                        if server
                        else None,
                    )
                yield result

    suffix = " phase observed_spans p95_ms observed_per_second error_fraction mean_ms median_ms error_count p99_ms"
    write_csv(
        folder,
        "edges.csv",
        "window_end_utc caller callee operation kind system topic consumer_group"
        + suffix
        + " server_p95_ms server_error_fraction",
        rows(calls, True),
    )
    write_csv(
        folder,
        "messaging.csv",
        "window_end_utc service kind system topic consumer_group operation action"
        + suffix,
        rows(messaging),
    )
    return observed


def save_topics(folder, period, messaging):

    counts = Counter()
    for (service, kind, system, topic, group, _, _), group_spans in messaging.items():
        if not topic:
            continue
        for span in group_spans:
            if span.start_ns >= period.begin and span.end_ns <= period.normal_stop:
                counts[service, kind, system, topic, group] += 1
    write_csv(
        folder,
        "topics.csv",
        "service kind system topic consumer_group observed_spans",
        ((*key, count) for key, count in sorted(counts.items())),
    )
    return counts


def render(folder, observed, nodes, warnings):
    pairs = Counter()
    for (caller, callee, _, kind, _, topic, _), ids in observed.items():
        pairs[caller, callee, kind, topic] += len(ids)
    dot = folder / "graph.dot"

    def quote(value):
        return json.dumps(value, ensure_ascii=False)

    with dot.open("w", encoding="utf-8") as f:
        print("digraph calls { rankdir=LR; node [shape=box,style=rounded];", file=f)
        for name in sorted(nodes):
            print(quote(name) + ";", file=f)
        for (src, dst, kind, topic), count in sorted(pairs.items()):
            style = {"async": "dashed", "client_only": "dotted"}.get(kind, "solid")
            label = f"{kind} {topic} {count}".strip()
            print(
                f"{quote(src)} -> {quote(dst)} [style={style},label={quote(label)}];",
                file=f,
            )
        print("}", file=f)
    if pairs and not shutil.which("dot"):
        warnings.add("Для graph.svg установите Graphviz. graph.dot сохранён.")
    if shutil.which("dot") and pairs:
        try:
            subprocess.run(
                ["dot", "-Tsvg", str(dot), "-o", str(folder / "graph.svg")],
                timeout=60,
                check=True,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            warnings.add(f"Нет SVG: {exc}")
    return len({key[:2] for key in pairs})


def run(args):
    stats = Counter()
    warnings = set()
    candidates = set()
    period = None
    if args.run:
        period, candidates = read_run(args.run)
    target = args.out or (args.run or Path(".")) / datetime.now().strftime(
        "graph-%Y%m%d-%H%M%S-%f"
    )
    if target.exists():
        raise ValueError(f"{target} уже существует. Выберите новый --out.")
    spans = {}
    if args.file:
        source = {"file": str(args.file)}
        if args.file.suffix == ".jsonl":
            with args.file.open(encoding="utf-8-sig") as file:
                for line in file:
                    merge(spans, parse(line), stats)
        else:
            merge(spans, parse(args.file.read_text(encoding="utf-8-sig")), stats)
    else:
        if not period:
            end = time.time_ns() - args.lag * NS
            period = Period(end - args.minutes * 60 * NS, end, end, 60 * NS, 60 * NS)
        source = {"url": args.url, "depth": args.depth}
        names = set()
        ranges = [(period.begin - 60 * NS, period.end)]
        if period.segmented:
            ranges = [
                (period.begin - 60 * NS, period.normal_stop),
                (period.onset - 60 * NS, period.end),
            ]
        for a, b in ranges:
            names.update(download(args, a, b, spans, stats, warnings))
        source["services"] = sorted(names)
    if not spans:
        raise ValueError(
            "Нет спанов. Проверьте период хранения Jaeger и result.resourceSpans[].scopeSpans[].spans."
        )
    if not period:
        begin = min(s.start_ns for s in spans.values())
        end = max(max(s.end_ns for s in spans.values()), begin + 1)
        if end - begin > 86400 * NS:
            raise ValueError(
                "Для файла длиннее суток укажите --run с нужным интервалом."
            )

        width = min(end - begin, 60 * NS)
        begin = end - math.ceil((end - begin) / width) * width
        period = Period(begin, end, end, width, width)
    if not args.run:
        warnings.add(
            "Режим обзора: весь интервал принят за штатный. Для эксперимента укажите --run."
        )
    selected = {
        k: s
        for k, s in spans.items()
        if period.begin < s.end_ns <= period.end
        and (
            not period.segmented
            or s.end_ns <= period.normal_stop
            or period.onset < s.end_ns <= period.fault_end
            or period.recovered < s.end_ns
        )
    }
    if not selected:
        raise ValueError(
            "Нет спанов в интервале. Проверьте время и сохранность трасс в Jaeger."
        )
    stats["spans"] = len(selected)
    stats["traces"] = len({s.trace_id for s in selected.values()})
    kinds = Counter(s.kind for s in selected.values())
    services = {s.service for s in selected.values()}
    messaging = defaultdict(list)
    for s in selected.values():
        if s.kind in ("CONSUMER", "PRODUCER"):
            messaging[
                s.service,
                s.kind,
                s.system,
                s.topic,
                s.group,
                s.operation,
                s.message_action,
            ].append(s)
        if s.parent and s.parent_key not in selected:
            stats["missing_parents_in_period"] += 1

    matcher = delivery.Matcher(spans)
    events = list(connect(selected, stats, spans, matcher))
    unmatched = {s.key for s in selected.values() if s.kind == "CLIENT"}
    unmatched.difference_update(src.key for kind, src, *_ in events if kind == "sync")
    dependencies = client_dependencies(selected, spans, unmatched)
    dependency_keys = {s.key for s in dependencies}
    stats["client_only_calls"] = len(dependencies)
    failed = list(failed_calls(selected, spans, unmatched, events, period))
    stats["clients_without_edge"] = len(unmatched) - len(dependencies) - len(failed)
    print(
        "Клиентские вызовы инфраструктуры:",
        len(dependencies),
        "Без ребра:",
        stats["clients_without_edge"],
    )
    context_ids = set(selected)
    context_ids.update(s.key for s in spans.values() if s.kind == "PRODUCER")
    context_ids.update(
        s.key
        for s in spans.values()
        if s.kind == "SERVER" and s.parent_key in unmatched
    )
    for start_span in selected.values():
        if start_span.kind != "CONSUMER":
            continue
        current = start_span
        visited = set()
        while (
            current
            and current.key not in visited
            and current.kind in ("CONSUMER", "INTERNAL")
        ):
            visited.add(current.key)
            context_ids.add(current.key)
            context_ids.update(
                k for k in current.links if k in spans and spans[k].kind == "PRODUCER"
            )
            current = spans.get(current.parent_key)
            if current and current.kind == "PRODUCER":
                context_ids.add(current.key)
            if current and current.service != start_span.service:
                break
    stats["context_spans"] = len(context_ids) - len(selected)
    stats["synchronous_calls"] = sum(row[0] == "sync" for row in events)
    stats["async_relations"] = len(events) - stats["synchronous_calls"]
    stats["messaging_without_topic"] = sum(
        len(group) for key, group in messaging.items() if not key[3]
    )
    if stats["messaging_without_topic"]:
        warnings.add(
            "Часть спанов сообщений без атрибута темы. Имя операции сохранено отдельно."
        )
    if not stats["async_relations"]:
        warnings.add(
            "Нет подтверждённых асинхронных связей. Проверьте messaging.csv и наличие заказов."
        )
    if stats["unmatched_consumers"]:
        warnings.add("Часть CONSUMER без связанного PRODUCER. См. consumer_audit.csv.")
    if stats["ambiguous_clients"]:
        warnings.add("Несколько SERVER для одного CLIENT. Такие вызовы исключены.")
    if not stats["synchronous_calls"]:
        warnings.add("Нет пар CLIENT → SERVER между разными сервисами.")
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        folder = Path(tmp)
        with (folder / "spans.jsonl").open("w", encoding="utf-8") as file:
            for key in sorted(context_ids):
                print(json.dumps(asdict(spans[key]), ensure_ascii=False), file=file)
        delivery_report = delivery.audit(folder, selected, matcher)
        if delivery_report["conflicts"] or delivery_report["ambiguous"]:
            warnings.add(
                "Есть неоднозначные или противоречивые связи сообщений. См. consumer_audit.csv."
            )
        write_csv(
            folder,
            "unpaired_clients.csv",
            "trace_id span_id caller peer operation end_utc duration_ms status client_only_edge",
            (
                (
                    s.trace_id,
                    s.span_id,
                    s.service,
                    s.peer,
                    s.operation,
                    utc(s.end_ns),
                    s.duration,
                    s.status,
                    int(s.key in dependency_keys),
                )
                for s in (selected[k] for k in sorted(unmatched))
            ),
        )
        stats["failed_client_edges"] = len(failed)
        write_csv(
            folder,
            "async_timing.csv",
            "caller callee topic producer_trace producer_span consumer_trace consumer_span publish_start_ns consume_start_ns consume_end_ns start_delta_ms evidence",
            (
                (
                    s.service,
                    d.service,
                    topic,
                    s.trace_id,
                    s.span_id,
                    d.trace_id,
                    d.span_id,
                    s.start_ns,
                    d.start_ns,
                    d.end_ns,
                    (d.start_ns - s.start_ns) / 1e6,
                    evidence,
                )
                for k, s, d, evidence, system, topic in events
                if k == "async"
            ),
        )
        observed = aggregate(folder, period, events, messaging, dependencies, failed)
        topics = save_topics(folder, period, messaging)
        stats["topic_endpoints"] = len(topics)
        nodes = {
            s.service
            for s in selected.values()
            if s.start_ns >= period.begin and s.end_ns <= period.normal_stop
        }
        nodes.update(edge[1] for edge in observed if edge[3] == "client_only")
        stats["service_pairs"] = render(folder, observed, nodes | candidates, warnings)
        write_csv(
            folder,
            "nodes.csv",
            "service in_metrics observed_before_onset",
            (
                (
                    name,
                    int(name in candidates) if args.run else None,
                    int(name in nodes),
                )
                for name in sorted(nodes | candidates)
            ),
        )
        if not observed and not topics:
            warnings.add(
                "Нет связей за штатный интервал. Топология для модели непригодна."
            )
        if args.run and candidates - nodes:
            warnings.add("Часть кандидатов без спанов в норме. См. nodes.csv.")
        if period.onset < period.end and not any(
            period.onset <= s.start_ns < period.fault_end for s in selected.values()
        ):
            warnings.add("Нет спанов, начавшихся во время сбоя.")
        stamps = sorted(s.end_ns for s in selected.values())
        if getattr(args, "dual", False):
            fine = folder / "fine"
            fine.mkdir()
            grid = replace(period, width=4 * NS, step=2 * NS)
            aggregate(fine, grid, events, messaging, dependencies, failed)
            (fine / "relations.csv").unlink()
            write_csv(
                fine,
                "coverage.csv",
                "window_end_utc phase completed_spans",
                (
                    (utc(r), p, bisect_right(stamps, r) - bisect_right(stamps, l))
                    for l, r, p in grid.windows()
                ),
            )
        coverage = []
        for left, stop, phase in period.windows():
            count = bisect_right(stamps, stop) - bisect_right(stamps, left)
            coverage.append((utc(stop), phase, count))
        if any(n == 0 for _, _, n in coverage):
            warnings.add("Есть пустые окна. Проверьте coverage.csv.")
        write_csv(
            folder, "coverage.csv", "window_end_utc phase completed_spans", coverage
        )
        report = dict(
            schema_version=3,
            source=source,
            mode=("normal" if period.onset == period.end else "incident")
            if args.run
            else "overview",
            begin=utc(period.begin),
            baseline_end=utc(period.normal_stop),
            onset=utc(period.onset),
            end=utc(period.end),
            fault_end=utc(period.fault_end or period.end),
            window_seconds=period.width / NS,
            step_seconds=period.step / NS,
            services=sorted(services),
            kinds=kinds,
            stats=stats,
            warnings=sorted(warnings),
            coverage_guaranteed=False,
        )
        (folder / "summary.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        folder.rename(target)
    print(
        "Трасс:",
        stats["traces"],
        "Спанов:",
        len(selected),
        "Пар в топологии:",
        stats["service_pairs"],
    )
    print(f"CLIENT с SERVER: {stats['matched_clients']}/{kinds['CLIENT']}")
    print(f"CONSUMER с PRODUCER: {stats['matched_consumers']}/{kinds['CONSUMER']}")
    for src, dst, op, kind, system, topic, group in sorted(observed):
        if kind == "async":
            print(f"{src} → {dst}  {system} {topic} {op} {group}")
    for service, kind, system, topic, group in sorted(topics):
        channel = f"[{system or '?'}:{topic}]"
        if kind == "PRODUCER":
            print(service, "→", channel)
        else:
            print(channel, "→", service, group)
    print("Результаты:", target)
    for warning in sorted(warnings):
        print("Внимание:", warning)
    if (
        (not observed and not topics)
        or stats["saturated_intervals"]
        or (args.run and any(n == 0 for _, _, n in coverage))
    ):
        return 2
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "file", nargs="?", type=Path, help="Сохранённый ответ Jaeger или spans.jsonl"
    )
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument(
        "--run", type=Path, help="Каталог с incident.json и metrics.csv"
    )
    parser.add_argument("--out", type=Path, help="Новая директория для результата")
    parser.add_argument(
        "--minutes", type=int, help="Длина обзора API в минутах (по умолчанию 10)"
    )
    parser.add_argument(
        "--lag", type=int, default=30, help="Отступ конца обзора от текущего времени, с"
    )
    parser.add_argument("--depth", type=int, default=200, help="Глубина поиска Jaeger")
    args = parser.parse_args()
    if args.minutes is not None and (args.file or args.run):
        parser.error("--minutes применяется только при обзоре API без --run")
    if args.minutes is None:
        args.minutes = 10
    if args.minutes <= 0 or args.depth <= 0 or args.lag < 0:
        parser.error("Проверьте --minutes, --depth и --lag")
    try:
        return run(args)
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        csv.Error,
        AttributeError,
    ) as error:
        print(f"Ошибка: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
