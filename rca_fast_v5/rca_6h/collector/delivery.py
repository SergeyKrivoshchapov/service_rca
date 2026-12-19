"""Conservative joins of message spans. No key, timestamp or topic-only joins."""

import csv
import json
from collections import Counter, defaultdict

# One Kafka cluster per capture. The tuple is (system, topic, producer service).
EXPECTED = {
    ("kafka", "orders", "checkout"): (
        ("accounting", "accounting"),
        ("fraud-detection", "fraud-detection"),
    )
}


def number(attrs, *names):
    for name in names:
        value = attrs.get(name, "")
        if value.isascii() and value.isdecimal():
            return str(int(value))
    return ""


def identifiers(attrs):
    part = number(
        attrs,
        "messaging.destination.partition.id",
        "messaging.kafka.destination.partition",
        "messaging.kafka.partition",
        "kafka.partition",
        "kafka.partition.id",
    )
    offset = number(
        attrs, "kafka.offset", "messaging.kafka.message.offset", "messaging.kafka.offset"
    )
    return attrs.get("messaging.message.id") or attrs.get("messaging.message_id", ""), part, offset


def identity(span):
    return span.message_id, span.partition, span.offset


def keys(span, ident):
    msg, part, offset = ident
    if not span.system or not span.topic:
        return
    scope = span.system.lower(), span.topic
    if scope[0] == "kafka" and part and offset:
        yield ("record", *scope, part, offset)
    if msg:
        yield ("message_id", *scope, msg)


def incompatible(a, b):
    return any(x and y and x != y for x, y in zip(a, b))


def combined(a, b):
    return tuple(x or y for x, y in zip(a, b))


class Matcher:
    def __init__(self, spans):
        self.spans = spans
        self.index = defaultdict(set)
        self.results = {}
        self.zeros = Counter()
        for p in spans.values():
            if p.kind == "PRODUCER" and p.batch_size == 1:
                if p.offset == "0" and p.partition:
                    self.zeros[p.service, p.topic, p.partition] += 1
                for key in keys(p, identity(p)):
                    self.index[key].add(p.key)

    def match(self, c, refs):
        # A link's identity belongs to that link only. Do not spread one ID across a batch.
        multi = len(refs) > 1 or len(c.links) > 1 or c.batch_size != 1
        found = []
        problems = []
        link_values = defaultdict(set)
        for trace, span, msg, part, offset in c.link_ids:
            link_values[trace, span].add((msg, part, offset))
        options = list(refs.items()) or [(None, "")]
        for ref, context in options:
            cid = identity(c) if not multi else ("", "", "")
            if ref and ref in link_values:
                vals = link_values[ref]
                if len(vals) > 1 or incompatible(cid, next(iter(vals))):
                    problems.append(("conflict", [ref]))
                    continue
                cid = combined(cid, next(iter(vals)))
            ids = [(k, self.index[k]) for k in keys(c, cid) if k in self.index]
            common = set.intersection(*(v for _, v in ids)) if ids else set()
            if ids and (not common or (ref and ref not in common)):
                problems.append(
                    (
                        "conflict",
                        sorted(set.union(*(v for _, v in ids)) | ({ref} if ref else set())),
                    )
                )
                continue
            if ref is None:
                if len(common) != 1:
                    problems.append(("ambiguous" if common else "unresolved", sorted(common)))
                    continue
                ref = next(iter(common))
            p = self.spans[ref]
            # Keep the original attributes. A repeated zero can only be bypassed
            # for a single explicit link in the known Demo publisher, never for an ID join.
            weak_zero = (
                p.service == "checkout"
                and p.topic == c.topic == "orders"
                and p.system.lower() == c.system.lower() == "kafka"
                and not multi
                and p.batch_size == 1
                and c.links == (ref,)
                and context == "link"
                and p.partition == cid[1]
                and p.partition != ""
                and p.offset == "0"
                and cid[2] not in ("", "0")
                and self.zeros[p.service, p.topic, p.partition] > 1
                and not incompatible(identity(p)[:2], cid[:2])
            )
            if (
                (p.topic and c.topic and p.topic != c.topic)
                or (p.system and c.system and p.system.lower() != c.system.lower())
                or (p.batch_size == 1 and incompatible(identity(p), cid) and not weak_zero)
            ):
                problems.append(("conflict", [ref]))
                continue
            evidence = [k[0] for k, v in ids if len(v) == 1 and ref in v]
            if not evidence and not context:
                problems.append(("ambiguous", [ref]))
                continue
            if context:
                evidence.append(context)
            if weak_zero:
                evidence.append("repeated_producer_zero")
            detail = "+".join(evidence)
            if p.batch_size != 1 or (multi and ref not in link_values):
                level = "batch_context"
            elif "record" in evidence:
                level = "record"
            elif "message_id" in evidence:
                level = "message_id"
            else:
                level = "trace_context"
            found.append((p, level, detail))
        self.results[c.key] = (c, found, problems)
        return found


def save_rows(path, columns, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        w = csv.writer(file)
        w.writerow(columns.split())
        w.writerows(rows)


def audit(folder, selected, matcher):
    linked = defaultdict(list)
    consumers = []
    observed_groups = defaultdict(set)
    attention = defaultdict(set)
    unmatched = Counter()
    missing_groups = Counter()
    coverage = Counter()
    for c, matches, problems in sorted(matcher.results.values(), key=lambda r: r[0].key):
        if not c.group:
            missing_groups[c.service] += 1
        if not matches:
            unmatched[c.service, c.operation, c.message_action] += 1
        for reason, refs in problems:
            for ref in refs:
                attention[ref, c.service, c.group].add(reason)
            consumers.append(
                (
                    *c.key,
                    c.service,
                    c.group,
                    c.operation,
                    c.message_action,
                    c.topic,
                    *identity(c),
                    c.parent,
                    len(c.links),
                    reason,
                    "",
                    "",
                    "",
                    json.dumps(refs),
                )
            )
        for p, level, detail in matches:
            linked[p.key, c.service, c.group].append((c, level, detail))
            observed_groups[p.key].add((c.service, c.group))
            consumers.append(
                (
                    *c.key,
                    c.service,
                    c.group,
                    c.operation,
                    c.message_action,
                    c.topic,
                    *identity(c),
                    c.parent,
                    len(c.links),
                    level,
                    *p.key,
                    detail,
                    "",
                )
            )
            coverage[level] += 1
    save_rows(
        folder / "consumer_audit.csv",
        "consumer_trace consumer_span service consumer_group operation action topic message_id partition offset parent_span links result producer_trace producer_span evidence candidates",
        consumers,
    )
    # Cross-check consumers independently, without using their agreement to infer a publisher.
    records = defaultdict(lambda: defaultdict(set))
    for c, matches, problems in matcher.results.values():
        if (
            c.system.lower() == "kafka"
            and c.topic == "orders"
            and c.partition
            and c.offset
            and c.batch_size == 1
            and (c.service, c.group) in EXPECTED["kafka", "orders", "checkout"]
        ):
            observed = records[c.partition, c.offset][c.service]
            observed.update(
                p.key
                for p, level, _ in matches
                if p.service == "checkout" and level != "batch_context"
            )
    checks = Counter()
    details = []
    for (part, offset), seen in sorted(records.items()):
        left = seen.get("accounting", set())
        right = seen.get("fraud-detection", set())
        if len(seen) < 2:
            status = "one_group"
        elif not left or not right:
            status = "missing_reference"
        elif len(left) != 1 or len(right) != 1:
            status = "ambiguous_reference"
        elif left != right:
            status = "different_publishers"
        else:
            status = "same_publisher"
        checks[status] += 1
        details.append((part, offset, status, json.dumps(sorted(left)), json.dumps(sorted(right))))
    save_rows(
        folder / "order_records.csv", "partition offset result accounting_refs fraud_refs", details
    )
    print("Kafka orders, сверка получателей:", dict(checks))
    matrix = []
    groups = defaultdict(Counter)
    totals = Counter()
    pubs = [p for p in selected.values() if p.kind == "PRODUCER"]
    for p in sorted(pubs, key=lambda x: (x.start_ns, x.key)):
        expected = set(EXPECTED.get((p.system.lower(), p.topic, p.service), ()))
        observations = observed_groups[p.key]
        statuses = []
        for service, group in sorted(expected | observations or {("", "")}):
            rows = linked[p.key, service, group]
            alerts = attention[p.key, service, group]
            levels = {x[1] for x in rows}
            result = next(
                (
                    name
                    for name in ("record", "message_id", "trace_context", "batch_context")
                    if name in levels
                ),
                "not_observed",
            )
            if alerts:
                result = "conflict" if "conflict" in alerts else "ambiguous"
            if (service, group) in expected:
                statuses.append(result)
                groups[service + "/" + group][result] += 1
            counts = Counter(c.message_action or c.operation for c, _, _ in rows)
            matrix.append(
                (
                    *p.key,
                    p.service,
                    p.system,
                    p.topic,
                    *identity(p),
                    p.batch_size,
                    p.status,
                    service,
                    group,
                    int((service, group) in expected),
                    result,
                    len(rows),
                    sum(c.status == "ERROR" for c, _, _ in rows),
                    json.dumps(counts, sort_keys=True),
                    json.dumps([c.key for c, _, _ in rows]),
                    "|".join(sorted({x[2] for x in rows})),
                )
            )
        if statuses:
            totals["publications"] += 1
            if all(x in ("record", "message_id") for x in statuses):
                totals["both_by_id"] += 1
            if all(x in ("record", "message_id", "trace_context") for x in statuses):
                totals["both_by_id_or_context"] += 1
    save_rows(
        folder / "delivery.csv",
        "producer_trace producer_span producer system topic message_id partition offset batch_size producer_status consumer consumer_group expected result observed_spans error_spans operations consumer_refs evidence",
        matrix,
    )
    ids = {}
    for kind in ("PRODUCER", "CONSUMER"):
        spans = [s for s in selected.values() if s.kind == kind]
        ids[kind] = dict(
            spans=len(spans),
            message_ids=sum(bool(s.message_id) for s in spans),
            partition_and_offset=sum(bool(s.partition and s.offset) for s in spans),
            with_link_ids=sum(bool(s.link_ids) for s in spans),
        )
    summary = dict(
        consumer_record_check=dict(checks),
        repeated_zero_links=sum(
            "repeated_producer_zero" in detail
            for _, rows, _ in matcher.results.values()
            for _, _, detail in rows
        ),
        ids=ids,
        relations=coverage,
        expected_groups=dict(groups),
        missing_consumer_group=missing_groups,
        checkout_orders={
            k: totals[k] for k in ("publications", "both_by_id", "both_by_id_or_context")
        },
        unmatched=[
            dict(service=s, operation=o, action=a, count=n)
            for (s, o, a), n in sorted(unmatched.items())
        ],
        conflicts=sum(
            any(reason == "conflict" for reason, _ in problems)
            for _, _, problems in matcher.results.values()
        ),
        ambiguous=sum(
            any(reason == "ambiguous" for reason, _ in problems)
            for _, _, problems in matcher.results.values()
        ),
    )
    (folder / "delivery.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"Kafka orders, публикаций checkout: {totals['publications']}. Обе группы по ID: {totals['both_by_id']}, с учётом контекста: {totals['both_by_id_or_context']}."
    )
    for row in summary["unmatched"]:
        print("Без пары:", row["service"], row["operation"], row["count"])
    return summary
