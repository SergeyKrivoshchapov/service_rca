"""Small offline regression using the project's synthetic fixture."""

import csv, gzip, copy, tempfile, json, sys
from types import SimpleNamespace
from pathlib import Path
import run as r
import torch, numpy as np, timing
from observations import union_length, phase, NS
from datetime import datetime, timezone
from rca_features.schema import SERVICES, GRAPH
import contextlib, io


def iso(t):
    return datetime.fromtimestamp(t, timezone.utc).isoformat()


def node(s, value):
    return dict(
        service=s,
        p95_ms=value,
        error_fraction=0.0,
        requests_per_second=5.0,
        p50_ms=value,
        p99_ms=value,
        pod_count=1,
        ready=True,
        restarts=0,
        cpu_cores=0.1,
        memory_bytes=1000000,
        has_server_metrics=True,
        trace_activity={
            "SERVER": dict(
                observed=20,
                observed_per_second=5,
                error_fraction=0.0,
                p50_ms=value,
                p95_ms=value,
                p99_ms=value,
            )
        },
        **dict.fromkeys(GRAPH, 0.123)
    )


def edge(a, b, op, value, kind="sync"):
    return dict(
        caller=a,
        callee=b,
        operation=op,
        kind=kind,
        system="",
        topic="",
        consumer_group="",
        observed_spans=20,
        observed_per_second=5,
        error_count=0,
        error_fraction=0.0,
        p50_ms=value,
        p95_ms=value,
        p99_ms=value,
        mean_ms=value,
        median_ms=value,
        server_p95_ms=value,
        server_error_fraction=0.0,
        in_baseline=True,
    )


def fixture(root, poison=False, target="cart"):
    a, b = 10000, 10400
    meta = dict(
        baseline_start=iso(a), baseline_end=iso(a + 120), start=iso(b), end=iso(b + 60)
    )
    root.mkdir()
    (root / "incident.json").write_text(json.dumps(meta))
    for folder, width, step in (("fine", 4, 2), ("combined", 20, 5)):
        where = root / folder / "dataset"
        where.mkdir(parents=True)
        with (where / "snapshots.jsonl").open("w") as f:
            for phase, start, duration in (("normal", a, 120), ("incident", b, 60)):
                for t in range(start, start + duration - width + 1, step):
                    val = 10 if phase == "normal" else 450
                    nodes = [node(s, val if s == target else 10) for s in SERVICES]
                    nodes += [node("valkey-cart", 8)]
                    edges = [
                        edge("frontend", target, "real_rpc", val),
                        edge("cart", "valkey-cart", "GET", 8, "client_only"),
                    ]
                    if poison:
                        nodes += [
                            node("rca-load", 98765),
                            node("load-generator", 999),
                            node("jaeger", 500),
                        ]
                        # Corrupt ALL precomputed graph features, not just load node.
                        for node_ in nodes:
                            node_.update(dict.fromkeys(GRAPH, 9999))
                        edges.extend(
                            [
                                edge(
                                    "rca-load",
                                    "frontend-proxy",
                                    "k6/browse",
                                    99999,
                                    "client_only",
                                ),
                                edge("load-generator", "agent", "fake", 99999),
                                edge("frontend", "jaeger", "export", 99999),
                                edge(
                                    "frontend",
                                    "cart",
                                    "k6/renamed",
                                    99999,
                                    "client_only",
                                ),
                            ]
                        )
                    # Deliberately add labels to raw snapshot; must be ignored.
                    row = dict(
                        window_start_utc=iso(t),
                        window_end_utc=iso(t + width),
                        phase=phase,
                        source="agent" if poison else "cart",
                        signal=poison,
                        nodes=nodes,
                        edges=edges,
                        messaging=[],
                    )
                    f.write(json.dumps(row) + "\n")
    g = root / "combined/graph"
    g.mkdir()
    (g / "async_timing.csv").write_text(
        "caller,callee,consume_start_ns,consume_end_ns,start_delta_ms\n"
    )
    with gzip.open(g / "spans.jsonl.gz", "wt") as f:
        for i, t in enumerate((a + 5, a + 20, b + 5, b + 20)):
            val = 10 if t < b or i == 2 else 450
            parent = "loadroot" if poison else ""
            spans = [
                dict(
                    trace_id=str(i),
                    span_id="root",
                    parent=parent,
                    service="frontend",
                    operation="request",
                    start_ns=t * 10**9,
                    end_ns=t * 10**9 + int(val * 1e6),
                ),
                dict(
                    trace_id=str(i),
                    span_id="child",
                    parent="root",
                    service=target,
                    operation="real_rpc",
                    start_ns=t * 10**9,
                    end_ns=t * 10**9 + int(val * 1e6),
                ),
            ]
            if poison:
                spans.append(
                    dict(
                        trace_id=str(i),
                        span_id="loadroot",
                        parent="",
                        service="rca-load",
                        operation="k6/browse",
                        start_ns=t * 10**9 - 1,
                        end_ns=t * 10**9 + 999999999,
                    )
                )
            for s in spans:
                f.write(json.dumps(s) + "\n")
    m = root / "modalities"
    m.mkdir()
    places = {s: dict(uid=s, pod=s, container=s) for s in SERVICES}
    for phase, x, y in (("normal", a, a + 120), ("incident", b, b + 60)):
        rows = [
            dict(
                service=target,
                uid=target,
                pod=target,
                container=target,
                time_ns=(x + 5) * 10**9,
                template="a" * 24,
                severity="ERROR",
            )
        ]
        with gzip.open(m / (phase + ".jsonl.gz"), "wt") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        index = dict(
            version=1,
            phase=phase,
            start=x,
            end=y,
            placements=places,
            absent=[],
            records={s: int(s == target) for s in SERVICES},
        )
        # Deliberately omit the probe index in clean data: live inference needs none.
        if poison:
            index.update(
                probes=[
                    dict(
                        service=target,
                        code=500,
                        start_ns=x * 10**9,
                        end_ns=(x + 1) * 10**9,
                    )
                ],
                k6={"fake": 999},
            )
        (m / (phase + ".json")).write_text(json.dumps(index))
    return dict(a=a, b=b, target=SERVICES.index(target), cohort="delay")


def synthetic(root, poison):
    info = fixture(root, poison=poison)
    g = root / "combined/graph"
    with gzip.open(g / "spans.jsonl.gz", "wt") as f, (g / "async_timing.csv").open(
        "w"
    ) as asyncfile:
        w = csv.writer(asyncfile)
        w.writerow(
            "caller callee topic producer_trace producer_span consumer_trace consumer_span publish_start_ns consume_start_ns consume_end_ns start_delta_ms evidence".split()
        )
        for i, t in enumerate((10005, 10008, 10013, 10405, 10410)):

            def span(name, kind, srv, parent, start, end, op):
                s = dict(
                    service=srv,
                    operation=op,
                    kind=kind,
                    status="OK",
                    trace_id=str(i),
                    span_id=name,
                    parent=parent,
                    start_ns=t * NS + start * 10**6,
                    end_ns=t * NS + end * 10**6,
                    topic="orders",
                )
                f.write(json.dumps(s) + "\n")

            span("a", "SERVER", "frontend", "", 0, 200, "request")
            span("b", "CLIENT", "frontend", "a", 5, 155, "grpc")
            span("c", "SERVER", "cart", "b", 40, 50, "real_rpc")
            if poison:
                span("x", "CLIENT", "rca-load", "a", 1, 199, "k6/order")
            span("p", "PRODUCER", "checkout", "", 0, 3, "publish")
            for j, s in enumerate(("accounting", "fraud-detection")):
                start = t * NS + (20 + j * 80) * 10**6
                span(
                    "k" + str(j), "CONSUMER", s, "", 20 + j * 80, 30 + j * 80, "process"
                )
                w.writerow(
                    [
                        "checkout",
                        s,
                        "orders",
                        i,
                        "p",
                        i,
                        "k" + str(j),
                        t * NS,
                        start,
                        start + 10**7,
                        20 + j * 80,
                        "link",
                    ]
                )
    return info


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    timing.WIDTH, timing.STEP = 4, 2
    assert union_length([(-2, 3), (1, 8), (9, 14)], 0, 10) == 9
    vocab = dict(ops={}, logs={}, calls={})
    with tempfile.TemporaryDirectory() as name:
        out = Path(name)
        cases = []
        for i in range(2):
            root = out / str(i)
            row = synthetic(root, bool(i))
            row.update(
                trial=str(i),
                source="cart",
                cohort=("delay", "outage")[i],
                signal="True",
                status="captured",
                scenario="cart.delay",
                variant="50ms",
                block=i,
            )
            x, schema, a = r.prepare(root, root, row, vocab, i == 0)
            assert (
                a["pairs"] == 2
                and a["deliveries"] == 4
                and a["cross_consumer_windows"] > 0
            )
            assert np.isclose(
                x.attr[:, schema["edge"].index("pair.median")].max().item(),
                np.log1p(140),
            )
            assert x.x[:, :, schema["x"].index("valid.tree.self.median")].sum() > 0
            cases.append(r.Case(row, None, {r.PROFILE: x}))
        for key in ("x", "attr", "links", "ops", "calls", "logs"):
            torch.testing.assert_close(
                getattr(cases[0].inputs[r.PROFILE], key),
                getattr(cases[1].inputs[r.PROFILE], key),
            )
        separate = copy.deepcopy(vocab)
        separate["logs"].clear()
        old = copy.deepcopy(separate)
        changed = dict(
            row,
            source="mcp",
            target=17,
            variant="300ms",
            cohort="outage",
            signal="False",
        )
        masked, _, audit = r.prepare(root, root, changed, separate, False)
        assert separate == old and audit["logs_unknown"] > 0
        for key in ("x", "attr", "links", "ops", "calls"):
            torch.testing.assert_close(getattr(x, key), getattr(masked, key))
        assert not any("cpu" in name or "memory" in name for name in schema["x"])
        # Check loss coefficients and non-zero gradients for both heads.
        z = torch.tensor([[0.0, 2.0, 1.0]], requires_grad=True)
        typ = torch.tensor([[1.0, -1.0]], requires_grad=True)
        loss, (ce, aux, rank) = r.objective(
            z, torch.tensor([0]), typ, torch.tensor([1]), 0.2, 0.15
        )
        torch.testing.assert_close(loss, ce + 0.2 * aux + 0.15 * rank)
        loss.backward()
        assert z.grad.abs().sum() > 0 and typ.grad.abs().sum() > 0
        args = SimpleNamespace(
            hidden=24,
            lambda_fault=0.2,
            lambda_rank=0.15,
            lr=0.002,
            epochs=1,
            batch=2,
            patience=1,
        )
        dest = out / "seed-42"
        dest.mkdir()
        for m in r.METHODS:
            r.fit(m, 42, cases, cases, schema, vocab, dest, args)
            model = r.restore(dest / (m + ".pt"), schema, vocab)
            b, y, f = r.join(cases)
            with torch.no_grad():
                scores = model(b)
                assert scores.shape == (2, 18)
                torch.testing.assert_close(scores[0], model(x)[0], atol=2e-5, rtol=2e-5)
                e = copy.copy(b)
                e.links = e.links[:, :0]
                e.attr = e.attr[:0]
                e.calls = e.calls[:0]
                e.logs = e.logs[:0]
                e.ops = e.ops[:0]
                assert model(e).isfinite().all()
        r.assess(out, out, "test", cases, schema, vocab, [42], r.METHODS)
        assert len(r.read_csv(out / "test_paired.csv")) == 36
        print("OK · синтетические данные, все модели")


if __name__ == "__main__":
    with contextlib.redirect_stdout(io.StringIO()):
        main()
    print("OK · синтетическая проверка всех десяти вариантов")
