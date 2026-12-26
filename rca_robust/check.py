from run import *
import gzip
from datetime import datetime, timezone
from rca_features.schema import GRAPH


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
        **dict.fromkeys(GRAPH, 0.123),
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


torch.set_num_threads(1)
timing.WIDTH, timing.STEP = 4, 2
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp) / "trial"
    info = fixture(root)
    with gzip.open(root / "combined/graph/spans.jsonl.gz", "at") as f:
        f.write(
            json.dumps(
                dict(
                    parent="",
                    kind="CLIENT",
                    service="frontend",
                    operation="RPC",
                    peer="cart",
                    status="OK",
                    trace_id="t",
                    span_id="s",
                    start_ns=10405000000000,
                    end_ns=10405500000000,
                )
            )
            + "\n"
        )
    path = root / "example.npz"
    ingest.build(root, root, info, path)
    c, s, _ = ingest.loadcase(path, info)
    schema = s["extended"]
    proj = prepare(path, info, schema, root)
    t = info["target"]
    masked = proj.project("local_target", [t])
    assert masked.x[t, :, proj.incols].abs().sum() > 0
    assert masked.x[t, :, proj.outcols].abs().sum() == 0
    assert proj.project("red_target", [t]).x[t, :, proj.red].abs().sum() == 0
    nets = [
        (
            FlowRCA(schema, graph=m == "flow_rca")
            if m.startswith("flow")
            else Ranker(
                method=m,
                width=len(schema["x"]),
                edge_dim=len(schema["edge"]),
                hidden=16,
            )
        ).eval()
        for m in methods
    ]
    nets = [(m,) for m in nets]
    cases = [
        SimpleNamespace(info=dict(target=0), inputs={"extended": proj.project(k, h)})
        for k, _, h in list(plan(0, t))[:6]
    ]
    pred = grouped(nets, cases)
    for j, item in enumerate(cases):
        np.testing.assert_allclose(
            pred[j], infer(nets, item.inputs["extended"])[0], atol=2e-5
        )
    proj.x.x[t] = 1234
    proj.x.attr[:] = 999
    again = proj.project("local_target", [t])
    torch.testing.assert_close(again.x, masked.x)
    torch.testing.assert_close(again.attr, masked.attr)
    print("Синтетический тест. Все числа ниже искусственные")
    rows = read(ROOT / "results/rca_ml_v2/test-cvdga4hr/index.json")[324:]
    plans = [list(plan(i, r["target"])) for i, r in enumerate(rows)]
    scores = np.random.default_rng(1).normal(size=(108, 57, 8, 3, 18)).astype("f")
    report(root, rows, plans, scores, [42, 43, 44], "client")
    assert (root / "report.html").exists()
    test = ROOT / "results/rca_ml_v2/test-cvdga4hr"
    ids = {r["trial"]: i for i, r in enumerate(rows)}
    for j, seed in enumerate([42, 43, 44]):
        with (test / f"seed-{seed}/test_predictions.csv").open() as f:
            for r in csv.DictReader(f):
                if r["profile"] == "extended" and r["method"] in methods:
                    scores[
                        ids[r["trial"]],
                        0,
                        methods.index(r["method"]),
                        j,
                        SERVICES.index(r["service"]),
                    ] = float(r["score"])
    from analysis import metrics

    y = np.array([r["target"] for r in rows])
    stats, votes = metrics(scores[:, :1], y)
    hot = np.eye(18)[y]
    f1 = (
        2
        * np.einsum("ic,imsc->msc", hot, votes[:, 0])
        / (hot.sum(0) + votes[:, 0].sum(0))
    ).mean(-1)
    for j, seed in enumerate([42, 43, 44]):
        with (test / f"seed-{seed}/test_summary.csv").open() as f:
            for r in csv.DictReader(f):
                if (
                    r["profile"] == "extended"
                    and r["group"] == "all"
                    and r["method"] in methods
                ):
                    m = methods.index(r["method"])
                    for k in ("accuracy", "auroc", "mean_rank"):
                        np.testing.assert_allclose(
                            stats[k][:, 0, m, j].mean(), float(r[k])
                        )
                    np.testing.assert_allclose(f1[m, j], float(r["macro_f1"]))
    print("OK. Проверены прогнозы и метрики")
