"""Run from service_rca. Rebuild each graph before applying the original ablation projection."""

import csv, gzip, json, sys, tempfile, argparse
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path.cwd().resolve()
if not (ROOT / "rca_observe/experiment.py").is_file():
    raise SystemExit("Запустите из корня service_rca")
sys.path.insert(0, str(ROOT / "rca_observe"))
import experiment as obs
import torch, timing, features
from rca_features.source import stamp
from rca_features.schema import EDGE_KEY, SERVICES
from rca_features.policy import allowed_edge, excluded_service

C = ROOT / "rca_fast_v5/rca_6h"
sys.path[:0] = [str(C / "collector"), str(C)]
import jaeger_graph as graph
from rca_bench.data import require, Case

NS = 10**9

SEEDS = [42, 43, 44]

assert Path(graph.__file__).resolve().parent == C / "collector"


def rebuild(root, tmp, a, b, hide):
    # The combined archive contains individual OTLP records, not an adjacency matrix.
    p = graph.Period(
        a * NS,
        b * NS,
        (b + 60) * NS,
        4 * NS,
        2 * NS,
        (b + 60) * NS,
        (a + 120) * NS,
        (b + 60) * NS,
        True,
    )
    spans = {}
    g = tmp / "combined/graph"
    g.mkdir(parents=True)
    with gzip.open(root / "combined/graph/spans.jsonl.gz", "rt") as src:
        for line in src:
            r = json.loads(line)
            if (
                r["service"] in hide
                or r["end_ns"] > p.end
                or excluded_service(r["service"])
                or r["operation"].lower().startswith("k6/")
            ):
                continue
            for k in ("links", "link_ids"):
                r[k] = tuple(tuple(x) for x in r.get(k, ()))
            for k in ("system", "group", "peer", "message_action", "topic"):
                r.setdefault(k, "")
            s = graph.Span(**r)
            require(s.key not in spans and s.end_ns >= s.start_ns, "Некорректный спан")
            spans[s.key] = s
    selected = {
        k: s
        for k, s in spans.items()
        if p.begin < s.end_ns <= p.normal_stop or p.onset < s.end_ns <= p.end
    }
    require(selected, str(root))
    stats = Counter()
    events = list(graph.connect(selected, stats, spans, graph.delivery.Matcher(spans)))
    unmatched = {k for k, s in selected.items() if s.kind == "CLIENT"}
    unmatched.difference_update(c.key for kind, c, *_ in events if kind == "sync")
    deps = graph.client_dependencies(selected, spans, unmatched)
    failed = list(graph.failed_calls(selected, spans, unmatched, events, p))
    # For invisible receivers retain evidence from visible clients only.
    extra_peers = 0
    if hide:
        used = {c.key for c, _, _ in failed} | {c.key for c in deps}
        parents = {
            s.parent_key for s in spans.values() if s.kind == "SERVER" and s.parent
        }
        from dataclasses import replace

        for key in sorted(unmatched - used - parents):
            c = selected[key]
            host = c.peer.lower().split(":")[0].rstrip(".")
            if host.endswith(
                (".otel-demo.svc.cluster.local", ".otel-demo.svc", ".otel-demo")
            ):
                host = host.split(".")[0]
            if host in hide:
                if c.status == "ERROR":
                    failed.append((c, host, "peer"))
                else:
                    deps.append(replace(c, peer=host))
                extra_peers += 1
    known = graph.aggregate(tmp, p, events, {}, deps, failed)
    edges = defaultdict(list)
    counts = Counter()
    with (tmp / "edges.csv").open() as f:
        for row in csv.DictReader(f):
            if not allowed_edge(row):
                continue
            edge = {k: row[k] for k in EDGE_KEY}
            edge["in_baseline"] = tuple(row[k] for k in EDGE_KEY) in known
            for (
                k
            ) in "observed_spans p95_ms observed_per_second error_fraction mean_ms median_ms error_count p99_ms server_p95_ms server_error_fraction".split():
                edge[k] = float(row[k]) if row[k] else None
            edge["p50_ms"] = edge["median_ms"]
            edges[stamp(row["window_end_utc"])].append(edge)
            counts[edge["kind"]] += 1
    # Only node measurements are retained from snapshots. No stored relationships.
    for scale in ("fine",):
        path = Path(scale) / "dataset/snapshots.jsonl"
        (tmp / path).parent.mkdir(exist_ok=True, parents=True)
        with (root / path).open() as src, (tmp / path).open("w") as dest:
            for line in src:
                r = json.loads(line)
                if r["phase"] not in ("normal", "incident"):
                    continue
                es = (
                    edges.get(stamp(r["window_end_utc"]), []) if scale == "fine" else []
                )
                nodes = [
                    dict(service=node["service"]) if node["service"] in hide else node
                    for node in r["nodes"]
                ]
                endpoints = {e[k] for e in es for k in ("caller", "callee")}
                nodes.extend(
                    {"service": x}
                    for x in sorted(endpoints - {n["service"] for n in nodes})
                )
                data = {
                    k: r[k] for k in ("phase", "window_start_utc", "window_end_utc")
                }
                print(
                    json.dumps(
                        dict(data, nodes=nodes, edges=es, messaging=[]),
                        ensure_ascii=False,
                    ),
                    file=dest,
                )


import time, statistics, shutil, numpy as np
from types import SimpleNamespace
import ingest
from rca_bench.models import diagfusion_otel as diag, max_deviation as md
from rca_bench.modalities import anomaly_events, log_features, load_log
from rca_bench.data import batch, sha
from rca_bench.metrics import ranking, measures, summary
from rca_bench.train import train
from rca_bench.evaluate import table
from aggregate import aggregate
import paper_tables as report

D = "diagfusion_otel"
M = "max_deviation"
OLD = list(report.LABEL)[:-2]
A = obs.ACTIVE
N = len(SERVICES)
ids = list(obs.IDS)
v = obs.v


def prepare(root, ref, info, hide):
    a, b = info["a"], info["b"]
    with tempfile.TemporaryDirectory() as work:
        tmp = Path(work)
        rebuild(root, tmp, a, b, hide)
        d, _ = ingest.windows(tmp / "fine/dataset/snapshots.jsonl", a, b, 4, 2)
    require(tuple(d["names"][:N]) == tuple(SERVICES), "Порядок сервисов")
    fields = list(d["node_fields"])
    red = torch.from_numpy(
        d["node_z"][
            :,
            :N,
            [
                fields.index(k)
                for k in ("p95_ms", "error_fraction", "requests_per_second")
            ],
        ].copy()
    )
    for name in hide:
        idx = SERVICES.index(name)
        red[:, idx] = torch.nan
        d["node_z"][:, idx] = np.nan
    norm, inc = (
        [
            r
            for r in load_log(p, phase, t, t + length, set())[0]
            if r["service"] not in hide
        ]
        for p, phase, t, length in [(ref, "normal", a, 120), (root, "incident", b, 60)]
    )
    _, logs = log_features(norm, inc, b, N)
    events = sorted(logs + anomaly_events(d, b))
    require(
        all(s not in hide or token.startswith("T:") for _, s, token in events),
        "Скрытое событие",
    )
    raw = SimpleNamespace(red=red, adj=torch.from_numpy(d["normal_adj"][:N, :N].copy()))
    c = Case(dict(info, target=SERVICES.index(info["source"])), raw, {})
    c.events = events
    return c


def chunks(cs):
    for i in range(0, len(cs), 12):
        g = cs[i : i + 12]
        x, _ = batch(g, "events")
        yield x, torch.tensor([A.index(c.info["source"]) for c in g])


def fit(tr, va, voc, seed, folder, epochs=60):
    ck = folder / (D + ".pt")
    torch.manual_seed(seed)
    net = diag.Model(len(voc["words"]), 0, 16)
    net.service = torch.nn.Linear(16, len(A))
    if (
        ck.exists()
        and ck.with_suffix(".sha256").exists()
        and sha(ck) == ck.with_suffix(".sha256").read_text()
    ):
        net.load_state_dict(
            torch.load(ck, map_location="cpu", weights_only=True)["state"]
        )
        return net.eval()
    net.embedding.weight.copy_(diag.supervised_embedding(tr, voc, 16))
    faults = torch.tensor([int(c.info["cohort"] == "delay") for c in tr])
    epoch, hist = train(net, list(chunks(tr)), list(chunks(va)), epochs, faults)
    print(folder.parent.name, seed, D, "эпоха", epoch, flush=True)
    table(folder / (D + "_history.csv"), hist)
    v.atomic(
        ck, dict(state=net.state_dict(), seed=seed, epoch=epoch, candidates=list(A))
    )
    ck.with_suffix(".sha256").write_text(sha(ck))
    return net.eval()


def maximum(c):
    z = md.score(c.raw)[ids]
    # Valid deviations are nonnegative. Missing local data rank last and tie.
    return torch.where(torch.isfinite(z), z, -1.0)


@torch.inference_mode()
def evaluate(cs, m, net, testing):
    rows = []
    pred = []
    for c in cs:

        def score():
            return maximum(c) if m == M else net(c.inputs["events"])[0]

        scores = score()
        times = []
        if testing:
            for _ in range(5):
                t = time.perf_counter_ns()
                scores = score()
                times.append((time.perf_counter_ns() - t) / 1e6)
        require(
            len(scores) == 16
            and scores.isfinite().all()
            and (m != M or scores.max() >= 0),
            c.info["trial"],
        )
        order = ranking(A, scores.tolist())
        res, votes = measures(order, c.info["source"])
        meta = dict(method=m, profile=report.PROFILE[m], trial=c.info["trial"])
        pred.extend(dict(**meta, **p) for p in order)
        rows.append(
            dict(
                **meta,
                **{k: c.info[k] for k in ("source", "variant", "cohort")},
                ms=statistics.median(times or [0]),
                **res,
                votes=votes,
            )
        )
    return rows, pred


def smoke():
    from rca_flow_v2.check import synthetic

    with tempfile.TemporaryDirectory() as td:
        folder = Path(td)
        p = folder / "trial"
        info = synthetic(p, True)
        info.update(source="cart", trial="test", variant="50ms")
        cs = [prepare(p, p, info, h) for h in [(), obs.FIXED, ("cart", "agent", "ad")]]
        require(maximum(cs[1])[A.index("cart")] == -1, "mask")
        require(
            not torch.isfinite(cs[1].raw.red[:, SERVICES.index("cart")]).any(), "RED"
        )
        voc = diag.fit_vocab(cs)
        require(voc["words"], "events")
        for c in cs:
            diag.encode(c, voc)
        net = fit(cs, cs, voc, 42, folder, 1)
        for m in [D, M]:
            rows, ps = evaluate(cs, m, net, True)
            require(len(ps) == 48 and len(rows) == 3, m)
        print("OK · 3 маски · 16 кандидатов · DiagFusion-OTel / Max-Deviation")


def merged(path, old, rows):
    data = [r for r in report.read(old) if r["method"] in OLD]
    require(set(r["method"] for r in data) == set(OLD), old)
    table(path, data + rows)


def scenario(mode, run, out, parts, masks, checked, prior):
    folder = out / mode
    folder.mkdir(exist_ok=True)
    if (folder / "complete.json").exists():
        print(mode, "готов", flush=True)
        return

    def load(part):
        cs = []
        for i, (root, ref, info, done) in enumerate(parts[part], 1):
            v.verify(root, ref, done, checked)
            h = masks[part, info["trial"]][mode].split()
            cs.append(prepare(root, ref, info, h))
            if i % 12 == 0:
                print(mode, part, i, "/", len(parts[part]), flush=True)
        table(
            folder / (part + "_modalities.csv"),
            [
                dict(
                    trial=c.info["trial"],
                    metrics=sum(e[2].startswith("M:") for e in c.events),
                    logs=sum(e[2].startswith("L:") for e in c.events),
                    traces=sum(e[2].startswith("T:") for e in c.events),
                    edges=int(c.raw.adj.sum()),
                )
                for c in cs
            ],
        )
        return cs

    tr, va = load("train"), load("validation")
    voc = diag.fit_vocab(tr)
    require(voc["words"], "Пустой словарь")
    vf = folder / "vocab.json"
    if vf.exists():
        require(v.read(vf) == voc, "Изменился словарь")
    vf.write_text(json.dumps(voc, ensure_ascii=False))
    for c in va:
        diag.encode(c, voc)
    trained = {}
    for seed in SEEDS:
        dest = folder / f"seed-{seed}"
        dest.mkdir(exist_ok=True)
        trained[seed] = fit(tr, va, voc, seed, dest)
    del tr
    te = load("test")
    for c in te:
        diag.encode(c, voc)
    classic = evaluate(te, M, None, True)
    base_acc = summary(evaluate(va, M, None, False)[0])["accuracy"]
    valrows = []
    by = []
    for seed, net in trained.items():
        dest = folder / f"seed-{seed}"
        src = run / mode / dest.name
        inc = []
        pred = []
        for m, (rows, pr), val in [
            (
                D,
                evaluate(te, D, net, True),
                summary(evaluate(va, D, net, False)[0])["accuracy"],
            ),
            (M, classic, base_acc),
        ]:
            valrows.append(
                dict(method=m, profile=report.PROFILE[m], seed=seed, accuracy=val)
            )
            by.append(
                dict(
                    seed=seed,
                    split="test",
                    group="all",
                    method=m,
                    profile=report.PROFILE[m],
                    n=len(rows),
                    **summary(rows),
                )
            )
            inc.extend({k: v for k, v in r.items() if k != "votes"} for r in rows)
            pred.extend(pr)
        merged(dest / "test_incidents.csv", src / "test_incidents.csv", inc)
        merged(dest / "test_predictions.csv", src / "test_predictions.csv", pred)
        for m in OLD:
            hist = src / (m + "_history.csv")
            if hist.exists():
                shutil.copyfile(hist, dest / hist.name)
    merged(folder / "by_seed.csv", run / mode / "by_seed.csv", by)
    merged(folder / "summary.csv", run / mode / "summary.csv", aggregate(by))
    val = run / mode / "validation_accuracy.csv"
    if not val.exists():
        val = prior / "figures" / mode / "validation_accuracy.csv"
    if val.exists():
        orig = [r for r in report.read(val) if r["method"] in OLD]
        require(
            {(r["method"], int(r["seed"])) for r in orig}
            == {(m, s) for m in OLD for s in SEEDS},
            val,
        )
        table(
            folder / "validation_accuracy.csv",
            valrows + [{k: r[k] for k in valrows[0]} for r in orig],
        )
    else:
        table(folder / "new_validation.csv", valrows)
    (folder / "complete.json").write_text('{"complete":true}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--run", type=Path, default=Path("results/observe4-84g9x03x"))
    parser.add_argument("--prior", type=Path, default=Path("results/five-3c2gyk30"))
    parser.add_argument(
        "--campaign", type=Path, default=Path("campaigns_rca/stable_v5")
    )
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    timing.WIDTH, timing.STEP = 4, 2
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.check:
        return smoke()
    run = args.run.resolve()
    settings = v.read(run / "settings.json")
    require(
        settings["series"] == sha(args.campaign / "series.json")
        and settings["seeds"] == SEEDS,
        "Серия или сиды",
    )
    masks = {(r["split"], r["trial"]): r for r in report.read(run / "masks.csv")}
    parts, _ = obs.plan(args.campaign.resolve())
    require(
        [len(parts[k]) for k in ("train", "validation", "test")] == [192, 96, 96]
        and len(masks) == 384,
        "Размер выборок",
    )
    for p in settings["plan"]:
        r = masks[p["split"], p["trial"]]
        require(
            all(
                r[k] == str(p[k])
                for k in ("marker", "source", "cohort", "variant", *report.MODES)
            ),
            p["trial"],
        )
    for part, entries in parts.items():
        for _, _, info, _ in entries:
            r = masks[part, info["trial"]]
            require(
                info["marker"] == r["marker"]
                and r["source"] == info["source"]
                and not r["full"]
                and set(r["fixed"].split()) == set(obs.FIXED)
                and len(set(r["variable"].split())) == 3,
                info["trial"],
            )
    meta = dict(
        run=str(run),
        series=settings["series"],
        masks=sha(run / "masks.csv"),
        script=sha(Path(__file__)),
        seeds=SEEDS,
        models=report.PROFILE,
        torch=str(torch.__version__),
        diag=sha(Path(diag.__file__)),
    )
    if args.resume:
        out = args.resume.resolve()
        require(
            out.parent == run.parent
            and out.name.startswith("paper-models-")
            and v.read(out / "provenance.json") == meta,
            "Несовместимый запуск",
        )
    else:
        out = Path(tempfile.mkdtemp(prefix="paper-models-", dir=run.parent))
        (out / "provenance.json").write_text(json.dumps(meta, indent=2))
        shutil.copyfile(run / "masks.csv", out / "masks.csv")
    print("Результаты", out, flush=True)
    print(
        "Продолжение: python -B",
        Path(__file__).resolve(),
        "--resume",
        out,
        "--campaign",
        args.campaign.resolve(),
        "--run",
        run,
        "--prior",
        args.prior.resolve(),
        flush=True,
    )
    checked = {}
    for mode in report.MODES:
        scenario(mode, run, out, parts, masks, checked, args.prior)
    report.report(out)


if __name__ == "__main__":
    main()
