import argparse
import json
import shutil
import statistics
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from rca import experiment as obs
from rca import ingest, report, timing
from rca.aggregate import aggregate
from rca.batching import atomic
from rca.data import Case, batch, require, sha
from rca.evaluate import table
from rca.features.schema import SERVICES
from rca.graph import rebuild
from rca.metrics import measures, ranking, summary
from rca.modalities import anomaly_events, load_log, log_features
from rca.models import diagfusion_otel as diag
from rca.models import max_deviation as md
from rca.optimization import train

ROOT = Path(__file__).resolve().parents[1]


SEEDS = [42, 43, 44]


D = "diagfusion_otel"
M = "max_deviation"
BASE_METHODS = [m for m in report.LABEL if m not in (D, M)]
A = obs.ACTIVE
N = len(SERVICES)
ids = list(obs.IDS)


def prepare(root, ref, info, hide):
    a, b = info["a"], info["b"]
    with tempfile.TemporaryDirectory() as work:
        tmp = Path(work)
        rebuild(root, tmp, a, b, hide, snapshots_only=True)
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
    atomic(ck, dict(state=net.state_dict(), seed=seed, epoch=epoch, candidates=list(A)))
    ck.with_suffix(".sha256").write_text(sha(ck))
    return net.eval()


def maximum(c):
    z = md.score(c.raw)[ids]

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
    from rca.fixture import synthetic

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
        print("OK 3 маски 16 кандидатов DiagFusion* / Max-Deviation")


def merged(path, old, rows):
    data = [r for r in report.read(old) if r["method"] in BASE_METHODS]
    require(set(r["method"] for r in data) == set(BASE_METHODS), old)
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
            ingest.verify(root, ref, done, checked)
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
        require(ingest.read(vf) == voc, "Изменился словарь")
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
        for m in BASE_METHODS:
            hist = src / (m + "_history.csv")
            if hist.exists():
                shutil.copyfile(hist, dest / hist.name)
    merged(folder / "by_seed.csv", run / mode / "by_seed.csv", by)
    merged(folder / "summary.csv", run / mode / "summary.csv", aggregate(by))
    val = run / mode / "validation_accuracy.csv"
    if not val.exists():
        val = prior / "figures" / mode / "validation_accuracy.csv"
    if val.exists():
        orig = [r for r in report.read(val) if r["method"] in BASE_METHODS]
        require(
            {(r["method"], int(r["seed"])) for r in orig}
            == {(m, s) for m in BASE_METHODS for s in SEEDS},
            val,
        )
        table(
            folder / "validation_accuracy.csv",
            valrows + [{k: r[k] for k in valrows[0]} for r in orig],
        )
    else:
        table(folder / "new_validation.csv", valrows)
    (folder / "complete.json").write_text('{"complete":true}')


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--run", type=Path, default=Path("results/observe4-84g9x03x"))
    parser.add_argument("--prior", type=Path, default=Path("results/five-3c2gyk30"))
    parser.add_argument(
        "--campaign", type=Path, default=Path("campaigns_rca/stable_v5")
    )
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args(argv)
    timing.WIDTH, timing.STEP = 4, 2
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.check:
        return smoke()
    run = args.run.resolve()
    settings = ingest.read(run / "settings.json")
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
            and ingest.read(out / "provenance.json") == meta,
            "Несовместимый запуск",
        )
    else:
        out = Path(tempfile.mkdtemp(prefix="paper-models-", dir=run.parent))
        (out / "provenance.json").write_text(json.dumps(meta, indent=2))
        shutil.copyfile(run / "masks.csv", out / "masks.csv")
    print("Результаты", out, flush=True)
    print(
        "Продолжение: python -B",
        "-m rca.baselines",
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
