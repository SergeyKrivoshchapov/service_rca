import sys, csv, tempfile, json, argparse
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "rca_ml_v2"), str(ROOT / "rca_flow")]
from model import FlowRCA
import ingest, timing
from ingest import sha, read, POLICY
from rca_bench.net import Ranker
from rca_bench.data import batch, SERVICES, require
from rca_bench.evaluate import save_json, table
from mask import Projection, plan
from analysis import report, methods


def models(a, old, schema, rows):
    nets = []
    hashes = {}
    for m in methods:
        flow = m.startswith("flow_")
        folder = {"flow_rca": a.flow, "flow_local": a.local}.get(m, a.train)
        if flow:
            cfg = read(folder / "run.json")
            require(
                cfg["method"] == m
                and cfg["policy"] == POLICY
                and cfg["series"] == old["series"]
                and cfg["seeds"] == old["seeds"]
                and read(folder / "schema.json") == schema
                and cfg["model_hash"] == sha(ROOT / "rca_flow/model.py"),
                str(folder),
            )
        for seed in old["seeds"]:
            sub = f"seed-{seed}"
            path = folder / sub / ("model.pt" if flow else m + "-extended.pt")
            hashes[str(path)] = sha(path)
            if not flow:
                require(
                    hashes[str(path)] == old["files"][str(path.relative_to(folder))],
                    str(path),
                )
            ck = torch.load(path, map_location="cpu", weights_only=True)
            if flow:
                require(ck["graph"] == (m == "flow_rca"), str(path))
                net = FlowRCA(schema, graph=ck["graph"])
            else:
                require(ck["config"]["method"] == m, str(path))
                net = Ranker(**ck["config"])
            net.load_state_dict(ck["state"])
            ref = (folder if flow else a.test) / sub / "test_incidents.csv"
            hashes[str(ref)] = sha(ref)
            with ref.open() as f:
                saved = {
                    r["trial"]: r
                    for r in csv.DictReader(f)
                    if r["method"] == m and r["profile"] == "extended"
                }
            require(set(saved) == {r["trial"] for r in rows}, str(ref))
            nets.append((net.eval(), saved, m, seed))
    return nets, hashes


@torch.inference_mode()
def infer(nets, x):
    return np.stack([net(x).numpy() for net, *_ in nets], axis=1).reshape(
        len(x.candidates), len(methods), -1, len(SERVICES)
    )


def grouped(nets, cases):
    groups = {}
    for i, c in enumerate(cases):
        groups.setdefault(bool(c.inputs["extended"].links.numel()), []).append(i)
    result = [None] * len(cases)
    for ids in groups.values():
        y = infer(nets, batch([cases[i] for i in ids], "extended")[0])
        for i, v in zip(ids, y):
            result[i] = v
    return np.stack(result)


def check(nets, pred, r):
    require(np.isfinite(pred).all(), "NaN")
    for (_, refs, m, s), v in zip(nets, pred.reshape(-1, len(SERVICES))):
        y = v[r["target"]]
        n = (v > y).sum()
        t = (v == y).sum()
        ref = refs[r["trial"]]
        require(
            ref["source"] == r["source"]
            and np.isclose(n + (t + 1) / 2, float(ref["rank"]))
            and np.isclose((n == 0) / t, float(ref["accuracy"])),
            f"Контрольный прогноз отличается {m} {s} {r['trial']}",
        )


def main():
    p = argparse.ArgumentParser()
    for k, v in dict(
        train="results/rca_ml_v2/train-jh_55i6v",
        test="results/rca_ml_v2/test-cvdga4hr",
        flow="results/flow-at7rlyw6",
        local="results/flow-j269717m",
        campaign="campaigns_rca/stable_v5",
    ).items():
        p.add_argument("--" + k, type=Path, default=ROOT / v)
    p.add_argument("--cache", type=Path)
    p.add_argument("--resume", type=Path)
    p.add_argument("--cycles", type=int, default=1)
    p.add_argument("--batch", type=int, default=6)
    p.add_argument("--cache-only", action="store_true")
    a = p.parse_args()
    require(a.cycles >= 1 and a.batch >= 1, "Проверьте cycles и batch")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    timing.WIDTH, timing.STEP = 4, 2
    old = read(a.train / "run.json")
    spec = read(a.test / "run.json")
    require(
        old["feature_policy"] == POLICY
        and old["action"] == "train"
        and spec["action"] == "test"
        and old["seeds"] == [42, 43, 44]
        and list(SERVICES) == old["candidates"],
        "Нужны чистые веса extended и test",
    )
    for k in ("feature_policy", "seeds", "series", "version", "candidates"):
        require(old[k] == spec[k], k)
    for folder, cfg in [(a.train, old), (a.test, spec)]:
        for f in ("index.json", "schema.json"):
            require(sha(folder / f) == cfg["files"][f], str(folder / f))
    idx = read(a.test / "index.json")
    rows = idx[324:]
    require(
        idx[:324] == read(a.train / "index.json")
        and len(rows) == 108
        and len({r["marker"] for r in idx}) == 432
        and all(
            r["split"] == "test" and SERVICES[r["target"]] == r["source"] for r in rows
        ),
        "Разбиение test",
    )
    schema = read(a.test / "schema.json")["extended"]
    require(schema == read(a.train / "schema.json")["extended"], "Схема")
    nets, hashes = models(a, old, schema, rows)
    raw = None
    if not a.cache_only:
        require(sha(a.campaign / "series.json") == old["series"], "Серия")
        raw = list(ingest.manifest(a.campaign, "test"))
        require([r[2] for r in raw] == rows, "Исходные опыты изменены")
    cache = a.cache or a.train.parent / ("cache-" + old["version"][:16])
    cfg = dict(
        analysis="rca_robust_v1",
        methods=methods,
        seeds=old["seeds"],
        candidates=list(SERVICES),
        files=hashes,
        index=spec["files"]["index.json"],
        mode="cache" if a.cache_only else "client",
        cycles=a.cycles,
        batch=a.batch,
        torch=str(torch.__version__),
        numpy=np.__version__,
        code={f.name: sha(f) for f in Path(__file__).parent.glob("*.py")},
    )
    out = a.resume or Path(tempfile.mkdtemp(prefix="robust-", dir=ROOT / "results"))
    if a.resume:
        require(
            out.resolve().parent == (ROOT / "results").resolve()
            and out.name.startswith("robust-")
            and read(out / "config.json") == cfg,
            "Параметры продолжения отличаются",
        )
    else:
        save_json(out / "config.json", cfg)
    print("Результаты", out, flush=True)
    parts = out / "parts"
    parts.mkdir(exist_ok=True)
    results = []
    plans = []
    checked = {}
    for i, r in enumerate(rows):
        dest = parts / f"{i+1:04}.npz"
        masks = list(plan(i, r["target"], a.cycles))
        plans.append(masks)
        if dest.exists():
            with np.load(dest, allow_pickle=False) as z:
                require(z["marker"].item() == r["marker"], str(dest))
                scores = z["scores"]
        else:
            root = None
            if raw:
                root, ref, _, done = raw[i]
                ingest.verify(root, ref, done, checked)
            f = cache / (r["marker"] + ".npz")
            if f.exists() and f.with_suffix(".sha256").exists():
                require(sha(f) == f.with_suffix(".sha256").read_text().strip(), str(f))
            elif root:
                with tempfile.TemporaryDirectory(dir=out) as tmp:
                    f = Path(tmp) / "case.npz"
                    ingest.build(root, ref, r, f)
                    proj = prepare(f, r, schema, root)
                f = None
            else:
                raise FileNotFoundError(f)
            if f:
                proj = prepare(f, r, schema, root)
            base = infer(nets, proj.x)
            check(nets, base[0], r)
            chunks = [base]
            for j in range(1, len(masks), a.batch):
                cases = [
                    SimpleNamespace(
                        info=dict(target=0), inputs={"extended": proj.project(k, h)}
                    )
                    for k, _, h in masks[j : j + a.batch]
                ]
                chunks.append(grouped(nets, cases))
            scores = np.concatenate(chunks)
            require(np.isfinite(scores).all(), str(dest))
            tmp = dest.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, scores=scores, marker=r["marker"])
            tmp.replace(dest)
        require(
            scores.shape == (len(masks), 8, 3, 18) and np.isfinite(scores).all(),
            str(dest),
        )
        check(nets, scores[0], r)
        results.append(scores)
        if i == 0 or (i + 1) % 6 == 0:
            print(f"{i+1}/108", flush=True)
    report(out, rows, plans, np.stack(results), old["seeds"], cfg["mode"])
    print("Готово", out / "report.html")


def prepare(f, r, schema, root):
    case, s, _ = ingest.loadcase(f, r)
    require(s["extended"] == schema, str(f))
    with np.load(f, allow_pickle=False) as z:
        return Projection(case.inputs["extended"], z, schema, root, r)


if __name__ == "__main__":
    main()
