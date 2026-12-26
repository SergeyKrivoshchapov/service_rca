"""One independent training per seed. Evaluate only after freezing checkpoints."""

import argparse, csv, json, random, sys, tempfile, hashlib
from pathlib import Path
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "rca_ml_v2"))
from ingest import dataset, read, sha, loadcase
from rca_bench.data import batch, SERVICES
from rca_bench.evaluate import evaluate, save_json, table, display
from rca_features.policy import POLICY
from aggregate import aggregate
from model import FlowRCA


def fit(train, val, schema, seed, graph, epochs):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = FlowRCA(schema, graph=graph)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
    best = float("inf")
    history = []
    indices = list(range(len(train)))
    for epoch in range(1, epochs + 1):
        model.train()
        rng.shuffle(indices)
        for start in range(0, len(indices), 12):
            x, y = batch([train[i] for i in indices[start : start + 12]], "extended")
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
        model.eval()
        with torch.no_grad():
            total = 0.0
            for j in range(0, len(val), 12):
                x, y = batch(val[j : j + 12], "extended")
                total += F.cross_entropy(model(x), y, reduction="sum").item()
        value = total / len(val)
        history.append(dict(epoch=epoch, validation_loss=value))
        if value < best:
            chosen = epoch
            best = value
            state = {k: v.clone() for k, v in model.state_dict().items()}
        if epoch == 1 or epoch % 5 == 0:
            print(seed, epoch, round(value, 5), flush=True)
        if epoch - chosen >= 10:
            break
    model.load_state_dict(state)
    return model.eval(), chosen, history


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--train", type=Path, default=ROOT / "results/rca_ml_v2/train-jh_55i6v"
    )
    p.add_argument(
        "--test", type=Path, default=ROOT / "results/rca_ml_v2/test-cvdga4hr"
    )
    p.add_argument("--campaign", type=Path, default=ROOT / "campaigns_rca/stable_v5")
    p.add_argument("--cache", type=Path)
    p.add_argument("--no-graph", action="store_true")
    p.add_argument("--validation-only", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    old = read(a.train / "run.json")
    if old["feature_policy"] != POLICY or old["action"] != "train":
        raise ValueError("Нужен train без k6")
    cache = a.cache or a.train.parent / ("cache-" + old["version"][:16])
    out = Path(tempfile.mkdtemp(prefix="flow-", dir=a.train.parent.parent))
    print("Результаты", out, flush=True)
    name = "flow_local" if a.no_graph else "flow_rca"

    def load(folder, parts, prior):
        spec = read(folder / "run.json")
        if any(
            spec[k] != old[k]
            for k in ("feature_policy", "version", "series", "seeds", "candidates")
        ):
            raise ValueError("Несовместимые серии")
        for f in ["index.json", "schema.json"]:
            if sha(folder / f) != spec["files"][f]:
                raise ValueError(f)
        records = read(folder / "index.json")
        if records[: len(prior)] != prior:
            raise ValueError("Разные разбиения")
        rows = records[len(prior) :]
        expected = read(folder / "schema.json")
        sets = {k: [] for k in parts}
        for r in rows:
            part = r["split"]
            f = cache / (r["marker"] + ".npz")
            digest = f.with_suffix(".sha256")
            if not f.exists() or not digest.exists():
                if not (a.campaign / "series.json").exists():
                    raise FileNotFoundError(
                        f"Нет {f} и исходной серии. Укажите --cache или --campaign"
                    )
                if sha(a.campaign / "series.json") != old["series"]:
                    raise ValueError("Серия изменилась")
                new = out / "cache"
                new.mkdir(exist_ok=True)
                sets, schema, _, idx = dataset(a.campaign, parts, new, prior)
                if idx != records or schema != expected:
                    raise ValueError("Данные отличаются")
                break
            if sha(f) != digest.read_text().strip():
                raise ValueError(f)
            c, schema, _ = loadcase(f, r)
            if schema != expected:
                raise ValueError("Схема изменилась")
            sets[part].append(c)
        for k, g in sets.items():
            if len(g) != (216 if k == "train" else 108):
                raise ValueError(k)
        return sets, expected["extended"], records

    sets, schema, records = load(a.train, ["train", "validation"], [])
    save_json(out / "schema.json", schema)
    save_json(
        out / "run.json",
        dict(
            method=name,
            seeds=old["seeds"],
            series=old["series"],
            policy=POLICY,
            model_hash=sha(Path(__file__).with_name("model.py")),
            trainer_hash=sha(Path(__file__)),
            torch=str(torch.__version__),
            epochs=60,
            patience=10,
        ),
    )

    def report(part, cases):
        rows = []
        for seed in old["seeds"]:
            dest = out / f"seed-{seed}"
            model = FlowRCA(schema, graph=not a.no_graph)
            model.load_state_dict(
                torch.load(dest / "model.pt", map_location="cpu", weights_only=True)[
                    "state"
                ]
            )
            results = evaluate(
                part, cases, {(name, "extended"): model.eval()}, dest, 5, False
            )
            rows.extend(dict(seed=seed, **r) for r in results)
        totals = aggregate(rows)
        table(out / f"{part}_by_seed.csv", rows)
        table(out / f"{part}_summary.csv", totals)
        for r in totals:
            display(part, r["group"], [r])
        return totals

    for seed in old["seeds"]:
        dest = out / f"seed-{seed}"
        dest.mkdir()
        model, ep, hist = fit(
            sets["train"], sets["validation"], schema, seed, not a.no_graph, 60
        )
        torch.save(
            dict(state=model.state_dict(), epoch=ep, graph=not a.no_graph),
            dest / "model.pt",
        )
        table(dest / "loss.csv", hist)
    report("validation", sets["validation"])
    if a.validation_only:
        return
    del sets
    test, s, idx = load(a.test, ["test"], records)
    if s != schema:
        raise ValueError("Схема test отличается")
    totals = report("test", test["test"])
    with (a.test / "summary.csv").open() as f:
        base = [
            r
            for r in csv.DictReader(f)
            if r["profile"] == "extended" and r["group"] == "all"
        ]
    if len(base) != 6:
        raise ValueError("Нет шести бейзлайнов")
    score = next(r["accuracy"] for r in totals if r["group"] == "all")
    for r in sorted(base, key=lambda r: -float(r["accuracy"])):
        print(
            r["method"],
            f"{float(r['accuracy']):.2%}",
            "разница",
            f"{100*(score-float(r['accuracy'])):+.2f} п.п.",
        )
    print(out)
    from compare import compare

    compare(out, a.test)


if __name__ == "__main__":
    main()
