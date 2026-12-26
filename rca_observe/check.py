import experiment as e
from experiment import torch, Path, tempfile, v, KEY, ACTIVE, IDS
from rca_flow_v2.check import synthetic
import timing, random, gzip, json
from collections import Counter


def test():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    timing.WIDTH, timing.STEP = 4, 2
    for p, n in [("train", 6), ("validation", 3), ("test", 3)]:
        rows = [
            dict(source=s, cohort=f, trial=s + f + str(i))
            for s in ACTIVE
            for f in ("outage", "delay")
            for i in range(n)
        ]
        for seed in range(10):
            random.Random(seed).shuffle(rows)
            m = e.schedule(rows, p)
            assert all(len(set(h)) == 3 for h in m.values())
            assert Counter(x for h in m.values() for x in h) == Counter(
                {s: 6 * n for s in ACTIVE}
            )
            assert sum(r["source"] in m[r["trial"]] for r in rows) == 6 * n
        print(p, len(rows), "OK")
    with tempfile.TemporaryDirectory() as d:
        out = Path(d)
        root = out / "trial"
        info = synthetic(root, False)
        info.update(trial="trial", source="cart", cohort="delay")
        path = root / "combined/graph/spans.jsonl.gz"
        with gzip.open(path, "rt") as f:
            raw = [json.loads(line) for line in f]

        def write(poison):
            with gzip.open(path, "wt") as f:
                for r in raw:
                    if r["kind"] == "CLIENT":
                        r["peer"] = "cart:7070"
                    if poison and r["service"] == "cart":
                        r["operation"] = "forbidden"
                        r["end_ns"] += 987654
                    f.write(json.dumps(r) + "\n")

        write(False)
        voc = dict(ops={}, calls={}, logs={})
        cases = []
        for h in [(), e.FIXED, ("checkout", "frontend", "mcp")]:
            c, s, stats = e.prepare(root, root, info, h, voc, True)
            cases.append(c)
            if h == e.FIXED:
                assert stats["hidden_peer"] == 2 and stats["paired"] == 0
        for phase in ("normal", "incident"):
            log = root / "modalities" / (phase + ".jsonl.gz")
            with gzip.open(log, "rt") as f:
                entry = json.loads(f.readline())
            entry["template"] = "b" * 24
            with gzip.open(log, "wt") as f:
                f.write(json.dumps(entry) + "\n")
        write(True)
        for p in ("fine", "combined"):
            file = root / p / "dataset/snapshots.jsonl"
            rr = [json.loads(line) for line in file.read_text().splitlines()]
            for r in rr:
                for x in r["nodes"]:
                    if x["service"] == "cart":
                        x["p95_ms"] = 99999
            file.write_text("".join(json.dumps(r) + "\n" for r in rr))
        c, s, _ = e.prepare(root, root, info, e.FIXED, voc, True)
        for key in ("x", "logs", "ops", "attr", "links", "calls"):
            assert torch.equal(
                getattr(c.inputs[KEY], key), getattr(cases[1].inputs[KEY], key)
            ), key
        assert c.inputs[KEY].x.size(2) == 136
        assert not e.local(cases)[0].inputs[KEY].links.numel()
        assert "forbidden" not in voc["ops"]
        with gzip.open(path, "wt") as f:
            for r in raw:
                r.pop("peer", None)
                f.write(json.dumps(r) + "\n")
        unseen, _, stats = e.prepare(root, root, info, e.FIXED, voc, True)
        assert stats["hidden_peer"] == 0 and stats["unresolved"] == 2
        assert not (unseen.inputs[KEY].links[1] // 29 == 2).any()
        assert "b" * 24 not in voc["logs"]
        dest = out / "seed-42"
        dest.mkdir()
        for m in e.METHODS:
            e.fit(m, 42, cases, cases, s, voc, dest, 1)
        result = e.evaluate(cases, s, voc, out, [42], e.METHODS)
        assert len(result) == len(e.METHODS)
        print("OK", len(result), "моделей")


if __name__ == "__main__":
    test()
