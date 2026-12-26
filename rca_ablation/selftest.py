import main as a
from rca_flow_v2.check import synthetic
from types import SimpleNamespace
import tempfile, torch, copy, timing
from pathlib import Path


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    timing.WIDTH, timing.STEP = 4, 2
    with tempfile.TemporaryDirectory() as d:
        out = Path(d)
        vocab = dict(ops={}, calls={}, logs={})
        cs = []
        for i in range(2):
            root = out / str(i)
            info = synthetic(root, False)
            info.update(
                trial=str(i),
                source="cart",
                signal="True",
                status="captured",
                scenario="cart.delay",
                variant="50ms",
                block=i,
            )
            b, s, _ = a.v.prepare(root, root, info, vocab, i == 0)
            cs.append(a.Case(info, None, {a.FULL: b}))
        opts = SimpleNamespace(
            epochs=1,
            batch=2,
            lr=0.002,
            hidden=24,
            patience=10,
            lambda_fault=0.2,
            lambda_rank=0.15,
        )
        rows, details, preds = [], [], []
        meta = {c.info["trial"]: c.info for c in cs}
        for p in (a.RAW, a.SAME):
            cases = [a.project(c, s, p) for c in cs]
            z = cases[0].inputs[a.FULL]
            mod = copy.deepcopy(cs[0])
            b = mod.inputs[a.FULL]
            if p == a.RAW:
                assert (
                    not z.calls.numel()
                    and torch.equal(z.attr, b.attr)
                    and torch.equal(z.links, b.links)
                )
                b.x[:, :, [i for i in range(b.x.size(-1)) if i not in a.select(s)]] = 99
                b.calls.fill_(3)
            else:
                assert (
                    torch.equal(z.x, b.x[:18]) and not z.attr.any() and not z.ops.any()
                )
                assert z.links.size(1) == 18 * 17 * 29
                b.attr.fill_(7)
                b.ops.fill_(2)
                b.links.zero_()
            other = a.project(mod, s, p).inputs[a.FULL]
            for k in ("x", "links", "attr", "ops", "calls", "logs"):
                assert torch.equal(getattr(z, k), getattr(other, k)), k
            schema = a.layout(s, p)
            print(p, len(schema["x"]))
            for m in a.GRAPH:
                a.v.fit(m, 42, cases, cases, schema, vocab, out, opts)
                net = a.v.restore(out / (m + ".pt"), schema, vocab)
                with torch.no_grad():
                    assert torch.equal(net(z), net(other))
                    assert torch.allclose(
                        net(z), net(a.v.join(cases)[0])[:1], atol=1e-5
                    )
        for seed in a.v.SEEDS:
            for p, methods in [
                (a.RAW, a.GRAPH),
                (a.SAME, a.GRAPH),
                (a.FULL, a.GRAPH + a.PLAIN),
                ("local_only", a.PLAIN),
            ]:
                for m in methods:
                    a.measure(
                        seed,
                        (m, p),
                        [
                            (dict(c.info, ms=1), {x: 0.0 for x in a.SERVICES})
                            for c in cs
                        ],
                        meta,
                        rows,
                        details,
                        preds,
                    )
        assert all(r["accuracy"] == 1 / 16 for r in rows)
        assert all(r["accuracy_pp"] == 0 for r in a.paired(details, meta))
        import contextlib, io

        with contextlib.redirect_stdout(io.StringIO()):
            a.report(out, rows, details, preds, meta)
        assert len(list(a.rs.readrows(out / "summary.csv"))) == 24 * 3
    print("OK")


if __name__ == "__main__":
    main()
