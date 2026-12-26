import main as a
from rca_flow_v2.check import synthetic
import torch, tempfile, timing
from pathlib import Path
from missing import columns


def test():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    timing.WIDTH, timing.STEP = 4, 2
    voc = dict(logs={}, calls={}, ops={})
    with tempfile.TemporaryDirectory() as d:
        out = Path(d)
        cs = []
        for i in range(4):
            root = out / str(i)
            info = synthetic(root, False)
            info.update(
                trial=str(i),
                split=".",
                source="cart",
                signal="True",
                status="captured",
                scenario="cart.delay",
                variant="50ms",
                block=i,
                cohort=["outage", "delay"][i % 2],
            )
            b, s, _ = a.v.prepare(root, root, info, voc, i == 0)
            c = a.v.Case(info, None, {a.KEY: b})
            a.attach(c, out, s)
            cs.append(c)

        for i, c in enumerate(cs):
            for k in [4, 8, 12]:
                assert all(
                    sum(
                        j in h
                        for kind, r, h in a.plan(i, 1)
                        if kind == "loss" and len(h) == k
                    )
                    == k // 4
                    for j in a.IDS
                )
        hidden = [2]
        import copy

        c = cs[0]
        b = c.inputs[a.KEY]
        z = a.mask_case(c, s, "metrics", hidden).inputs[a.KEY]
        red = columns(tuple(s["x"]), tuple(s["edge"]))[0]
        assert not z.x[2, :, red].any() and torch.equal(z.x[0], b.x[0])
        z = a.mask_case(c, s, "loss", hidden).inputs[a.KEY]
        other = copy.deepcopy(c)
        u = other.inputs[a.KEY]
        u.x[2] = 1234
        u.calls.fill_(100)
        u.logs[u.logs[:, 0].long() // 29 == 2, 1:] = 777
        u.attr[(u.links // 29 == 2).any(0)] = 888
        alt = a.mask_case(other, s, "loss", hidden).inputs[a.KEY]
        assert not (z.links[0] // 29 == 2).any()
        for k in ("x", "links", "attr", "logs", "ops", "calls"):
            assert torch.equal(getattr(z, k), getattr(alt, k)), k
        nets = {}
        for m in ["flow_v3", "flow_v3_local", "flow_v3_one", "mlp_aug"]:
            a.fit(m, 42, cs, a.validation(cs, s), s, voc, out, 2)
            net = a.model(m, s, voc)
            net.load_state_dict(
                torch.load(out / (m + ".pt"), weights_only=True)["state"]
            )
            nets[42, m] = net.eval()
            assert torch.allclose(
                net(z),
                net(a.v.join([a.mask_case(c, s, "loss", hidden), c])[0])[:1],
                atol=1e-5,
            )
        for m in a.REF:
            nets[42, m] = a.v.Network(m, s, voc, 24).eval()
        import contextlib, io

        with contextlib.redirect_stdout(io.StringIO()):
            a.evaluate(nets, cs, s, 1, out)
        assert len(a.v.read_csv(out / "incidents.csv")) == 4 * 34 * len(nets)
        print("OK")


if __name__ == "__main__":
    test()
