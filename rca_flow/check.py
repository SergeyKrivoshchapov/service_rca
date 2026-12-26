"""Small deterministic training, batching, edge and checkpoint tests."""

from run import *
from rca_bench.data import Inputs, Case
import tempfile


def main():
    torch.set_num_threads(1)
    torch.manual_seed(7)
    schema = read(ROOT / "results/rca_ml_v2/train-jh_55i6v/schema.json")["extended"]

    def case(i):
        x = torch.randn(18, 29, len(schema["x"])) * 0.05
        x[i, :, 1:8] += 4
        t = torch.arange(29)
        links = torch.stack([t + 29 * ((i + 1) % 18), t + 29 * i])
        attr = torch.randn(29, len(schema["edge"]))
        return Case(
            {"target": i},
            None,
            {"extended": Inputs(x, links, attr, torch.arange(18)[None])},
        )

    a, b = case(0), case(1)
    m = FlowRCA(schema).eval()
    x = a.inputs["extended"]
    y = batch([a, b], "extended")[0]
    with torch.no_grad():
        assert m(y).shape == (2, 18)
        torch.testing.assert_close(m(y)[:1], m(x), atol=1e-5, rtol=1e-5)
        orig = m(x)
        assert not torch.equal(
            orig, m(Inputs(x.x, x.links.flip(0), x.attr, x.candidates))
        )
        empty = Inputs(x.x, x.links[:, :0], x.attr[:0], x.candidates)
        assert m(empty).isfinite().all()
        local = FlowRCA(schema, graph=False).eval()
        torch.testing.assert_close(local(empty), local(x))
        perm = torch.randperm(18)
        inv = perm.argsort()
        newlinks = inv[x.links // 29] * 29 + x.links % 29
        torch.testing.assert_close(
            orig, m(Inputs(x.x[perm], newlinks, x.attr, inv[x.candidates]))
        )
    model, ep, hist = fit(
        [case(i) for i in range(12)],
        [case(i) for i in range(12, 18)],
        schema,
        42,
        True,
        4,
    )
    assert hist[-1]["validation_loss"] < hist[0]["validation_loss"]
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "state.pt"
        torch.save(model.state_dict(), path)
        m.load_state_dict(torch.load(path, weights_only=True))
        torch.testing.assert_close(m(y), model(y))
    print("OK — синтетические данные")


if __name__ == "__main__":
    main()
