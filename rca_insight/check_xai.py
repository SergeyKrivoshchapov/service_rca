import paths
import torch, json
from explain import explain, explain_case
from rca_bench.models import NETWORKS
from rca_bench.net import Ranker
from rca_bench.data import Inputs
from rca_bench.metrics import ranking
from protocol import SERVICES
from types import SimpleNamespace

torch.set_num_threads(1)
torch.manual_seed(4)


class Linear(torch.nn.Module):
    def forward(self, b):
        return (b.x[..., 0].sum(1) * 2)[b.candidates]


def test():
    b = Inputs(
        torch.tensor([[[2.0]], [[0.5]]]),
        torch.empty((2, 0), dtype=torch.long),
        torch.empty(0, 0),
        torch.arange(2)[None],
    )
    result = explain([Linear()], b, ["a", "b"], ["X"], [], ranking(["a", "b"], [4, 1]))
    assert (
        result["gap"] == 3
        and result["nodes"] == [("a", 4.0), ("b", -1.0)]
        and result["residual"] == 0
    )
    count = 0
    for p, w, e in [("extended", 230, 26), ("red", 3, 0), ("events", 10, 0)]:
        T = 1 if p == "events" else 29
        l = torch.arange(T)
        links = torch.stack(
            [torch.cat([l, l + T, l + 2 * T]), torch.cat([l + T, l + 2 * T, l])]
        )
        x = torch.randn(18, T, w)
        b = Inputs(x, links, torch.rand(T * 3, e), torch.arange(18)[None])
        fields = [str(i) for i in range(w)]
        for method in (NETWORKS if T > 1 else ["diagfusion_otel"]):
            models = [Ranker(method, w, e, 16).eval() for _ in range(3)]
            with torch.inference_mode():
                b = Inputs(*(t.clone() for t in vars(b).values()))
                scores = torch.stack([m(b)[0] for m in models]).mean(0)
            key = method + "/" + p
            obj = SimpleNamespace(
                schema={p: dict(x=fields, edge=[str(i) for i in range(e)])},
                vocab={"words": fields},
                models={(method, p): models},
            )
            rec = (
                SimpleNamespace(inputs={p: b}),
                list(SERVICES),
                {key: ranking(SERVICES, scores.tolist())},
            )
            out = explain_case(obj, rec, key)
            json.dumps(out, allow_nan=False)
            assert all(v.grad is None for m in models for v in m.parameters())
            assert out["first"] == SERVICES[int(scores.argmax())]
            assert len(out["timeline"]) == (T if T > 1 else 0)
            assert (
                abs(
                    sum(z for k, z in out["groups"])
                    - sum(z for k, z in out["features"])
                )
                < 1e-4
            )
            print(key, "OK")
            count += 1
    assert count == 13


if __name__ == "__main__":
    test()
