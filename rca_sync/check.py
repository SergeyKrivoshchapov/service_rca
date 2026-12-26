import local as m
import tempfile, torch, sys, pathlib, json, timing
from check import synthetic

timing.WIDTH, timing.STEP = 4, 2
torch.set_num_threads(1)
with tempfile.TemporaryDirectory() as d:
    root = pathlib.Path(d) / "data"
    info = synthetic(root, False)
    v = {}
    b, cols = m.build(root, root, info, v, True)
    for p in root.glob("*/dataset/snapshots.jsonl"):
        rows = []
        for line in p.read_text().splitlines():
            row = json.loads(line)
            row["edges"] = []
            for n in row["nodes"]:
                n["in_degree"] = 300
                n["pagerank"] = 0.44
                n["trace_activity"]["CLIENT"] = {"observed": 12345}
            rows.append(json.dumps(row))
        p.write_text("\n".join(rows))
    c, _ = m.build(root, root, info, v, False)
    torch.testing.assert_close(b.x, c.x)
    torch.testing.assert_close(b.logs, c.logs)
    assert b.links.numel() == 0 and b.attr.numel() == 0
    assert b.x.shape[0] == 18
    cases = [m.Case(info, None, {m.PROFILE: b})] * 2
    inputs, y = m.join(cases)
    for method in m.METHODS:
        model = m.Local(method, len(cols), len(v))
        logits = model(inputs)
        assert logits.shape == (2, 18)
        m.F.cross_entropy(logits, y).backward()
        model.eval()
        with torch.no_grad():
            torch.testing.assert_close(
                model(b)[0], model(inputs)[0], rtol=1e-4, atol=1e-5
            )
    print("OK", len(cols))
