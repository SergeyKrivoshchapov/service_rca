import paths
import sys, json, hashlib, tempfile, contextlib, time, traceback
from pathlib import Path
import timing as tm
from snapshot import materialize, graph
import ingest, torch
from rca_features.policy import POLICY
import threading
from explain import explain_case
from rca_bench.models import ALGORITHMS, NETWORKS, diagfusion_otel as diag
from rca_bench.net import Ranker, classic
from rca_bench.metrics import ranking
from protocol import SERVICES

torch.set_num_threads(1)


class Predictor:
    def __init__(self, folder):
        run = ingest.read(folder / "run.json")
        version = hashlib.sha256(
            b"".join(p.read_bytes() for p in sorted(paths.ML.glob("**/*.py")))
        ).hexdigest()
        if (
            run["action"] != "train"
            or run.get("feature_policy") != POLICY
            or run["version"] != version
            or tuple(run["candidates"]) != SERVICES
        ):
            raise ValueError(
                "Требуются веса rca_ml_v2 без k6 текущей версии"
            )

        def checked(key):
            p = folder / key
            if ingest.sha(p) != run["files"][key]:
                raise ValueError("Нарушена контрольная сумма " + key)
            return p

        self.vocab = ingest.read(checked("vocab.json"))
        self.schema = ingest.read(checked("schema.json"))
        self.recent = {}
        self.models = {}
        for profile in [*run["profiles"], "events"]:
            for method in (["diagfusion_otel"] if profile == "events" else NETWORKS):
                models = []
                for seed in run["seeds"]:
                    p = checked(f"seed-{seed}/{method}-{profile}.pt")
                    ck = torch.load(p, map_location="cpu", weights_only=True)
                    m = Ranker(**ck["config"])
                    m.load_state_dict(ck["state"])
                    models.append(m.eval())
                self.models[method, profile] = models

    @torch.inference_mode()
    def score(self, c):
        diag.encode(c, self.vocab)
        results = {}

        def add(key, t):
            results[key] = ranking(SERVICES, t.tolist())

        for method, (profile, _) in ALGORITHMS.items():
            add(method, classic(method, c.raw))
        for (method, profile), models in self.models.items():
            x = c.inputs[profile]
            add(method + "/" + profile, torch.stack([m(x)[0] for m in models]).mean(0))
        return results

    def snapshot(self, folder, a, b):
        if b < a + 120:
            raise ValueError("Пересечение нормы и текущего окна")
        with tempfile.TemporaryDirectory(dir=folder) as temp:
            root = Path(temp) / "sample"
            tm.select(True)
            graph.render = lambda folder, observed, nodes, warnings: len(observed)
            quality = materialize(root, folder, a, {"live": True}, b, b + 60, root)
            tm.WIDTH, tm.STEP = 4, 2
            f = root / "live.npz"
            ingest.build(root, root, dict(a=a, b=b), f)
            c, schema, cov = ingest.loadcase(f, {})
            if schema != self.schema:
                raise ValueError("Схема признаков отличается от обучения")
            with ingest.np.load(f, allow_pickle=False) as d:
                names = d["names"].tolist()
                edges = sorted(
                    {
                        (str(x[0]), str(x[1]), str(x[3]))
                        for x in d["edge_keys"]
                        if x[0] in SERVICES and x[1] in SERVICES and x[0] != x[1]
                    }
                )
            results = self.score(c)
            self.recent[b + 60] = (c, names, results)
            while len(self.recent) > 3:
                self.recent.pop(next(iter(self.recent)))
            return dict(
                results=results,
                edges=edges,
                end=b + 60,
                issues=quality["issues"],
                gaps=cov["gaps4"] + cov["gaps20"],
            )


writer = threading.Lock()


def send(**row):
    with writer:
        print(json.dumps(row, allow_nan=False), file=sys.__stdout__, flush=True)


def answer(req, record):
    try:
        if record is None:
            raise ValueError("Окно устарело. Повторите расчёт для свежих данных.")
        result = explain_case(model, record, req["model"])
        send(explanation=req, analysis=result)
    except Exception as e:
        traceback.print_exc()
        send(explanation=req, error=str(e))


if __name__ == "__main__":
    try:
        model = Predictor(Path(sys.argv[1]))
        send(ready=True)
        for line in sys.stdin:
            try:
                cmd = json.loads(line)
                if isinstance(cmd, dict):
                    threading.Thread(
                        target=answer,
                        args=(cmd, model.recent.get(cmd["end"])),
                        daemon=True,
                    ).start()
                    continue
                a, b = cmd
                with contextlib.redirect_stdout(sys.stderr):
                    row = model.snapshot(Path(sys.argv[2]), a, b)
                send(**row)
            except Exception as exc:
                traceback.print_exc()
                send(error=str(exc))
    except Exception as exc:
        traceback.print_exc()
        send(fatal=str(exc))
