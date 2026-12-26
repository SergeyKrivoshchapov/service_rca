from pathlib import Path
from unittest.mock import patch
from tempfile import TemporaryDirectory
import unittest, os, gzip, threading, io
from contextlib import redirect_stdout
import run, stream, cluster, offline, relay, protocol
from capture import dump, load
from dataclasses import asdict
import jaeger_graph as g
from otel_rca_v2 import iso
from control import HTTP, Request
from http.server import ThreadingHTTPServer

T = 1797370000


def pods():
    return {
        s + "-a-b": dict(
            ready=True,
            uid=s,
            node="node",
            namespace="otel-demo",
            restarts=0,
            containers=[s],
        )
        for s in protocol.SERVICES
    }


def data(folder, a, z):
    state = pods()

    def emit(kind, rows):
        stream.write(folder, kind, a, z, rows)

    emit(
        "pods",
        [
            dict(
                t=t,
                pods=state,
                resources={k: dict(cpu_nanocores=1, memory_bytes=50) for k in state},
            )
            for t in range(a + 1, z, 2)
        ],
    )
    emit(
        "logs",
        [
            dict(
                t=t,
                time_ns=t * 10**9,
                service="cart",
                severity="WARN",
                uid="cart",
                pod="cart-a-b",
                container="cart",
                template="0" * 24,
            )
            for t in range(a + 1, z, 3)
        ],
    )
    emit(
        "metrics",
        [
            dict(
                t=t,
                window_end_utc=iso(t),
                service="cart",
                error_fraction=0,
                requests_per_second=10,
                p50_ms=1,
                p95_ms=(40 if z - a == 60 else 2),
                p99_ms=50,
            )
            for t in range(a + 1, z + 1)
        ],
    )
    emit("metrics4", list(stream.read(folder, "metrics", a + 1, z + 1)))
    emit(
        "k6",
        [
            dict(
                t=t,
                metric="http_req_duration",
                value=3,
                code=200,
                scenario="mcp",
                name="mcp",
            )
            for t in range(a, z)
        ],
    )
    spans = []
    for t in range(a + 1, z, 1):
        for i, s in enumerate(["frontend", "cart"]):
            obj = g.Span(
                str(t),
                str(i + 1),
                "1" if i else "",
                s,
                "SERVER" if i else "CLIENT",
                "get",
                t * 10**9 - (80000000 if z - a == 60 and t % 2 else 2000000) + i,
                t * 10**9 - i,
                "OK",
                (),
                "",
                "",
                "",
                "",
                "",
            )
            spans.append(dict(t=t, **asdict(obj)))
    emit("spans", spans)


def simulate(base, quick=True):
    jobs = run.plan(quick)
    run.setup_plan(base, jobs, cluster.RATES)
    folder = base / "sessions" / "1"
    stream.init(folder)
    t = T
    for p, items in jobs.items():
        prev = 0
        for i, j in enumerate(items, 1):
            if j["block"] != prev:
                prev = j["block"]
                a = t
                data(folder, a, a + 120)
                t += 122
            data(folder, t, t + 60)
            data(folder, t + 62, t + 92)
            parent = base / p / f"{i:04d}"
            dump(
                parent / "record.json",
                dict(
                    session="1",
                    reference="reference-" + str(a),
                    a=a,
                    b=t,
                    c=t + 62,
                    id=i,
                    job=j,
                    split=p,
                ),
            )
            t += 94
    with patch.object(g, "render", return_value=1):
        offline.build(base)
    assert not run.pending(base, jobs)


class Test(unittest.TestCase):
    def test_environment_lock(self):
        names = set(protocol.SERVICES) | {
            "kafka",
            "astronomy-db",
            "valkey-cart",
            "load-generator",
            "prometheus",
            "jaeger",
            "otel-collector",
        }
        current = {s + "-a-b": dict(images=["x"]) for s in names}
        with TemporaryDirectory() as tmp:
            args = (Path(tmp), "namespace", [{"old": "original"}], current)
            run.bind_environment(*args)
            run.bind_environment(*args)
            current["ad-a-b"]["images"] = ["y"]
            with self.assertRaises(RuntimeError):
                run.bind_environment(*args)

    def test_gap(self):
        for ts, ok in [
            ([1, 5, 9], True),
            ([1, 5.01, 9], False),
            ([5, 8], False),
            ([1, 4], False),
        ]:
            with patch.object(stream, "read", return_value=[dict(t=t) for t in ts]):
                if ok:
                    self.assertEqual(run.quality.check_pods(None, 0, 10), 4)
                else:
                    with self.assertRaises(run.quality.Incomplete):
                        run.quality.check_pods(None, 0, 10)

    def test_roundtrip(self):
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            base = Path(tmp)
            simulate(base)
            self.assertEqual(
                len((base / "train/dataset.jsonl").read_text().splitlines()), 57
            )
            self.assertEqual(load(base / "quality.json")["scope"], "pilot")
            self.assertTrue(load(base / "quality.json")["complete"])
            parent = base / "train/0001"
            root = parent / load(parent / "done.json")["trial"]
            self.assertEqual(
                load(root / "audit.json")["windows"],
                dict(normal=21, incident=9, recovery=3),
            )
            self.assertEqual(
                load(root / "fine/dataset/quality.json")["windows"],
                dict(normal=59, incident=29, recovery=14),
            )
            offline.build(base)
            (root / "metrics.csv").write_text("broken")
            with self.assertRaises(RuntimeError):
                offline.build(base)

    def test_plan(self):
        for k, items in run.plan(False).items():
            self.assertEqual(len(items), protocol.COUNTS[k] * 36)
            for s in protocol.SERVICES:
                for f in protocol.FAULTS:
                    self.assertEqual(
                        sum(j["source"] == s and j["cohort"] == f for j in items),
                        protocol.COUNTS[k],
                    )
            for i in range(0, len(items), 18):
                self.assertEqual(
                    {j["source"] for j in items[i : i + 18]}, set(protocol.SERVICES)
                )

    def test_counters(self):
        import cgroups

        meter = cgroups.Counters()
        meter.paths = ["test"]
        resources = {}
        with (
            patch.object(
                cgroups.subprocess,
                "check_output",
                side_effect=["cart 1000 130 10", "cart 51000 140 20"],
            ),
            patch.object(cgroups.time, "monotonic", side_effect=[11, 12]),
        ):
            meter.sample(pods(), resources)
            meter.sample(pods(), resources)
        self.assertEqual(resources["cart-a-b"]["cpu_nanocores"], 50_000_000)
        self.assertEqual(resources["cart-a-b"]["memory_bytes"], 120)

    def test_lanes(self):
        plans = [run.plan(False, i) for i in range(1, 5)]
        for p in protocol.PARTS:
            keys = [
                (j["source"], j["cohort"], j["repeat"])
                for plan in plans
                for j in plan[p]
            ]
            self.assertEqual(len(set(keys)), 36 * protocol.COUNTS[p])
            self.assertEqual(len(keys), len(set(keys)))
        for p, jobs in run.plan(False).items():
            for service in protocol.SERVICES:
                self.assertEqual(
                    {
                        j["variant"]
                        for j in jobs
                        if j["source"] == service and j["cohort"] == "delay"
                    },
                    set(protocol.DELAYS),
                )

    def test_guard(self):
        with (
            patch.object(
                cluster, "get", return_value={"metadata": {"annotations": {}}}
            ),
            patch.object(cluster, "command") as cmd,
        ):
            with self.assertRaises(RuntimeError):
                cluster.remove("pod", "rca-tap", "token")
            cmd.assert_not_called()

    def test_missing_interval(self):
        import quality

        self.assertTrue(quality.covered([(0, 2), (2, 7)], 0, 7))
        self.assertFalse(quality.covered([(0, 2), (3, 7)], 0, 7))
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            stream.init(folder)
            with self.assertRaises(quality.Incomplete):
                quality.verify_interval(folder, 0, 10, {}, [])

    def test_counter_reset(self):
        import quality

        with TemporaryDirectory() as temp:
            folder = Path(temp)
            stream.init(folder)
            labels = dict(
                __name__=quality.COUNTER,
                span_kind="SPAN_KIND_SERVER",
                service_name="cart",
            )
            stream.write(
                folder,
                "prom_raw",
                0,
                4,
                [
                    dict(t=t, values=[[labels, v]])
                    for t, v in enumerate([20, 24, 1, 3], 1)
                ],
            )
            result = quality.raw_support(folder, 0, 4, [(0, 4, "normal")])
            self.assertEqual(result["normal", 4, "cart"], [4, 7])

    def test_interruption(self):
        with TemporaryDirectory() as temp:
            base = Path(temp)
            jobs = run.plan(True)
            run.setup_plan(base, jobs, cluster.RATES)
            folder = base / "sessions" / "1"
            stream.init(folder)
            parent = base / "train" / "0001"
            dump(parent / "event-1.json", dict(state="active"))
            self.assertEqual(len(run.pending(base, jobs)), 3)
            r = dict(
                session="1",
                reference="reference-1",
                a=10,
                b=200,
                c=262,
                id=1,
                job=jobs["train"][0],
                split="train",
            )
            dump(parent / "record.json", r)
            self.assertEqual(len(run.pending(base, jobs)), 2)
            with self.assertRaises(offline.Incomplete):
                offline.build_one(base, r)
            self.assertEqual(len(run.pending(base, jobs)), 3)
            self.assertTrue(list(parent.glob("incomplete-*.json")))

    def test_isolation(self):
        state = pods() | {"prometheus-z-z": {}, "rca-tap": {}, "jaeger-1-2": {}}
        spec = cluster.chaos("token", run.plan(True)["train"][0], state)["spec"]
        self.assertEqual(spec["selector"]["pods"]["otel-demo"], ["cart-a-b"])
        self.assertFalse(
            any(s in str(spec) for s in ("prometheus", "rca-tap", "jaeger"))
        )
        self.assertEqual(spec["duration"], "90s")

    def test_receiver(self):
        with (
            patch.dict(os.environ, TOKEN="test"),
            ThreadingHTTPServer(("127.0.0.1", 0), relay.Handler) as h,
        ):
            threading.Thread(target=h.serve_forever, daemon=True).start()
            url = "http://127.0.0.1:" + str(h.server_port)
            body = b'{"resourceSpans":[]}'
            with HTTP.open(
                Request(
                    url + "/v1/traces",
                    gzip.compress(body),
                    headers={"X-RCA": "test", "Content-Encoding": "gzip"},
                )
            ) as res:
                self.assertEqual(res.status, 200)
            st = stream.Stream.__new__(stream.Stream)
            st.tap, st.token = url, "test"
            n, data = st.request("/next")
            self.assertEqual(gzip.decompress(data), body)
            self.assertEqual(st.request("/next")[0], n)
            st.request("/ack/" + str(n), b"")
            self.assertEqual(st.request("/next")[0], 0)
            h.shutdown()

    def test_config(self):
        raw = "connectors:\n  spanmetrics: {}\nservice:\n  pipelines:\n    traces:\n      exporters: [spanmetrics, otlp]\nexporters: {otlp: {}}"
        changed = cluster.telemetry.adjust(raw, "spanmetrics", {})
        cfg = cluster.config(dict(old=raw, new=changed), "10.1.1.1", "secret")
        doc = cluster.yaml.safe_load(cfg["new"])
        self.assertEqual(
            doc["connectors"]["spanmetrics"]["metrics_flush_interval"], "1s"
        )
        self.assertEqual(cfg["old"], raw)
        self.assertIn("otlp", doc["service"]["pipelines"]["traces"]["exporters"])

    def test_rate(self):
        row = stream.kpoint(
            b'{"metric":"dropped_iterations","type":"Point","data":{"time":"2026-01-01T10:00:00Z","value":2,"tags":{"scenario":"ship"}}}'
        )
        self.assertEqual(stream.kstats([row])["ship"]["dropped"], 2)


if __name__ == "__main__":
    unittest.main()
