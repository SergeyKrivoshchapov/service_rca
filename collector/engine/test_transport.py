import os, time, gzip, json, threading, unittest
from unittest.mock import patch
from contextlib import closing
from tempfile import TemporaryDirectory
from pathlib import Path
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
import run, stream, relay, otlp_batch as batch, quality


def packet(i, t):
    span = dict(
        traceId=f"{i:032x}",
        spanId=f"{i:016x}",
        kind=2,
        name="GET",
        startTimeUnixNano=str(t - 1000),
        endTimeUnixNano=str(t),
    )
    resource = {
        "attributes": [{"key": "service.name", "value": {"stringValue": "frontend"}}]
    }
    return gzip.compress(
        json.dumps(
            {"resourceSpans": [dict(resource=resource, scopeSpans=[{"spans": [span]}])]}
        ).encode()
    )


class Transport(unittest.TestCase):
    def setUp(self):
        relay.queue.clear()
        relay.seq = relay.used = relay.rejects = 0

    def test_age(self):
        st = stream.Stream.__new__(stream.Stream)
        st.clock = time.time() - time.monotonic()
        st.errors = []
        st.otlp = {}
        st.mark = {"spans": time.time() - 41, "k6": time.time()}
        st.last_span = st.mark["spans"] + 10
        st.check()
        st.last_span -= 50
        with self.assertRaises(batch.CaptureInterrupted):
            st.check()

    def test_retry(self):
        with (
            patch.object(run.sys, "argv", ["run.py", "collect"]),
            patch.object(
                run, "run", side_effect=[batch.CaptureInterrupted("lost"), 0]
            ) as fn,
            patch.object(run.time, "sleep"),
            patch.object(run.signal, "signal"),
            patch.object(run.sys, "stdout") as out,
            patch.object(run.runtime, "lock"),
        ):
            self.assertEqual(run.main(), 0)
            self.assertEqual(fn.call_count, 2)

    def test_out_of_order(self):
        for data in [
            b"",
            batch.HEADER.pack(2, 0, 1) + b"x",
            batch.HEADER.pack(1, 0, 4) + b"y",
        ]:
            with self.assertRaises(batch.CaptureInterrupted):
                list(batch.frames(data, 1, 0))

    def test_lost_response(self):
        with (
            patch.dict(os.environ, TOKEN="test"),
            ThreadingHTTPServer(("127.0.0.1", 0), relay.Handler) as h,
            closing(HTTPConnection("127.0.0.1", h.server_port, timeout=4)) as c,
        ):
            threading.Thread(target=h.serve_forever, daemon=True).start()

            def call(path, body=b""):
                c.request(
                    "POST", path, body, {"X-RCA": "test", "Content-Encoding": "gzip"}
                )
                r = c.getresponse()
                self.assertEqual(r.status, 200)
                return r.read()

            for i in range(1, 10):
                call("/v1/traces", packet(i, time.time_ns()))
            data = call("/pull/0")
            self.assertEqual(data, call("/pull/0"))
            self.assertEqual(len(list(batch.frames(data, 9, 0))), 9)
            self.assertEqual(call("/pull/9"), b"")
            self.assertEqual(relay.used, 0)
            h.shutdown()

    def test_backlog(self):
        with (
            TemporaryDirectory() as tmp,
            patch.dict(os.environ, TOKEN="test"),
            ThreadingHTTPServer(("127.0.0.1", 0), relay.Handler) as h,
        ):
            threading.Thread(target=h.serve_forever, daemon=True).start()
            st = stream.Stream.__new__(stream.Stream)
            st.folder = Path(tmp)
            stream.init(st.folder)
            st.tap = "http://127.0.0.1:" + str(h.server_port)
            st.token = "test"
            st.mark = {"spans": 0}
            st.stopping = threading.Event()
            st.last_span = 0
            st.otlp = {}
            end = time.time_ns()
            n = 1000
            for i in range(1, n + 1):
                body = packet(i, end - (n - i) * 40_000_000)
                relay.seq += 1
                relay.used += len(body)
                relay.queue.append((i, body, time.time()))
            start = time.monotonic()
            errors = []

            def run_rx():
                try:
                    st.spans()
                except Exception as e:
                    errors.append(e)

            t = threading.Thread(target=run_rx, daemon=True)
            t.start()
            while relay.queue and time.monotonic() - start < 6 and not errors:
                time.sleep(0.01)
            elapsed = time.monotonic() - start
            st.stopping.set()
            t.join(3)
            h.shutdown()
            self.assertFalse(errors, errors)
            self.assertEqual(relay.used, 0)
            self.assertEqual(st.mark["spans"], end / 1e9 - 10)
            rows = list(stream.read(st.folder, "spans", 0, time.time() + 5))
            self.assertEqual(
                [x["span_id"] for x in rows], [f"{i:016x}" for i in range(1, n + 1)]
            )
            print(f"OTLP {n} пакетов за {elapsed:.3f} с, локальная очередь")

    def test_quality_gap(self):
        with TemporaryDirectory() as tmp:
            d = Path(tmp)
            stream.init(d)
            for k in ("logs", "metrics", "metrics4", "prom_raw", "pods", "k6"):
                stream.write(
                    d,
                    k,
                    0,
                    20,
                    [
                        dict(t=i, scenario="cart", metric="iterations", value=1)
                        for i in range(20)
                    ],
                )
            for i in [1, 2, 3, 14, 18]:
                stream.write(d, "spans", i, i, [dict(t=i)])
            with self.assertRaisesRegex(quality.Incomplete, "spans"):
                quality.verify_interval(d, 0, 20, {"cart": 1}, [])


if __name__ == "__main__":
    unittest.main()
