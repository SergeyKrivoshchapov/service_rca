"""Run real k6 against a loopback-only fake store. No access to the demo required."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import subprocess, threading, json, os, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "rca_6h"), str(ROOT / "rca_6h/collector")]
import stream, cluster


class H(BaseHTTPRequestHandler):
    def do_GET(self):
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        self.send_response(200)
        self.send_header("Content-Length", "2")
        self.end_headers()
        self.wfile.write(b"{}")

    do_POST = do_GET

    def log_message(self, *a):
        pass


def main():
    with ThreadingHTTPServer(("127.0.0.1", 0), H) as http:
        threading.Thread(target=http.serve_forever, daemon=True).start()
        env = dict(
            PATH=os.environ["PATH"],
            DURATION="4s",
            URLS=json.dumps(dict(store=f"http://127.0.0.1:{http.server_port}")),
            RATES=json.dumps(cluster.RATES),
            K6_NO_USAGE_REPORT="true",
        )
        raw = subprocess.check_output(
            [
                os.environ.get("K6", "k6"),
                "run",
                "--out",
                "json",
                "--quiet",
                "--summary-mode=disabled",
                "--log-output",
                "none",
                "-",
            ],
            input=(ROOT / "rca_6h/workload.js").read_bytes(),
            env=env,
            timeout=30,
        )
        http.shutdown()
    stats = stream.kstats(filter(None, map(stream.kpoint, raw.splitlines())))
    print(json.dumps(stats))
    assert set(stats) == set(cluster.RATES)
    assert all(r["ok"] == r["n"] > 0 and not r["dropped"] for r in stats.values())
    print("k6 OK", sum(d["iterations"] for d in stats.values()))


if __name__ == "__main__":
    main()
