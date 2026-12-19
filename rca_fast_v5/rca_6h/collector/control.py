"""Only local kind-otel, namespace otel-demo."""

from contextlib import contextmanager, ExitStack
import hashlib
import json
import re
import selectors
import subprocess as sp
from urllib.request import build_opener, ProxyHandler, Request


PREFIX = ["kubectl", "--context", "kind-otel", "-n", "otel-demo"]
HTTP = build_opener(ProxyHandler({}))


def command(*args, data=None, timeout=20):
    p = sp.run([*PREFIX, *args], input=data or b"", stdout=sp.PIPE, stderr=sp.PIPE, timeout=timeout)
    if p.returncode:
        raise RuntimeError(p.stderr.decode(errors="replace")[-500:])
    return p.stdout


def digest(b):
    return hashlib.sha256(b).hexdigest()


def read_url(url, obj=None):
    req = Request(
        url, None if obj is None else json.dumps(obj).encode(), {"Content-Type": "application/json"}
    )
    with HTTP.open(req, timeout=5) as response:
        return json.load(response)


def stop(p):
    if p.poll() is None:
        p.terminate()
        try:
            p.wait(timeout=3)
        except sp.TimeoutExpired:
            p.kill()
            p.wait()


def first_line(p):
    with selectors.DefaultSelector() as sel:
        sel.register(p.stdout, selectors.EVENT_READ)
        if not sel.select(20):
            raise RuntimeError("Нет ответа kubectl за 20 секунд")
        return p.stdout.readline().decode(errors="replace").strip()


@contextmanager
def forward(resource, remote):
    p = sp.Popen(
        [*PREFIX, "port-forward", "--address", "127.0.0.1", resource, f":{remote}"],
        stdout=sp.PIPE,
        stderr=sp.STDOUT,
        start_new_session=True,
        bufsize=0,
    )
    try:
        line = first_line(p)
        while line.startswith("Warning:"):
            line = first_line(p)
        match = re.search(r"127\.0\.0\.1:(\d+) ->", line)
        if not match:
            raise RuntimeError(f"port-forward {resource}: {line}")
        # Drain kubectl's connection log to prevent pipe backpressure.
        import threading

        threading.Thread(target=drain, args=(p.stdout,), daemon=True).start()
        yield f"http://127.0.0.1:{match[1]}"
    finally:
        stop(p)


def drain(pipe):
    for _ in pipe:
        pass
    pipe.close()


@contextmanager
def ports():
    with ExitStack() as stack:
        prom = stack.enter_context(forward("svc/prometheus", 9090))
        jaeger = stack.enter_context(forward("deployment/jaeger", 16686)) + "/jaeger/ui/api/v3"
        yield prom, jaeger
