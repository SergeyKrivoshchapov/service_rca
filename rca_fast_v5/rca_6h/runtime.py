"""Local demo only. No fixed port forwards, no flag operations."""

from contextlib import contextmanager
import time, subprocess, json
from pathlib import Path
import fcntl
import monitor, inject
from control import command


@contextmanager
def lock():
    path = Path.home() / ".cache" / "otel-rca"
    path.mkdir(parents=True, exist_ok=True)
    with (path / "kind-otel.lock").open("a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Уже запущен сбор")
        yield


def boot():
    node = inject.NODE
    check = inject.docker(
        "inspect", "-f", '{{index .Config.Labels "io.x-k8s.kind.cluster"}} {{.State.Running}}', node
    )
    if check == "otel false":
        inject.docker("start", node)
    elif check != "otel true":
        raise RuntimeError("Нужен локальный kind otel")
    # Match the context to the actual local API server published by this node.
    api = subprocess.check_output(
        [
            "kubectl",
            "--context",
            "kind-otel",
            "config",
            "view",
            "--minify",
            "-o",
            "jsonpath={.clusters[0].cluster.server}",
        ],
        text=True,
        timeout=10,
    ).strip()
    ports = inject.docker("port", node, "6443/tcp").splitlines()
    if not any(
        api
        in {"https://127.0.0.1:" + p.rsplit(":", 1)[1], "https://localhost:" + p.rsplit(":", 1)[1]}
        for p in ports
    ):
        raise RuntimeError("kubectl не соответствует локальному kind otel")
    for _ in range(80):
        try:
            if command("get", "--raw", "/readyz", timeout=5).strip() == b"ok":
                return json.loads(command("get", "namespace", "otel-demo", "-o", "json"))[
                    "metadata"
                ]["uid"]
        except (RuntimeError, subprocess.TimeoutExpired):
            pass
        time.sleep(3)
    raise RuntimeError("Не готов API Kubernetes")


def ready(names):
    for attempt in range(80):
        pods = monitor.pods()
        absent = [
            s
            for s in set(names)
            | {
                "jaeger",
                "prometheus",
                "load-generator",
                "frontend",
                "frontend-proxy",
                "product-catalog",
            }
            if not monitor.healthy(pods, s)
        ]
        if not absent:
            return
        if attempt % 4 == 0:
            print("Ожидание Pod", ", ".join(absent), flush=True)
        time.sleep(3)
    raise RuntimeError("Не готовы " + ", ".join(absent))
