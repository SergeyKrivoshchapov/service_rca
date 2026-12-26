import json
import shutil
import threading
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import subprocess

from capture import Cache
from control import command
import jaeger_graph as graph
from otel_rca_v2 import iso


from datetime import datetime as DateTime


def pods():
    items = json.loads(command("get", "pods", "-o", "json", timeout=10))["items"]
    result = {}
    for pod in items:
        meta, stat = pod["metadata"], pod["status"]
        if meta.get("deletionTimestamp"):
            continue
        name = meta["name"]
        containers = stat.get("containerStatuses", [])
        result[name] = dict(
            uid=meta["uid"],
            phase=stat["phase"],
            namespace=meta["namespace"],
            node=pod["spec"].get("nodeName"),
            ip=stat.get("podIP"),
            containers=[c["name"] for c in pod["spec"]["containers"]],
            images=[c.get("imageID") for c in containers],
            resource_profile={
                c["name"]: c.get("resources", {}) for c in pod["spec"]["containers"]
            },
            started=max(
                [
                    DateTime.fromisoformat(
                        c["state"]["running"]["startedAt"].replace("Z", "+00:00")
                    ).timestamp()
                    for c in containers
                    if c.get("state", {}).get("running", {}).get("startedAt")
                ],
                default=0,
            ),
            ready=any(
                x["type"] == "Ready" and x["status"] == "True"
                for x in stat.get("conditions", [])
            ),
            restarts=sum(x["restartCount"] for x in containers),
            last=[
                x["lastState"]["terminated"].get("reason")
                for x in containers
                if "terminated" in x.get("lastState", {})
            ],
        )
    return result


def resources():

    data = json.loads(
        command(
            "get",
            "--raw",
            "/api/v1/nodes/otel-control-plane/proxy/stats/summary",
            timeout=5,
        )
    )
    return {
        p["podRef"]["name"]: dict(
            cpu_time=p.get("cpu", {}).get("time"),
            memory_time=p.get("memory", {}).get("time"),
            cpu_nanocores=p.get("cpu", {}).get("usageNanoCores"),
            memory_bytes=p.get("memory", {}).get("workingSetBytes"),
        )
        for p in data["pods"]
        if p["podRef"]["namespace"] == "otel-demo"
    }


def healthy(state, service):
    return any(
        (name.rsplit("-", 2)[0] == service or name == service + "-0") and s["ready"]
        for name, s in state.items()
    )


def guard(path, min_disk):
    free = shutil.disk_usage(path).free
    if free < min_disk * 1024**3:
        raise RuntimeError(f"Мало места на диске: {free / 1024**3:.2f} GiB")
    mem = Path("/proc/meminfo")
    if mem.exists():
        for line in mem.read_text().splitlines():
            if line.startswith("MemAvailable:") and int(line.split()[1]) < 512 * 1024:
                raise RuntimeError("Доступно меньше 512 MiB RAM")
