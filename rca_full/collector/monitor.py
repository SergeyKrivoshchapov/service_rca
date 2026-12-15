"""Incremental Jaeger cache and local measurements for a single run."""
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


class Stream(threading.Thread):
    def __init__(self, path, start, url, lag, depth):
        super().__init__(daemon=True)
        self.left = start-60
        self.lag = lag
        self.args = SimpleNamespace(cache=Cache(path/"raw/jaeger"),url=url,depth=depth,stream=True)
        self.stopping = threading.Event()
        self.errors = []

    def run(self):
        while not self.stopping.is_set():
            right = self.left+60
            if self.stopping.wait(max(0,right+self.lag-time.time())):
                return
            try:
                graph.download(self.args,self.left*graph.NS,right*graph.NS,{},Counter(),set())
            except Exception as e:
                self.errors.append(f"{iso(self.left)} {e}")
                print("Трассы, повтор при сборке:", self.errors[-1], flush=True)
            self.left = right

    def close(self):
        self.stopping.set()
        self.join(timeout=180)
        if self.is_alive():
            raise RuntimeError("Выгрузка Jaeger зависла. Сохранены завершённые запросы.")


def pods():
    items=json.loads(command("get","pods","-o","json",timeout=10))["items"]
    result={}
    for pod in items:
        meta,stat=pod["metadata"],pod["status"]
        if meta.get("deletionTimestamp"):
            continue
        name=meta["name"]
        containers=stat.get("containerStatuses",[])
        result[name]=dict(uid=meta["uid"],phase=stat["phase"],
                          ready=any(x["type"]=="Ready" and x["status"]=="True"
                                    for x in stat.get("conditions",[])),
                          restarts=sum(x["restartCount"] for x in containers),
                          last=[x["lastState"]["terminated"].get("reason") for x in containers
                                if "terminated" in x.get("lastState",{})])
    return result


def resources():
    # Keep only pod CPU/RAM counters for the Demo namespace.
    data=json.loads(command("get","--raw","/api/v1/nodes/otel-control-plane/proxy/stats/summary",timeout=5))
    return {p["podRef"]["name"]:dict(cpu_nanocores=p.get("cpu",{}).get("usageNanoCores"),
                                    memory_bytes=p.get("memory",{}).get("workingSetBytes"))
            for p in data["pods"] if p["podRef"]["namespace"]=="otel-demo"}


def healthy(state, service):
    return any((name.rsplit("-",2)[0]==service or name==service+"-0") and s["ready"] for name,s in state.items())


def guard(path, min_disk):
    free=shutil.disk_usage(path).free
    if free < min_disk*1024**3:
        raise RuntimeError(f"Мало места на диске: {free/1024**3:.2f} GiB")
    mem=Path("/proc/meminfo")
    if mem.exists():
        for line in mem.read_text().splitlines():
            if line.startswith("MemAvailable:") and int(line.split()[1])<512*1024:
                raise RuntimeError("Доступно меньше 512 MiB RAM")


class Monitor:
    def __init__(self, path, min_disk):
        self.path=path
        self.min_disk=min_disk
        self.history=[]
        self.stats=True

    def sample(self,phase):
        guard(self.path,self.min_disk)
        record=dict(time=iso(int(time.time())),phase=phase,pods=pods())
        if self.stats:
            try:
                record["resources"]=resources()
            except (OSError,ValueError,RuntimeError,KeyError,subprocess.TimeoutExpired):
                self.stats=True
                print("Нет доступа к kubelet stats, повтор при следующем измерении.")
        self.history.append(record)
        with (self.path/"kubernetes.jsonl").open("a") as f:
            print(json.dumps(record),file=f)
        return record["pods"]

    def wait(self,phase,until,process=None,verify=None):
        print(f"{phase} до {iso(int(until))}",flush=True)
        prev=time.time()
        while time.time()<until:
            if time.time()-prev>35 or time.time()<prev-1:
                raise RuntimeError("Приостановка системы или скачок часов")
            prev=time.time()
            if process and process.poll() is not None:
                raise RuntimeError("Удалённый таймер завершился раньше срока")
            if until-time.time()>3:
                status=self.sample(phase)
                if not healthy(status,"flagd"):
                    raise RuntimeError("flagd не готов")
                if verify:
                    verify()
            time.sleep(max(0,min(10,until-time.time())))
        if time.time()-prev>35 or time.time()-until>10:
            raise RuntimeError("Разрыв времени наблюдения")
        if process and process.poll() is not None:
            raise RuntimeError("Сценарий был прерван")

    def changed(self):
        if not self.history:
            return []
        def marks(item):
            return {k:(v["uid"],v["restarts"]) for k,v in item["pods"].items()}
        base=marks(self.history[0])
        return sorted({name for row in self.history for name,value in marks(row).items()
                       if base.get(name)!=value})
