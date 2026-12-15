import json,time,threading,subprocess
from contextlib import contextmanager
from statistics import median
import telemetry,control,monitor,otel_rca_v2 as prom
from capture import dump,load
from control import command,sidecar,get_pod,FILE,digest
from evidence import RULES

def boot():
    node="otel-control-plane"
    running=subprocess.check_output(["docker","inspect","-f",
        '{{index .Config.Labels "io.x-k8s.kind.cluster"}} {{.State.Running}}',node],text=True).strip()
    if running=="otel false":
        subprocess.run(["docker","start",node],check=True)
    elif running!="otel true":
        raise RuntimeError("Ожидался локальный узел kind otel")
    for _ in range(90):
        try:
            if monitor.healthy(monitor.pods(),"flagd"):
                return
        except (RuntimeError,OSError,subprocess.TimeoutExpired):
            pass
        time.sleep(3)
    raise RuntimeError("Не готов flagd в kind-otel")

def rollback(root):
    if not (root/"lease.json").exists():return
    lease=load(root/"lease.json")
    pod=get_pod()
    old=(root/"original.json").read_bytes()
    if digest(old)!=lease["old"]:raise RuntimeError("Повреждён исходный flagd")
    cur=command(*sidecar(pod),'cat "$1"','sh',FILE)
    if digest(cur)==lease["new"]:
        command(*sidecar(pod),control.RESTORE,"sh",FILE,lease["new"],lease["old"],data=old)
    elif cur!=old:
        # A fresh pod can have a regenerated neutral file.
        from scenarios import require_neutral
        require_neutral(json.loads(cur))
    time.sleep(2)

def ready(source):
    for _ in range(90):
        pods=monitor.pods()
        if all(monitor.healthy(pods,k) for k in ("jaeger","prometheus","flagd","load-generator",
                                                "frontend","frontend-proxy","product-catalog",source)):
            return
        time.sleep(3)
    raise RuntimeError("Не готовы зависимости или "+source)

def reset_leak(job):
    if job["scenario"] in ("emailMemoryLeak","recommendationCacheFailure"):
        name="deployment/"+job["source"]
        command("rollout","restart",name)
        command("rollout","status",name,"--timeout=150s",timeout=165)

@contextmanager
def traffic(rate):
    # Keep the built-in generator running. Add bounded read-only catalogue traffic.
    counts=dict(requests=0,ok=0)
    if not rate:
        yield counts
        return
    with control.forward("svc/frontend-proxy",8080) as url:
        stop=threading.Event()
        def work():
            while not stop.is_set():
                t=time.monotonic()
                counts["requests"]+=1
                try:
                    with control.HTTP.open(url+"/api/products/index",timeout=6) as f:
                        if f.status==200 and f.read(1):counts["ok"]+=1
                except Exception:
                    pass
                stop.wait(max(0,1/rate-(time.monotonic()-t)))
        th=threading.Thread(target=work,daemon=True)
        th.start()
        try:
            yield counts
        finally:
            stop.set()
            th.join(8)

def stable(url,root,job,ref):
    # Do not use any prediction or ranking to decide when to continue.
    target,_,indicator=RULES[job["scenario"]]
    history=[json.loads(line) for line in (ref/"combined/dataset/snapshots.jsonl").read_text().splitlines()]
    names={"frontend","product-catalog",target}
    def baseline(service,field):
        vals=[n[field] for s in history for n in s["nodes"] if n["service"]==service and n.get(field)!=None]
        return median(vals) if vals else None
    limits={}
    for s in names:
        p=baseline(s,"p95_ms")
        if p is not None:limits[s]=(max(250,3*p),.1+(baseline(s,"error_fraction") or 0))
    log=[]
    consecutive=0
    for _ in range(21):
        now=int(time.time())-5
        rows,_=prom.collect(url,now-30,now,30,step=5,seconds=True)
        live={r["service"]:r for r in rows}
        issues=[]
        pods=monitor.pods()
        if not monitor.healthy(pods,target):issues.append("not ready "+target)
        for s,(lat,err) in limits.items():
            r=live.get(s,{})
            if s in ("frontend","product-catalog") and not r.get("requests_per_second"):
                issues.append("нет трафика "+s)
            if (r.get("p95_ms") or 0)>lat or (r.get("error_fraction") or 0)>err:
                issues.append("p95/errors "+s)
        if indicator=="traffic":
            b=baseline(target,"requests_per_second")
            if b and (live.get(target,{}).get("requests_per_second") or 0)>max(2*b,b+2):
                issues.append("traffic")
        if indicator in ("cpu","memory"):
            field="cpu_cores" if indicator=="cpu" else "memory_bytes"
            b=baseline(target,field)
            vals=[r.get("cpu_nanocores" if indicator=="cpu" else "memory_bytes")
                  for p,r in monitor.resources().items() if p.rsplit("-",2)[0]==target]
            if b is None or not vals or None in vals:issues.append("resource missing")
            elif sum(vals)>(max(.15,2*b)*1e9 if indicator=="cpu" else max(b*1.25,b+16*1024**2)):
                issues.append(indicator)
        log.append(dict(at=now,issues=issues))
        dump(root/"stability.json",log)
        consecutive=0 if issues else consecutive+1
        if consecutive>=2:return
        time.sleep(10)
    raise RuntimeError("Нет устойчивого восстановления. Проверьте "+str(root/"stability.json"))
