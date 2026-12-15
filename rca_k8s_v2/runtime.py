"""Local demo only. No fixed port forwards, no flag operations."""
from contextlib import contextmanager,ExitStack
import time,threading,subprocess,json
from urllib.request import build_opener,HTTPRedirectHandler,ProxyHandler,Request
from urllib.error import HTTPError
from pathlib import Path
import fcntl
import monitor,telemetry,inject
from control import command,forward,read_url,PREFIX
from capture import dump
from protocol import SERVICES,FAULTS
import otel_rca_v2 as prom
from statistics import median

@contextmanager
def lock():
    path=Path.home()/".cache"/"otel-rca"
    path.mkdir(parents=True,exist_ok=True)
    with (path/"kind-otel.lock").open("a") as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError("Уже запущен сбор")
        yield

def boot():
    node=inject.NODE
    check=inject.docker("inspect","-f",'{{index .Config.Labels "io.x-k8s.kind.cluster"}} {{.State.Running}}',node)
    if check=="otel false":inject.docker("start",node)
    elif check!="otel true":raise RuntimeError("Нужен локальный kind otel")
    # Match the context to the actual local API server published by this node.
    api=subprocess.check_output(["kubectl","--context","kind-otel","config","view","--minify",
         "-o","jsonpath={.clusters[0].cluster.server}"],text=True,timeout=10).strip()
    ports=inject.docker("port",node,"6443/tcp").splitlines()
    if not any(api in {"https://127.0.0.1:"+p.rsplit(":",1)[1],"https://localhost:"+p.rsplit(":",1)[1]} for p in ports):
        raise RuntimeError("kubectl не соответствует локальному kind otel")
    for _ in range(80):
        try:
            if command("get","--raw","/readyz",timeout=5).strip()==b"ok":
                return json.loads(command("get","namespace","otel-demo","-o","json"))["metadata"]["uid"]
        except (RuntimeError,subprocess.TimeoutExpired):pass
        time.sleep(3)
    raise RuntimeError("Не готов API Kubernetes")

def ready(names):
    for _ in range(80):
        pods=monitor.pods()
        absent=[s for s in set(names)|{"jaeger","prometheus","load-generator","frontend","frontend-proxy","product-catalog"} if not monitor.healthy(pods,s)]
        if not absent:return
        time.sleep(3)
    raise RuntimeError("Не готовы "+", ".join(absent))

def inventory():
    hpa=json.loads(command("get","hpa","-o","json"))["items"]
    for h in hpa:
        t=h["spec"]["scaleTargetRef"]
        if t["name"] in SERVICES and t["kind"]=="Deployment":raise RuntimeError("HPA "+t["name"])
    out={}
    for s in SERVICES:
        d=inject.get(s)
        inject.make(d,dict(source=s,cohort="cpu"))
        out[s]=dict(uid=d["metadata"]["uid"],image=d["spec"]["template"]["spec"]["containers"][0]["image"])
    return out

def probe():
    # Test the kernel module and tc in an isolated, disposable pod.
    cfg=dict(apiVersion="v1",kind="Pod",metadata=dict(generateName="rca-check-"),
        spec=dict(automountServiceAccountToken=False,restartPolicy="Never",activeDeadlineSeconds=45,
          containers=[dict(name="check",image=inject.IMAGE,imagePullPolicy="Never",
             command=["tc","qdisc","add","dev","eth0","root","netem","delay","150ms"],
             securityContext=dict(allowPrivilegeEscalation=False,capabilities=dict(drop=["ALL"],add=["NET_ADMIN"])))]))
    name=json.loads(command("create","-f","-","-o","json",data=json.dumps(cfg).encode()))["metadata"]["name"]
    try:
        for i in range(35):
            state=json.loads(command("get","pod",name,"-o","json"))["status"]
            if state["phase"]=="Succeeded":return
            if state["phase"]=="Failed":break
            time.sleep(2)
        raise RuntimeError("tc netem недоступен. Проверьте sch_netem и NET_ADMIN. "+str(state.get("containerStatuses",""))[:500])
    finally:command("delete","pod",name,"--wait=false","--ignore-not-found")

def preflight():
    ready(SERVICES)
    nodes=json.loads(command("get","nodes","-o","json"))["items"]
    if [node["metadata"]["name"] for node in nodes]!=[inject.NODE]:
        raise RuntimeError("Нужен одноузловой kind otel")
    inv=inventory()
    if not monitor.resources():raise RuntimeError("Нет kubelet stats")
    inject.ensure_image()
    probe()
    for s in SERVICES:
        d=inject.get(s)
        for k in FAULTS:inject.prepare(d,dict(source=s,cohort=k))
        print("Проверка",s,flush=True)
    return inv

class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self,*a):return None

@contextmanager
def traffic():
    # Keep one steady background stream independent of the current target.
    # kubectl binds a single pod. Reconnect after scale/rollout.
    services=json.loads(command("get","services","-o","json"))["items"]
    ports={s["metadata"]["name"]:s["spec"]["ports"][0]["port"] for s in services if s["spec"].get("ports")}
    stop=threading.Event()
    counts={name:dict(attempts=0,ok=0) for name in ("frontend-proxy","chatbot","mcp")}
    def work(name,path,interval,data):
        http=build_opener(ProxyHandler({}),NoRedirect())
        stats=counts[name]
        while not stop.is_set():
            try:
                with forward("svc/"+name,ports[name]) as url:
                    while not stop.is_set():
                        stats["attempts"]+=1
                        req=Request(url+path,data,headers={"Content-Type":"application/json","Accept":"application/json, text/event-stream"} if data else {})
                        try:
                            with http.open(req,timeout=6) as f:
                                f.read(1)
                                stats["ok"]+=1
                        except HTTPError:pass
                        stop.wait(interval)
            except Exception:
                stop.wait(5)
    init=json.dumps(dict(jsonrpc="2.0",id=1,method="initialize",params=dict(protocolVersion="2025-03-26",
                    capabilities={},clientInfo=dict(name="rca-test",version="1")))).encode()
    threads=[]
    for args in [("frontend-proxy","/api/products/index",2,None),("chatbot","/",8,None),("mcp","/mcp",10,init)]:
        if args[0] in ports:
            th=threading.Thread(target=work,args=args,daemon=True)
            th.start()
            threads.append(th)
    try:yield counts
    finally:
        stop.set()
        for th in threads:th.join(23)

def stable(url,root,ref,target):
    baseline=[json.loads(line) for line in (ref/"combined/dataset/snapshots.jsonl").read_text().splitlines()]
    names={"frontend","product-catalog",target}
    def mid(s,k):
        vals=[n[k] for r in baseline for n in r["nodes"] if n["service"]==s and n.get(k)!=None]
        return median(vals) if vals else 0
    limits={s:(max(250,3*mid(s,"p95_ms")),.1+mid(s,"error_fraction")) for s in names}
    log=[]
    consecutive=0
    for _ in range(24):
        now=int(time.time())-5
        rows,_=prom.collect(url,now-30,now,30,step=5,seconds=True)
        live={r["service"]:r for r in rows}
        issues=[]
        pods=monitor.pods()
        for s,(lat,err) in limits.items():
            r=live.get(s,{})
            if not monitor.healthy(pods,s):issues.append("not ready "+s)
            if (s in ("frontend","product-catalog") or mid(s,"requests_per_second")>=.25) and not r.get("requests_per_second"):
                issues.append("нет трафика "+s)
            if (r.get("p95_ms") or 0)>lat or (r.get("error_fraction") or 0)>err:
                issues.append("p95/errors "+s)
        log.append(dict(at=now,issues=issues))
        dump(root/"stability.json",log)
        consecutive=0 if issues else consecutive+1
        if consecutive>=2:
            ready(SERVICES)
            return
        time.sleep(10)
    raise RuntimeError("Нет устойчивого восстановления. Проверьте "+str(root/"stability.json"))
