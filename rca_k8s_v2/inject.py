"""One-field patches with a durable inverse and an ownership annotation."""
import copy,json,uuid,time,subprocess
from contextlib import contextmanager
from decimal import Decimal
from capture import dump,load
import journal
from control import command
from protocol import SERVICES,FAULTS

OWNER="rca.local/experiment"
KEY="/metadata/annotations/rca.local~1experiment"
IMAGE="docker.io/library/otel-rca-delay:1"
NODE="otel-control-plane"

def docker(*args):
    return subprocess.check_output(["docker",*args],text=True,timeout=40).strip()

def ensure_image():
    def present():
        return any(IMAGE in x.get("repoTags",[]) for x in
                   json.loads(docker("exec",NODE,"crictl","images","-o","json"))["images"])
    if not present():
        from pathlib import Path
        folder=Path(__file__).resolve().parent/"netem"
        subprocess.run(["docker","build","-t",IMAGE,str(folder)],check=True,timeout=350)
        subprocess.run(["kind","load","docker-image",IMAGE,"--name","otel"],check=True,timeout=300)
        if not present():raise RuntimeError("Образ tc не загружен в kind")

def get(name):
    if name not in SERVICES:raise ValueError(name)
    return json.loads(command("get","deployment",name,"-o","json"))

def read(d,path):
    for k in path.strip("/").split("/"):
        if isinstance(d,list):d=d[int(k)]
        else:d=d.get(k)
    return d

def owner(d):
    return d["metadata"].get("annotations",{}).get(OWNER)

def cores(value):
    v=str(value)
    for k,f in (("m","0.001"),("u","0.000001"),("n","0.000000001")):
        if v.endswith(k):return Decimal(v[:-1])*Decimal(f)
    return Decimal(v)

def make(d,j):
    name=j["source"]
    if name not in SERVICES or d["metadata"]["name"]!=name or d["metadata"]["namespace"]!="otel-demo":
        raise RuntimeError("Не та цель эксперимента")
    spec=d["spec"]
    t=spec["template"]["spec"]
    cs=t["containers"]
    if spec["replicas"]!=1 or spec.get("paused") or owner(d) or t.get("hostNetwork") or len(cs)!=1:
        raise RuntimeError(f"{name}: ожидается один контейнер и одна реплика без активного опыта")
    k=j["cohort"]
    if k=="outage":
        path="/spec/replicas"
        new=0
    elif k=="cpu":
        path="/spec/template/spec/containers/0/resources"
        new=copy.deepcopy(cs[0].get("resources",{}))
        limits=new.setdefault("limits",{})
        if cores(limits.get("cpu",1))<=Decimal(".05"):
            raise RuntimeError(name+": исходный лимит CPU уже <=50m")
        limits["cpu"]="50m"
        if cores(new.get("requests",{}).get("cpu",0))>Decimal(".05"):
            new["requests"]["cpu"]="50m"
    elif k=="delay":
        path="/spec/template/spec/initContainers"
        new=list(t.get("initContainers",[]))
        if any(c["name"]=="rca-delay" for c in new):raise RuntimeError("Остался rca-delay")
        new.append(dict(name="rca-delay",image=IMAGE,imagePullPolicy="Never",
             command=["tc","qdisc","add","dev","eth0","root","netem","delay","150ms"],
             securityContext=dict(runAsUser=0,runAsNonRoot=False,allowPrivilegeEscalation=False,
                    readOnlyRootFilesystem=True,capabilities=dict(drop=["ALL"],add=["NET_ADMIN"]))))
    else:raise ValueError(k)
    return dict(name=name,kind=k,uid=d["metadata"]["uid"],token=uuid.uuid4().hex,
                path=path,old=read(d,path),new=new)

def check_uid(d,r):
    if d["metadata"]["uid"]!=r["uid"]:raise RuntimeError("Deployment заменён. Откат остановлен")

def patch(d,r,undo=False,dry=False):
    check_uid(d,r)
    path=r["path"]
    old,new=(r["new"],r["old"]) if undo else (r["old"],r["new"])
    if read(d,path)!=old or owner(d)!=(r["token"] if undo else None):
        raise RuntimeError("Изменения извне. Откат не перезапишет чужую конфигурацию")
    ops=[dict(op="test",path="/metadata/uid",value=r["uid"]),
         dict(op="test",path="/metadata/resourceVersion",value=d["metadata"]["resourceVersion"])]
    if not undo and "annotations" not in d["metadata"]:
        ops.append(dict(op="add",path="/metadata/annotations",value={}))
    if undo:ops.append(dict(op="remove",path=KEY))
    else:ops.append(dict(op="add",path=KEY,value=r["token"]))
    ops.append(dict(op="remove",path=path) if new is None else dict(op="add",path=path,value=new))
    args=["patch","deployment",r["name"],"--type=json","--patch-file=/dev/stdin","-o","json"]
    if dry:args.append("--dry-run=server")
    return json.loads(command(*args,data=json.dumps(ops).encode(),timeout=40))

def prepare(d,j):
    r=make(d,j)
    # Compare against canonical defaults (notably initContainer resources and terminationMessagePath).
    preview=patch(d,r,dry=True)
    r["new"]=read(preview,r["path"])
    if r["new"]==r["old"] or owner(preview)!=r["token"]:raise RuntimeError("Отклонено admission")
    return r

def settled(d,r,active):
    check_uid(d,r)
    spec=d["spec"]
    st=d.get("status",{})
    n=spec["replicas"]
    return (owner(d)==(r["token"] if active else None) and
        read(d,r["path"])==r["new" if active else "old"] and
        st.get("observedGeneration",0)>=d["metadata"]["generation"] and
        all(st.get(k,0)==n for k in ("replicas","readyReplicas","updatedReplicas","availableReplicas")))

def wait(r,active):
    end=time.monotonic()+240
    while True:
        d=get(r["name"])
        if settled(d,r,active):
            pods=target_pods(r["name"])
            if len(pods)==d["spec"]["replicas"] and not any(p["metadata"].get("deletionTimestamp") for p in pods):
                return
        if time.monotonic()>end:raise RuntimeError("Не завершён rollout "+r["name"])
        time.sleep(2)

def target_pods(name):
    return [p for p in json.loads(command("get","pods","-o","json"))["items"]
            if p["metadata"]["name"].rsplit("-",2)[0]==name]

def verify(r):
    if not settled(get(r["name"]),r,True):
        raise RuntimeError("Воздействие прервано или Pod потерял готовность: "+r["name"])

def rollback(root):
    path=root/"undo.json"
    if not path.exists():return
    r=load(path)
    paths={"outage":"/spec/replicas","delay":"/spec/template/spec/initContainers","cpu":"/spec/template/spec/containers/0/resources"}
    if paths.get(r["kind"])!=r["path"] or not r["token"]:
        raise RuntimeError("Неверная запись отката")
    d=get(r["name"])
    check_uid(d,r)
    if owner(d)==r["token"]:
        patch(d,r,undo=True)
    elif owner(d) or read(d,r["path"])!=r["old"]:
        raise RuntimeError("Конфигурация изменилась вне сборщика")
    wait(r,False)
    dump(root/"restored.json",dict(at=time.time(),uid=r["uid"]))

@contextmanager
def enabled(root,job):
    d=get(job["source"])
    r=prepare(d,job)
    dump(root/"undo.json",r)
    journal.barrier(root)
    try:
        patch(d,r)
        wait(r,True)
        verify(r)
        yield r
    finally:
        rollback(root)
