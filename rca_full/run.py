"""Resumable RCA experiment on a single local kind cluster."""
import argparse,sys,os,time,signal,subprocess,json,shutil
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/"collector"))
import campaign as app
import rapid,bundle,telemetry,runtime,journal,monitor
from control import ports,Flags
from capture import dump,load,save,syncdir
from protocol import schedule,PARTS,coverage

CFG=dict(baseline=5,window=20,lag=20,depth=200,min_disk=5)

def plans(seed,pilot):
    return {p:dict(settings=CFG,seed=seed,jobs=schedule(p,seed,pilot)) for p in (("train",) if pilot else PARTS)}

def init(base,seed,pilot):
    base.mkdir(exist_ok=True,parents=True)
    marker=base/"series.json"
    if marker.exists():
        meta=load(marker)
        if meta["pilot"]!=pilot:raise ValueError("Тип серии не совпадает")
        seed=meta["seed"]
    else:
        if list(base.glob("*/*/try-*")):raise RuntimeError("Отсутствует паспорт серии")
        dump(marker,dict(seed=seed,pilot=pilot,version=1))
    conf=plans(seed,pilot)
    for p,c in conf.items():
        path=base/p/"plan.json"
        if path.exists():
            if load(path)!=c:raise RuntimeError("План изменён. Верните предыдущую версию")
        else:dump(path,c)
    journal.barrier(base)
    return conf

def pending(base,conf):
    seen={}
    return [(p,i,j) for p,c in conf.items() for i,j in enumerate(c["jobs"],1)
            if not journal.verify(base/p/f"{i:04d}",j,seen)]

def rebuild(base,conf):
    for p,c in conf.items():
        bundle.build(base/p,c)
    coverage(base)
    journal.barrier(base)
    dump(base/"complete.json",{p:{k:journal.checksum(base/p/k) for k in ("dataset.jsonl","labels.csv")} for p in conf})

def assess(root,j,obs,traffic):
    result=app.quality(root,j,*obs)
    calls=0
    for line in (root/"combined/dataset/snapshots.jsonl").read_text().splitlines():
        row=json.loads(line)
        if row["phase"]!="incident":continue
        # Max count in one window avoids counting the same call four times.
        calls=max(calls,sum(e["observed_spans"] for e in row["edges"]
                            if j["source"] in (e["caller"],e["callee"])))
    result.update(calls=calls,traffic=traffic)
    if calls<3:
        result["notes"].append("Мало вызовов источника")
        result["status"]="review"
    if result["windows"].get("incident",0)<(j["duration"]-20)//5+1:
        result["issues"].append("Неполная фаза сбоя")
    if result["issues"]:result["status"]="incomplete"
    dump(root/"audit.json",result)
    if result["issues"]:raise RuntimeError(str(result["issues"]))

def set_active(base,root):
    dump(base/"active.json",dict(path=str(root.relative_to(base)) if root else None))
    journal.barrier(base)

def clean(base):
    path=base/"active.json"
    if not path.exists() or not load(path)["path"]:return
    root=base/load(path)["path"]
    runtime.rollback(root)
    job=load(root/"planned.json")
    runtime.reset_leak(job)
    if not (root.parent/"done.json").exists():
        dump(root/"state.json",dict(status="interrupted"))
    set_active(base,None)

def session(base,todo,conf,total):
    with ports() as urls:
        flags=Flags(urls[2])
        flags.validate([j for _,_,j in todo])
        telemetry.verify(urls[0],seconds=150)
        for p,c in conf.items():
            for repeat in sorted({j["repeat"] for a,i,j in todo if a==p}):
                block=[(i,j) for a,i,j in todo if a==p and j["repeat"]==repeat]
                part=base/p
                with runtime.traffic(block[0][1]["extra_rps"]) as counts:
                    ref=part/f"reference-{time.time_ns()}"
                    rapid.reference(ref,CFG,urls,flags)
                    if block[0][1]["extra_rps"] and counts["ok"]<5:
                        raise RuntimeError("Не работает дополнительная нагрузка /api/products/index")
                    dump(ref/"traffic.json",counts.copy())
                    for i,j in block:
                        monitor.guard(base,CFG["min_disk"])
                        runtime.ready(j["source"])
                        telemetry.verify(urls[0],seconds=60)
                        root=part/f"{i:04d}"/f"try-{time.time_ns()}"
                        root.mkdir(parents=True)
                        dump(root/"planned.json",j)
                        set_active(base,root)
                        before=counts.copy()
                        print(f"{p} {i}/{len(c['jobs'])} {j['scenario']} {j['variant']} {root}",flush=True)
                        obs=rapid.observe(root,j,CFG,urls,flags,ref,float("inf"))
                        delta={k:v-before[k] for k,v in counts.items()}
                        rapid.assemble(root,CFG,urls)
                        assess(root,j,obs,delta)
                        runtime.reset_leak(j)
                        runtime.stable(urls[0],root,j,ref)
                        flags.verify(j["scenario"],"off")
                        journal.commit(root,j,ref)
                        set_active(base,None)
                        todo.remove((p,i,j))
                        coverage(base)
                        remaining=sum(x["duration"]+x["recovery"]+30 for _,_,x in todo)
                        remaining+=320*len({(a,x["repeat"]) for a,_,x in todo if (a,x["repeat"])!=(p,repeat)})
                        print(f"{total-len(todo)}/{total}. Ориентировочно осталось {remaining/3600:.2f} ч без повторов",flush=True)

def collect(base,conf,restore=False):
    todo=pending(base,conf)
    total=sum(len(c["jobs"]) for c in conf.values())
    coverage(base)
    backup=base/"collector.json"
    if todo or restore or (base/"modified").exists():
        runtime.boot()
        clean(base)
        if not backup.exists():dump(backup,telemetry.discover())
        cfg=load(backup)
        if restore:
            if (base/"modified").exists():undo(base,cfg)
            return
        runtime.ready("cart")
        try:
            save(base/"modified",b"1")
            telemetry.change(cfg)
            if not monitor.resources():raise RuntimeError("Нет kubelet stats")
            failures=0
            while todo:
                count=len(todo)
                try:
                    session(base,todo,conf,total)
                except (ValueError,RuntimeError,OSError,subprocess.SubprocessError) as e:
                    print("Остановка попытки:",e,flush=True)
                    if count!=len(todo):failures=0
                    failures+=1
                    runtime.boot()
                    clean(base)
                    todo=pending(base,conf)
                    if failures>=3:raise
                    time.sleep(30)
        finally:
            try:clean(base)
            finally:undo(base,cfg)
    if pending(base,conf):raise RuntimeError("Есть незавершённые опыты")
    if (base/"complete.json").exists():
        hashes=load(base/"complete.json")
        if all((base/p/k).exists() and journal.checksum(base/p/k)==v for p in conf for k,v in hashes[p].items()):
            print("Датасет уже собран",base)
            return
    rebuild(base,conf)
    print("Серия готова",base)

def undo(base,cfg):
    telemetry.change(cfg,True)
    (base/"modified").unlink(missing_ok=True)
    syncdir(base)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["plan","check","run","status","restore","bundle"],default="run",nargs="?")
    parser.add_argument("--pilot",action="store_true")
    parser.add_argument("--path",type=Path)
    parser.add_argument("--seed",type=int,default=42)
    a=parser.parse_args()
    base=a.path or Path("campaigns_full")/("pilot" if a.pilot else "main")
    if a.action=="status":
        if not (base/"series.json").exists():raise RuntimeError("Серия не найдена")
        for p in PARTS:
            path=base/p/"plan.json"
            if path.exists():
                print(p,len(list(path.parent.glob("*/done.json"))),"/",len(load(path)["jobs"]))
        if (base/"active.json").exists():print("Последний активный опыт",load(base/"active.json")["path"])
        return
    with app.lock():
        if a.action in ("plan","check"):
            jobs=[j for c in plans(a.seed,a.pilot).values() for j in c["jobs"]]
            for j in jobs:print(j["repeat"],j["scenario"],j["variant"],j["duration"],j["recovery"],j["extra_rps"])
            print(len(jobs),"опытов, минимальное время, ч:",(sum(j["duration"]+j["recovery"] for j in jobs)+300*(1 if a.pilot else 18))/3600)
            if a.action=="check":
                runtime.boot()
                runtime.ready("cart")
                print(telemetry.discover()["previous"],len(monitor.resources()),"pods")
                with ports() as urls:
                    Flags(urls[2]).validate(jobs)
                    print("Jaeger",len(app.read_url(urls[1]+"/services")["services"]))
                    print("Prometheus",app.prom.api(urls[0],"query",query="vector(1)")["result"])
            return
        if a.action!="run" and not (base/"series.json").exists():raise RuntimeError("Серия не найдена")
        if not a.path and a.action=="run":
            other=base.parent/("main" if a.pilot else "pilot")
            if (other/"modified").exists() or ((other/"active.json").exists() and load(other/"active.json")["path"]):
                raise RuntimeError(f"Сначала завершите восстановление {other} через restore")
        conf=init(base,a.seed,a.pilot)
        if a.action=="bundle":
            if pending(base,conf):raise RuntimeError("Серия не завершена")
            rebuild(base,conf)
        else:collect(base,conf,a.action=="restore")

if __name__=="__main__":
    os.umask(0o077)
    def cancel(*args):raise KeyboardInterrupt
    for sig in (signal.SIGTERM,signal.SIGHUP):signal.signal(sig,cancel)
    try:main()
    except KeyboardInterrupt:sys.exit("Пауза. Повторите исходную команду.")
    except Exception as e:sys.exit(f"Ошибка: {e}. Повторите исходную команду.")
