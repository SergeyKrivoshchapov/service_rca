"""Resumable RCA experiment on a single local kind cluster."""
import argparse,sys,os,time,signal,subprocess,json,shutil
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/"collector"))
import inject,copy
from audit import assess
import rapid,bundle,telemetry,runtime,journal,monitor
from control import ports,read_url
from capture import dump,load,save,syncdir
from protocol import schedule,PARTS,coverage,SERVICES

CFG=dict(baseline=5,window=20,lag=20,depth=200,min_disk=5)

def plans(seed,pilot):
    cfg={**CFG,"baseline":2} if pilot=="quick" else dict(CFG)
    return {p:dict(settings=cfg,seed=seed,jobs=schedule(p,seed,pilot)) for p in (("train",) if pilot else PARTS)}

def minimum(conf):
    total=0
    for part in conf.values():
        jobs=part["jobs"]
        settings=part["settings"]
        blocks=len({j["block"] for j in jobs})
        total+=blocks*(60*settings["baseline"]+settings["lag"])
        total+=sum(j["duration"]+j["recovery"]+settings["lag"]+10 for j in jobs)
    return total

def describe(conf):
    n=sum(len(c["jobs"]) for c in conf.values())
    t=minimum(conf)
    print(f"{n} опытов. С плановыми паузами от {t//3600} ч {t%3600//60} мин {t%60} с + подготовка, обновление Pod и обработка.",flush=True)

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

def set_active(base,root):
    dump(base/"active.json",dict(path=str(root.relative_to(base)) if root else None))
    journal.barrier(base)

def clean(base):
    path=base/"active.json"
    if not path.exists() or not load(path)["path"]:return
    root=base/load(path)["path"]
    inject.rollback(root)
    if not (root.parent/"done.json").exists():
        dump(root/"state.json",dict(status="interrupted"))
    set_active(base,None)

class Pause(Exception):
    pass

def session(base,todo,conf,total,deadline):
    with ports() as urls,runtime.traffic() as counts:
        telemetry.verify(urls[0],seconds=150)
        for p,c in conf.items():
            cfg=c.get("settings",CFG)
            for block_id in sorted({j["block"] for a,i,j in todo if a==p}):
                block=[(i,j) for a,i,j in todo if a==p and j["block"]==block_id]
                part=base/p
                first=block[0][1]
                reserve=cfg["baseline"]*60+cfg["lag"]+first["duration"]+first["recovery"]+60
                if deadline and time.monotonic()+reserve>deadline:raise Pause
                start_ref=time.monotonic()
                ref=part/f"reference-{time.time_ns()}"
                rapid.reference(ref,cfg,urls)
                ref_duration=time.monotonic()-start_ref
                dump(ref/"traffic.json",copy.deepcopy(counts))
                for i,j in block:
                    if deadline and time.monotonic()+j["duration"]+j["recovery"]+60>deadline:raise Pause
                    started=time.monotonic()
                    monitor.guard(base,cfg["min_disk"])
                    runtime.ready(SERVICES)
                    telemetry.verify(urls[0],seconds=60)
                    if deadline and time.monotonic()+j["duration"]+j["recovery"]+60>deadline:raise Pause
                    root=part/f"{i:04d}"/f"try-{time.time_ns()}"
                    root.mkdir(parents=True)
                    dump(root/"planned.json",j)
                    set_active(base,root)
                    before=copy.deepcopy(counts)
                    print(f"{p} {i}/{len(c['jobs'])} {j['scenario']} {j['variant']} {root}",flush=True)
                    obs=rapid.observe(root,j,cfg,urls,ref)
                    delta={s:{k:v-before.get(s,{}).get(k,0) for k,v in x.items()} for s,x in copy.deepcopy(counts).items()}
                    rapid.assemble(root,cfg,urls)
                    assess(root,j,obs,delta)
                    runtime.stable(urls[0],root,ref,j["source"])
                    dump(root/"elapsed.json",dict(reference_s=ref_duration,trial_s=time.monotonic()-started))
                    journal.commit(root,j,ref)
                    set_active(base,None)
                    todo.remove((p,i,j))
                    coverage(base)
                    print(f"{total-len(todo)}/{total}. Осталось минимум {sum(x['duration']+x['recovery'] for _,_,x in todo)/3600:.2f} ч",flush=True)

def forecast(base):
    if base.name!="quick":return
    rows=[]
    for marker in sorted((base/"train").glob("*/done.json")):
        m=load(marker)
        elapsed=load(marker.parent/m["trial"]/"elapsed.json")
        j=m["job"]
        rows.append((elapsed["reference_s"]-120,elapsed["trial_s"]-j["duration"]-j["recovery"]))
    if len(rows)!=3:return
    estimate=15*(300+sum(t[0] for t in rows)/3)+90*sum(300+t[1] for t in rows)
    estimate=max(estimate,minimum(plans(42,False)))
    print(f"Оценка основной серии по 3 пробам ≈ {estimate/3600:.1f} ч без подготовки и повторов. Скорость других сервисов может отличаться.")
    dump(base/"forecast.json",dict(estimated_hours=round(estimate/3600,2),sample_size=3))

def cluster(base):
    uid=runtime.boot()
    path=base/"cluster.json"
    if path.exists() and load(path)["namespace_uid"]!=uid:
        raise RuntimeError("Пространство имён заменено. Продолжение запрещено")
    dump(path,dict(namespace_uid=uid))
    clean(base)

def collect(base,conf,restore=False,deadline=None):
    if (base/"active.json").exists() and load(base/"active.json")["path"]:
        cluster(base)
    todo=[] if restore else pending(base,conf)
    total=sum(len(c["jobs"]) for c in conf.values())
    coverage(base)
    backup=base/"collector.json"
    if todo or restore or (base/"modified").exists():
        cluster(base)
        if restore and not (base/"modified").exists():return
        if not backup.exists():dump(backup,telemetry.discover())
        cfg=load(backup)
        if restore:
            if (base/"modified").exists():undo(base,cfg)
            return
        inv=runtime.preflight()
        inv_file=base/"inventory.json"
        if inv_file.exists() and load(inv_file)!=inv:
            raise RuntimeError("Изменены Deployment или образы. Нужна отдельная серия")
        dump(inv_file,inv)
        try:
            save(base/"modified",b"1")
            telemetry.change(cfg)
            if not monitor.resources():raise RuntimeError("Нет kubelet stats")
            failures=0
            while todo:
                count=len(todo)
                try:
                    session(base,todo,conf,total,deadline)
                except Pause:
                    print("Пауза по лимиту сессии. Продолжение той же командой")
                    return
                except (ValueError,RuntimeError,OSError,subprocess.SubprocessError) as e:
                    print("Остановка попытки:",e,flush=True)
                    if count!=len(todo):failures=0
                    failures+=1
                    cluster(base)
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
            forecast(base)
            print("Датасет уже собран",base)
            return
    rebuild(base,conf)
    forecast(base)
    print("Серия готова",base)

def undo(base,cfg):
    telemetry.change(cfg,True)
    (base/"modified").unlink(missing_ok=True)
    syncdir(base)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["plan","check","run","status","restore","bundle"],default="run",nargs="?")
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--pilot",action="store_true")
    mode.add_argument("--quick",action="store_true",help="Три опыта, мягкий лимит 20 мин")
    parser.add_argument("--hours",type=float,help="Мягкий лимит сессии")
    parser.add_argument("--seed",type=int,default=42)
    a=parser.parse_args()
    if a.hours is not None and not 0<a.hours<10000:parser.error("--hours > 0")
    if a.quick:
        a.pilot="quick"
        a.hours=min(a.hours or 1/3,1/3)
    deadline=time.monotonic()+a.hours*3600 if a.hours else None
    base=Path("campaigns_k8s")/("quick" if a.quick else "pilot" if a.pilot else "main")
    if a.action=="status":
        if not (base/"series.json").exists():raise RuntimeError("Серия не найдена")
        for p in PARTS:
            path=base/p/"plan.json"
            if path.exists():
                print(p,len(list(path.parent.glob("*/done.json"))),"/",len(load(path)["jobs"]))
        if (base/"active.json").exists():print("Последний активный опыт",load(base/"active.json")["path"])
        return
    with runtime.lock():
        if a.action in ("plan","check"):
            jobs=[j for c in plans(a.seed,a.pilot).values() for j in c["jobs"]]
            for j in jobs:print(j["repeat"],j["scenario"],j["variant"],j["duration"],j["recovery"],j["block"])
            describe(plans(a.seed,a.pilot))
            if a.action=="check":
                runtime.boot()
                runtime.preflight()
                print("Исходный интервал экспорта",telemetry.discover()["previous"],len(monitor.resources()),"pods")
                with ports() as urls:

                    print("Jaeger",len(read_url(urls[1]+"/services")["services"]))
                    print("Prometheus",telemetry.prom.api(urls[0],"query",query="vector(1)")["result"])
                print("Проверка стенда пройдена. Интервал 5 с проверяется при запуске.")
            return
        if a.action!="run" and not (base/"series.json").exists():raise RuntimeError("Серия не найдена")
        if a.action=="run":
            for old in (Path("campaigns_150/main"),Path("campaigns_150/pilot")):
                if (old/"modified").exists() or ((old/"active.json").exists() and load(old/"active.json").get("path")):
                    raise RuntimeError(f"Есть незакрытая серия {old}. Выполните откат через прежний сборщик")
        if a.action in ("run","restore"):
            for folder,flag in (("quick"," --quick"),("pilot"," --pilot"),("main","")):
                other=base.parent/folder
                if other==base:continue
                if (other/"modified").exists() or ((other/"active.json").exists() and load(other/"active.json")["path"]):
                    raise RuntimeError("Сначала выполните bash rca_k8s_v2/launch.sh restore"+flag)
        conf=init(base,a.seed,a.pilot)
        if a.action=="run":
            describe(conf)
            if a.quick:print("Короткая проверка. Мягкий лимит 20 минут. При паузе повторите команду.",flush=True)
        if a.action=="bundle":
            if pending(base,conf):raise RuntimeError("Серия не завершена")
            rebuild(base,conf)
        else:collect(base,conf,a.action=="restore",deadline)

if __name__=="__main__":
    os.umask(0o077)
    def cancel(*args):raise KeyboardInterrupt
    for sig in (signal.SIGTERM,signal.SIGHUP):signal.signal(sig,cancel)
    try:main()
    except KeyboardInterrupt:sys.exit("Пауза. Повторите исходную команду.")
    except Exception as e:sys.exit(f"Ошибка: {e}. Повторите исходную команду.")
