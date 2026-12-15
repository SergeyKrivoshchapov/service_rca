"""Automated three-split experiment on local OpenTelemetry Demo."""
import argparse,sys,os,time,signal,subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parent/"collector"))
import campaign as app
import rapid,bundle,telemetry
from control import ports,Flags,reset,digest
from monitor import guard
from capture import dump,load
from protocol import jobs,PARTS,coverage

CFG=dict(baseline=3,window=20,lag=20,depth=200,min_disk=2)


def split(base,part,urls,flags,deadline):
    folder=base/part
    config=load(folder/"plan.json")
    pending=[(i,j) for i,j in enumerate(config["jobs"],1)
             if not (folder/f"{i:04d}"/"done.json").exists()]
    if not pending:
        return True
    if deadline-time.monotonic()<480:
        return False
    if flags.read()!=flags.original:
        raise RuntimeError("Изменены флаги")
    print("Серия",part,flush=True)
    ref=folder/f"reference-{time.time_ns()}"
    rapid.reference(ref,CFG,urls,flags)
    previous=None
    with ThreadPoolExecutor(max_workers=1) as pool:
        for i,j in pending:
            if time.monotonic()+210>deadline:
                return False
            if previous and previous.done():
                previous.result()
                app.index(folder,config)
                previous=None
            guard(folder,2)
            telemetry.verify(urls[0],seconds=12)
            root=folder/f"{i:04d}"/f"try-{time.time_ns()}"
            root.mkdir(parents=True)
            print(f"{part} [{i}/15] {j['scenario']} {root}",flush=True)
            dump(root/"state.json",dict(status="running"))
            try:
                obs=rapid.observe(root,j,CFG,urls,flags,ref,deadline)
            except BaseException as e:
                dump(root/"state.json",dict(status="interrupted",error=str(e)))
                print("При необходимости: python rca_2h/run.py restore-flag",root,flush=True)
                raise
            dump(root/"state.json",dict(status="exporting"))
            if previous:
                previous.result()
                app.index(folder,config)
            previous=pool.submit(rapid.finish,app,root,j,CFG,urls,obs)
        previous.result()
    return True


def rebuild(base):
    for part in PARTS:
        folder=base/part
        config=load(folder/"plan.json")
        app.index(folder,config)
        bundle.build(folder,config)
    return coverage(base)


def collect(base,seed,resume=False):
    import importlib.util
    if importlib.util.find_spec("torch") is None:
        raise RuntimeError("Установите torch в текущую venv до запуска")
    deadline=time.monotonic()+7200
    if not resume:
        base.mkdir(parents=True)
        for i,part in enumerate(PARTS):
            dump(base/part/"plan.json",dict(settings=CFG,jobs=jobs(seed+i),seed=seed+i))
    print("Каталог",base,"\nПродолжение: python rca_2h/run.py resume",base,flush=True)
    guard(base,2)
    if resume:
        for part in PARTS:
            p=load(base/part/"plan.json")
            if p["jobs"]!=jobs(p["seed"]):
                raise ValueError("Изменён план")
            for marker in (base/part).glob("*/done.json"):
                if load(marker)["status"]=="incomplete":
                    marker.rename(marker.with_name(f"failed-{time.time_ns()}.json"))
    cfg=telemetry.discover()
    backup=base/"collector.json"
    if backup.exists() and load(backup)["old"]!=cfg["old"]:
        raise RuntimeError("Проверьте конфигурацию. При необходимости выполните restore")
    dump(backup,cfg)
    with ports() as urls:
        flags=Flags(urls[2])
        flags.validate(jobs(seed))
        app.preflight(flags,jobs(seed),*urls[:2],dict(baseline=5,window=3))
        print("При аварии: python rca_2h/run.py restore",base,flush=True)
        try:
            telemetry.change(cfg)
            dump(base/"cadence.json",telemetry.verify(urls[0]))
            for part in PARTS:
                if not split(base,part,urls,flags,deadline):
                    print("Недостаточно времени на следующий опыт. Используйте resume")
                    break
                coverage(base)
        finally:
            try:
                telemetry.change(cfg,True)
            finally:
                rebuild(base)
    if not coverage(base):
        return 2
    print("Автоматическая проверка и обучение",flush=True)
    return subprocess.call([sys.executable,str(Path(__file__).with_name("evaluate.py")),str(base)])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["plan","check","run","resume","restore","restore-flag","bundle"])
    parser.add_argument("path",nargs="?",type=Path)
    parser.add_argument("--seed",type=int,default=42)
    a=parser.parse_args()
    if a.action=="plan":
        for i,part in enumerate(PARTS):
            print(part,*(f"{x['scenario']}={x['variant']}" for x in jobs(a.seed+i)))
        print("45 опытов по 75+45 с и три нормы по 180 с. Всего 99 мин без накладных расходов.")
        return 0
    if a.action not in ("run","check") and not a.path:
        parser.error("Нужен путь")
    with app.lock():
        if a.action=="check":
            cfg=telemetry.discover()
            print(cfg["workload"],cfg["cm"],"Текущий интервал",cfg["previous"])
            with ports() as urls:
                app.preflight(Flags(urls[2]),jobs(a.seed),*urls[:2],dict(baseline=5,window=3))
        elif a.action=="restore":
            telemetry.change(load(a.path/"collector.json"),True)
        elif a.action=="restore-flag":
            reset(a.path)
        elif a.action=="bundle":
            return 0 if rebuild(a.path) else 2
        else:
            return collect(a.path or Path("campaigns_2h")/f"series-{time.time_ns()}",a.seed,a.action=="resume")


if __name__=="__main__":
    os.umask(0o077)
    def cancel(*args):
        raise KeyboardInterrupt
    for sig in (signal.SIGTERM,signal.SIGHUP):
        signal.signal(sig,cancel)
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit("Остановлено. Проверьте flagd и восстановление Collector.")
    except (ValueError,RuntimeError,KeyError,OSError,subprocess.SubprocessError) as e:
        sys.exit(f"Ошибка: {e}")
