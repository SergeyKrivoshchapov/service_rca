"""One shared reference per session, bounded acquisition and asynchronous postprocessing."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
import json
import os
import shutil
import time
import subprocess as sp

from capture import dump,load,save
from control import Flags,ports,digest
from monitor import Monitor, Stream, healthy, guard
import collect
from otel_rca_v2 import iso,parse_time

BUDGET = 7200
RESERVE = 60


def prepare(root,cfg,urls,meta):
    pu,ju,_=urls
    dump(root/"incident.json",meta)
    dump(root/"capture.json",dict(prom=pu,jaeger=ju,depth=cfg["depth"],stream=True,
         start=parse_time(meta["baseline_start"]),onset=parse_time(meta["start"]),
         end=parse_time(meta["end"]),stop=parse_time(meta["capture_end"]),window=cfg["window"]))


def assemble(root,cfg,urls):
    return collect.run(SimpleNamespace(mode="resume",run=root,prom=urls[0],jaeger=urls[1],lag=cfg["lag"]))


def reference(root,cfg,urls,flags):
    root.mkdir()
    t0=int(time.time())
    stop=t0+60*cfg["baseline"]
    monitor=Monitor(root,cfg["min_disk"])
    stream=Stream(root,t0,urls[1],cfg["lag"],cfg["depth"])
    stream.start()
    try:
        monitor.wait("normal",stop)
        if flags.read()!=flags.original:
            raise RuntimeError("Конфигурация изменилась во время нормы")
        meta=dict(mode="normal",baseline_start=iso(t0),start=iso(stop),end=iso(stop),
                  capture_end=iso(stop),window_seconds=20,step_seconds=5,
                  source=None,scenario=None)
        prepare(root,cfg,urls,meta)
        monitor.wait("export",stop+cfg["lag"])
    finally:
        stream.close()
    monitor.sample("export")
    if any(n.startswith(("flagd-","jaeger-","prometheus-","otel-collector")) for n in monitor.changed()):
        raise RuntimeError("Во время нормы перезапустился сборщик или flagd. Запустите resume")
    if assemble(root,cfg,urls):
        raise RuntimeError("Проблема общей нормы. Проверьте combined/dataset/quality.json и выполните resume")
    return meta


def inherit(ref,root):
    # Raw cache entries are immutable. Replacements use atomic rename.
    for name in ("prometheus","jaeger"):
        out=root/"raw"/name
        out.mkdir(parents=True,exist_ok=True)
        for src in (ref/"raw"/name).glob("*.json.gz"):
            try:
                os.link(src,out/src.name)
            except OSError:
                shutil.copyfile(src,out/src.name)
    history=[json.loads(line) for line in (ref/"kubernetes.jsonl").read_text().splitlines()]
    history=[s for s in history if s["phase"]=="normal"]
    save(root/"kubernetes.jsonl","".join(json.dumps(s)+"\n" for s in history).encode())
    return history


def observe(root,job,cfg,urls,flags,ref,deadline):
    normal=load(ref/"incident.json")
    key=job["scenario"]
    history=inherit(ref,root)
    monitor=Monitor(root,cfg["min_disk"])
    status=monitor.sample("preflight")
    for name in ("flagd","jaeger","prometheus","load-generator"):
        if not healthy(status,name):
            raise RuntimeError("Не готов "+name)
    if flags.read()!=flags.original:
        raise RuntimeError("Изменился исходный конфиг")
    flags.verify(key,"off")
    dump(root/"job.json",dict(**job,variant_value=flags.cfg["flags"][key]["variants"][job["variant"]],
                             flag_config_hash=digest(flags.original),reference=ref.name))
    if time.monotonic()+120+cfg["lag"]+RESERVE>deadline:
        raise RuntimeError("Недостаточно времени на опыт. Продолжите через resume")
    before=int(time.time())
    worker=None
    try:
        with flags.enabled(job,root,75) as proc:
            start=int(time.time())
            dump(root/"activated.json",dict(requested=iso(before),confirmed=iso(start)))
            worker=Stream(root,start,urls[1],cfg["lag"],cfg["depth"])
            worker.start()
            monitor.wait("incident",start+75,proc,lambda:flags.verify(key,job["variant"]))
            end=int(time.time())
        off=int(time.time())
        stop=off+45
        meta=dict(mode="incident",segmented=True,baseline_start=normal["baseline_start"],
                  baseline_end=normal["end"],start=iso(start),end=iso(end),on_requested=iso(before),
                  off_confirmed=iso(off),capture_end=iso(stop),step_seconds=5,
                  window_seconds=20,reference=ref.name,**job)
        prepare(root,cfg,urls,meta)
        monitor.wait("recovery",stop)
        monitor.sample("after")
    finally:
        if worker:
            worker.close()
    return monitor.changed(),worker.errors,history+monitor.history


def finish(app,root,job,cfg,urls,observation):
    try:
        assemble(root,cfg,urls)
        result=app.quality(root,job,*observation)
    except (ValueError,RuntimeError,KeyError,OSError,sp.SubprocessError) as error:
        result=dict(status="incomplete",issues=[str(error)])
        dump(root/"audit.json",result)
        print("Неполная запись",root,error,flush=True)
    dump(root/"state.json",dict(status=result["status"]))
    dump(root.parent/"done.json",dict(trial=root.name,status=result["status"]))
    print("Готово",job["scenario"],result["status"],flush=True)
    return result["status"]


