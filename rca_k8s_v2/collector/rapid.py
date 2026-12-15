"""One shared reference per session, bounded acquisition and asynchronous postprocessing."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
import json
import os
import shutil
import time,math
import subprocess as sp

from capture import dump,load,save
import inject
from monitor import Monitor, Stream, healthy, guard
import collect
from otel_rca_v2 import iso,parse_time

BUDGET = 7200
RESERVE = 60


def prepare(root,cfg,urls,meta):
    pu,ju=urls
    dump(root/"incident.json",meta)
    dump(root/"capture.json",dict(prom=pu,jaeger=ju,depth=cfg["depth"],stream=True,
         start=parse_time(meta["baseline_start"]),onset=parse_time(meta["start"]),
         end=parse_time(meta["end"]),stop=parse_time(meta["capture_end"]),window=cfg["window"]))


def assemble(root,cfg,urls):
    return collect.run(SimpleNamespace(mode="resume",run=root,prom=urls[0],jaeger=urls[1],lag=cfg["lag"]))


def reference(root,cfg,urls):
    root.mkdir()
    t0=int(time.time())
    stop=t0+60*cfg["baseline"]
    monitor=Monitor(root,cfg["min_disk"])
    stream=Stream(root,t0,urls[1],cfg["lag"],cfg["depth"])
    stream.start()
    try:
        monitor.wait("normal",stop)
        meta=dict(mode="normal",baseline_start=iso(t0),start=iso(stop),end=iso(stop),
                  capture_end=iso(stop),window_seconds=20,step_seconds=5,
                  source=None,scenario=None)
        prepare(root,cfg,urls,meta)
        monitor.wait("export",stop+cfg["lag"])
    finally:
        stream.close()
    monitor.sample("export")
    if any(n.startswith(("jaeger-","prometheus-","otel-collector")) for n in monitor.changed()):
        raise RuntimeError("Во время нормы перезапустился сборщик. Запустите resume")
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


def observe(root,job,cfg,urls,ref):
    normal=load(ref/"incident.json")
    history=inherit(ref,root)
    monitor=Monitor(root,cfg["min_disk"])
    monitor.sample("preflight")
    dump(root/"job.json",dict(**job,reference=ref.name))
    before=int(time.time())
    worker=None
    try:
        with inject.enabled(root,job) as record:
            start=math.ceil(time.time())
            dump(root/"activated.json",dict(requested=iso(before),confirmed=iso(start)))
            worker=Stream(root,start,urls[1],cfg["lag"],cfg["depth"])
            worker.start()
            monitor.wait("incident",start+job["duration"],verify=lambda:inject.verify(record))
            inject.verify(record)
            end=start+job["duration"]
            if not end<=time.time()<=end+5:raise RuntimeError("Разрыв времени инцидента")
        off=int(time.time())

        stop=off+job["recovery"]
        meta=dict(mode="incident",segmented=True,baseline_start=normal["baseline_start"],
                  baseline_end=normal["end"],start=iso(start),end=iso(end),on_requested=iso(before),
                  off_confirmed=iso(off),capture_end=iso(stop),step_seconds=5,
                  window_seconds=20,reference=ref.name,**job)
        prepare(root,cfg,urls,meta)
        monitor.wait("recovery",stop)
        monitor.sample("after")
    finally:
        if worker:worker.close()
    return monitor.changed(),worker.errors,history+monitor.history
