#!/usr/bin/env python3
"""Автоматические серии RCA. Только локальный kind-otel / otel-demo."""
import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import signal
import statistics
import sys
import time
from types import SimpleNamespace
import subprocess as sp
from contextlib import contextmanager

from capture import dump,load,save
from control import Flags,ports,reset,read_url,digest
from monitor import Monitor, Stream, pods, healthy, guard
from scenarios import plan, TARGET
from evidence import assess
import rapid
import bundle
import collect
import otel_rca_v2 as prom


def preflight(flags, jobs, prom_url, jaeger_url, settings):
    flags.validate(jobs)
    state=pods()
    for name in ("flagd","jaeger","prometheus","load-generator"):
        if not healthy(state,name):
            raise RuntimeError(f"Нет готового {name}. Проверьте pods")
    services=read_url(jaeger_url+"/services")["services"]
    if not services:
        raise RuntimeError("В Jaeger нет сервисов")
    now=int(time.time())
    rows,_=prom.collect(prom_url,now-settings["baseline"]*60,now,settings["window"])
    names={r["service"] for r in rows if r["p95_ms"] is not None}
    if not {"frontend","product-catalog"}<=names.intersection(services):
        raise RuntimeError("Пока нет общей телеметрии frontend и product-catalog. Дайте стенду поработать")
    print(f"Проверка пройдена. Jaeger: {len(services)}, p95: {len(names)}, flagd: {flags.pod}",flush=True)


def quality(root,job,changes,errors,history):
    out=root/"combined"
    report=load(out/"dataset/quality.json")
    delivery=load(out/"graph/delivery.json")
    issues=list(report["issues"])
    notes=list(report["warnings"])
    if changes:
        notes.append("Перезапуск/замена pod: "+", ".join(changes))
    if any(n.startswith(("jaeger-","prometheus-","otel-collector","flagd-")) for n in changes):
        issues.append("Перезапуск телеметрии или flagd")
    if report["missing_cells"]:
        notes.append("Есть пустые поля метрик")
    if report["without_baseline_edges"]:
        notes.append("Нет рёбер нормы: "+", ".join(report["without_baseline_edges"]))
    if errors:
        notes.append("Были повторы выгрузки")
    if delivery["conflicts"] or delivery["ambiguous"]:
        notes.append("Проверьте Kafka")
    source=job["source"]
    if source and source not in report["baseline_nodes"]:
        issues.append("Источник отсутствует в норме")
    for ph in ("normal","incident","recovery"):
        if report["windows"].get(ph,0)<1:
            issues.append("Нет окон "+ph)
    if report["windows"].get("incident",0)<2:
        notes.append("Менее двух окон сбоя")
    if job["scenario"]=="kafkaQueueProblems" and report["async_edges"]<2:
        issues.append("Нет обеих асинхронных связей в норме")
    if job["scenario"]=="productCatalogLockContention" and report["client_only_edges"]==0:
        notes.append("Не видны вызовы БД")
    with (root/"ranking_multi.csv").open() as f:
        rows=list(csv.DictReader(f))
    rank=next((r for r in rows if r["service"]==source),{})
    if source and rank.get("rank","")=="":
        notes.append("Max-Deviation не оценил источник")
    evidence={}
    with (out/"dataset/snapshots.jsonl").open() as f:
        snapshots=[json.loads(line) for line in f]
    for name in job["components"]:
        per={}
        for phase in ("normal","incident","recovery"):
            nodes=[n for s in snapshots if s["phase"]==phase for n in s["nodes"] if n["service"]==name]
            per[phase]={}
            for feature in ("p95_ms","requests_per_second","error_fraction"):
                vals=[n[feature] for n in nodes if n.get(feature) is not None]
                per[phase][feature]=statistics.median(vals) if vals else None
        evidence[name]=per
    # Structural checks only. Never filter runs based on whether the baseline guessed correctly.
    for phase in ("normal","incident","recovery"):
        edges=[e for s in snapshots if s["phase"]==phase for e in s["edges"]
               if e["caller"] in job["components"] or e["callee"] in job["components"]]
        if not edges:
            notes.append(f"Нет наблюдаемых вызовов для целевых компонентов: {phase}")
    if not source:
        notes.append("Нет единственной однозначной метки")
    check=assess(job,snapshots,history)
    if check["signal_observed"] is not True:
        notes.append("Ожидаемый сигнал слабый или недостаточно данных")
    if check["still_high"]:
        notes.append("Сигнал остаётся высоким в период восстановления")
    review=not source or not check["signal_observed"] or check["still_high"] or job["cohort"]!="single"
    status="incomplete" if issues else "review" if review else "captured"
    result=dict(status=status,issues=issues,notes=notes,windows=report["windows"],
                source_rank=rank.get("rank"),diagnostic=check,medians=evidence,
                restarts=changes,stream_errors=errors)
    dump(root/"audit.json",result)
    return result


def index(base, config):
    rows=[]
    for i,job in enumerate(config["jobs"],1):
        parent=base/f"{i:04d}"
        for trial in sorted(parent.glob("try-*")):
            state=load(trial/"state.json") if (trial/"state.json").exists() else {}
            report=load(trial/"audit.json") if (trial/"audit.json").exists() else {}
            rows.append(dict(id=i,scenario=job["scenario"],variant=job["variant"],repeat=job["repeat"],
                             source=job["source"],cohort=job["cohort"],status=state.get("status","interrupted"),
                             signal=report.get("diagnostic",{}).get("signal_observed"),rank=report.get("source_rank"),path=str(trial.relative_to(base))))
    import io
    buf=io.StringIO()
    w=csv.DictWriter(buf,fieldnames="id scenario variant repeat source cohort status signal rank path".split())
    w.writeheader()
    w.writerows(rows)
    save(base/"index.csv",buf.getvalue().encode())
    return rows


@contextmanager
def lock():
    path=Path.home()/".cache"/"otel-rca"
    path.mkdir(parents=True,exist_ok=True)
    with (path/"kind-otel.lock").open("a") as f:
        try:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Уже запущена серия на kind-otel")
        yield


