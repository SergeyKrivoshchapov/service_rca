#!/usr/bin/env python3
"""Один каталог на один запуск OpenTelemetry Demo. Python 3.10+."""
import argparse
import csv
import json
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import build_opener, ProxyHandler

from capture import Cache, dump, load
import dataset
import jaeger_graph as graph
import otel_rca_v2 as prom
import rank_multi as multi

PROM = "http://127.0.0.1:9090"
JAEGER = "http://127.0.0.1:16686/jaeger/ui/api/v3"


def run(args):
    root = args.run
    print("Запуск:", root, flush=True)
    meta = load(root/"incident.json")
    begin,start,end,stop = [prom.parse_time(meta.get(k,meta["end"])) for k in
                            ("baseline_start","start","end","capture_end")]
    if not begin < start <= end <= stop or (start==end and meta.get("mode")!="normal"):
        raise ValueError("Неверные границы запуска")
    fast=meta.get("step_seconds")==5 and meta["window_seconds"]==20
    if not fast and (meta["window_seconds"] % 60 or meta.get("step_seconds",60)!=60):
        raise ValueError("Для этого сборщика нужен минутный шаг и окно в целых минутах")
    window = 20 if fast else meta["window_seconds"]//60
    if window < 1:
        raise ValueError("Нулевое окно")
    offline = args.mode=="replay"
    raw = root/"raw"
    settings = root/"capture.json"
    if not settings.exists():
        if offline:
            raise ValueError("Для replay нужен ранее собранный запуск")
        dump(settings, dict(prom=args.prom, jaeger=args.jaeger, depth=args.depth,
                            start=begin, onset=start, end=end, stop=stop, window=window))
    cfg = load(settings)
    if [cfg[k] for k in ("start","onset","end","stop","window")] != [begin,start,end,stop,window]:
        raise ValueError("Изменены границы уже записанного запуска")
    if not offline and cfg.get("stream"):
        # Auto forwards have ephemeral ports and must be replaced on manual resume.
        cfg["prom"], cfg["jaeger"] = args.prom, args.jaeger
    if not offline:
        print("При обрыве повторите команду запуска серии",flush=True)
        delay = stop + args.lag - time.time()
        if delay > 0:
            print(f"Жду восстановления и экспорта данных, ещё {delay:.0f} с", flush=True)
            time.sleep(delay)
    # Reuse a previous metrics.csv when attaching to an otel_rca_v2 run.
    metrics = root/"metrics.csv"
    if not metrics.exists():
        cache=Cache(raw/"prometheus", offline)
        intervals=[(begin,stop)]
        if meta.get("segmented"):
            intervals=[(begin,prom.parse_time(meta["baseline_end"])), (start,end),
                       (prom.parse_time(meta["off_confirmed"]), stop)]
        rows=[]
        for a,b in intervals:
            block,queries=prom.collect(cfg["prom"],a,b,window,cache,step=5 if fast else 60,seconds=fast,allow_empty=meta.get("cohort")=="outage" and a==start)
            rows.extend(block)
        dump(root/"queries.json", queries)
        with TemporaryDirectory(dir=root) as tmp:
            tmpfile = Path(tmp)/"metrics.csv"
            prom.write_csv(tmpfile, rows)
            tmpfile.replace(metrics)
    graph.read_run(root)
    if start < end:
        from protocol import SERVICES
        scores = multi.rank({k:v for k,v in multi.read_run(root, meta).items() if k in SERVICES}, dict(zip(multi.METRICS,(1.,0.01,0.1))))
        name = "ranking_multi.csv"
        if scores and not offline and not (root/name).exists():
            prom.write_csv(root/name, scores)
        print("Max-Deviation:", ", ".join(r["service"] for r in scores[:3] if r["rank"]) or "нет оценок")
    output = root/("replay-"+str(time.time_ns()) if offline else "combined")
    if (output/"dataset").exists():
        raise ValueError("Сбор уже завершён. Используйте replay для нового расчёта.")
    output.mkdir(exist_ok=True)
    graphdir = output/"graph"
    if not graphdir.exists():
        opts = argparse.Namespace(run=root, file=None, out=graphdir, depth=cfg["depth"],
                                  url=cfg["jaeger"], stream=cfg.get("stream",False), cache=Cache(raw/"jaeger",offline))
        graph.run(opts)
    if not (graphdir/"delivery.json").exists():
        raise ValueError("Для старого каталога графа запустите replay")
    print("Проверка сообщений:", graphdir/"delivery.json")
    audit = load(graphdir/"delivery.json")
    if "consumer_record_check" not in audit:
        raise ValueError("Неверный формат отчёта Kafka.")
    print("Сверка записей Kafka:", json.dumps(audit["consumer_record_check"], ensure_ascii=False))
    print("Связей по Span Link при повторяющемся offset=0:", audit["repeated_zero_links"])
    print("Идентификаторы Kafka:", json.dumps(audit["ids"], ensure_ascii=False))
    print("По группам:", json.dumps(audit["expected_groups"], ensure_ascii=False))
    print("Конфликтов:", audit["conflicts"], "неоднозначных:", audit["ambiguous"])
    report = dataset.build(root, graphdir, output/"dataset")
    print("Датасет:", output/"dataset"/"snapshots.jsonl")
    print("Статус:", "проверьте качество данных" if report["issues"] else "выгрузка завершена")
    return 2 if report["issues"] else 0


