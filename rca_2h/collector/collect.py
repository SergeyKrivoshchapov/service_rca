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


def check(args):
    with build_opener(ProxyHandler({})).open(args.jaeger.rstrip("/")+"/services", timeout=10) as r:
        services = set(json.load(r)["services"])
    if not services:
        raise ValueError("Jaeger пока не видит сервисы")
    active = prom.check(args.prom, args.baseline, args.window)
    print(f"Jaeger: {len(services)} сервисов. Общих с p95: {len(active & services)}")
    if not services & active:
        raise ValueError("Нет общих имён сервисов")
    if args.source and args.source not in services | active:
        raise ValueError("Не найден сервис --source. Проверьте имя и нагрузку.")


def init(args):
    if args.mode == "record":
        check(args)
        input(f"После {args.baseline} мин штатной работы включите {args.scenario} и сразу нажмите Enter. ")
        start = int(time.time())
        try:
            print("Начало UTC", prom.iso(start), flush=True)
            input(f"Через {max(5,args.window)} мин выключите флаг и сразу нажмите Enter. ")
        finally:
            print("Убедитесь, что флаг выключен.")
        end = int(time.time())
    elif args.mode == "normal":
        start = end = int(time.time()) - args.lag
    else:
        start, end = args.start, args.end
    if end > time.time() or (args.mode != "normal" and end-start < args.window*60):
        raise ValueError(f"Нужно полное окно сбоя в прошлом. Отмечено {prom.iso(start)} — {prom.iso(end)}")
    folder = args.out / f"{args.mode}-{start}-{time.time_ns()}"
    folder.mkdir(parents=True)
    data = dict(mode="normal" if start==end else "incident",
                baseline_start=prom.iso(start-args.baseline*60), start=prom.iso(start), end=prom.iso(end),
                capture_end=prom.iso(end+60*args.recovery), window_seconds=args.window*60,
                step_seconds=60, scenario=args.scenario, source=args.source)
    dump(folder/"incident.json", data)
    return folder


def run(args):
    if args.mode == "check":
        check(args)
        return 0
    root = args.run or init(args)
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
        print(f"При обрыве повторите: python rca_2h/collector/collect.py resume '{root}'", flush=True)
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
            block,queries=prom.collect(cfg["prom"],a,b,window,cache,step=5 if fast else 60,seconds=fast)
            rows.extend(block)
        dump(root/"queries.json", queries)
        with TemporaryDirectory(dir=root) as tmp:
            tmpfile = Path(tmp)/"metrics.csv"
            prom.write_csv(tmpfile, rows)
            tmpfile.replace(metrics)
    graph.read_run(root)
    if start < end:
        scores = multi.rank(multi.read_run(root, meta), dict(zip(multi.METRICS,(1.,0.01,0.1))))
        name = "ranking_multi.csv"
        if not offline and not (root/name).exists():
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
        raise ValueError("Устаревший отчёт Kafka. Распакуйте весь архив 2.2 и выполните replay.")
    print("Сверка записей Kafka:", json.dumps(audit["consumer_record_check"], ensure_ascii=False))
    print("Связей по Span Link при повторяющемся offset=0:", audit["repeated_zero_links"])
    print("Идентификаторы Kafka:", json.dumps(audit["ids"], ensure_ascii=False))
    print("По группам:", json.dumps(audit["expected_groups"], ensure_ascii=False))
    print("Конфликтов:", audit["conflicts"], "неоднозначных:", audit["ambiguous"])
    report = dataset.build(root, graphdir, output/"dataset")
    print("Датасет:", output/"dataset"/"snapshots.jsonl")
    print("Статус:", "проверьте качество данных" if report["issues"] else "выгрузка завершена")
    return 2 if report["issues"] else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", action="version", version="rca_collect 3.0")
    sub = parser.add_subparsers(dest="mode", required=True)
    for mode, helptext in [
        ("check","Проверить API и SERVER-метрики"),("normal","Снять штатную работу"),
        ("record","Интерактивная запись с ручным флагом"),("export","Выгрузить прошедший инцидент"),
        ("resume","Продолжить сбор или дополнить старый запуск"),("replay","Повторить расчёт без сети")]:
        p = sub.add_parser(mode, help=helptext)
        if mode in ("resume","replay"):
            p.add_argument("run",type=Path)
        else:
            p.add_argument("--out",type=Path,default=Path("runs"))
            p.add_argument("--baseline","--minutes",type=int,default=10)
            p.add_argument("--window",type=int,choices=range(1,6),default=3)
        if mode in ("record","export"):
            p.add_argument("--scenario",required=True)
            p.add_argument("--source",required=True)
            p.add_argument("--recovery",type=int,default=0,help="минут после выключения")
        if mode=="export":
            for key in ("--start","--end"):
                p.add_argument(key,required=True,type=prom.parse_time)
        if mode!="replay":
            p.add_argument("--lag",type=int,default=75,help="запас на поступление данных, секунды")
            p.add_argument("--depth",type=int,default=200)
            p.add_argument("--prom",default=PROM)
            p.add_argument("--jaeger",default=JAEGER)
    parser.set_defaults(run=None, source=None, scenario=None, recovery=0)
    args = parser.parse_args()
    if args.mode!="replay" and (args.depth<1 or args.lag<0 or args.recovery<0):
        parser.error("Неверные --depth, --lag или --recovery")
    if not args.run and args.baseline < args.window+2:
        parser.error("Нужно не менее трёх окон нормы: baseline >= window + 2")
    if args.mode in ("record","export") and not (args.source.strip() and args.scenario.strip()):
        parser.error("Пустая метка")
    return run(args)


if __name__=="__main__":
    try:
        sys.exit(main())
    except (OSError,ValueError,TypeError,KeyError,EOFError,csv.Error,AttributeError) as e:
        sys.exit(f"Ошибка: {e}")
    except KeyboardInterrupt:
        sys.exit("Прервано. Проверьте, что флаг выключен.")
