"""Descriptive evidence, kept separate from model inputs."""
from statistics import median
import json
from capture import dump,load

def assess(root,j,obs,traffic):
    changed,errors,history=obs
    folder=root/"combined/dataset"
    quality=load(folder/"quality.json")
    issues=list(quality["issues"])
    notes=[]
    if any(n.startswith(("jaeger-","prometheus-","otel-collector")) for n in changed):
        issues.append("Перезапуск телеметрии")
    if quality["empty_windows"]:notes.append("Пустые окна при недоступности")
    source=j["source"]
    rows=[json.loads(line) for line in (folder/"snapshots.jsonl").read_text().splitlines()]
    stats={}
    for phase in ("normal","incident","recovery"):
        samples=[row for row in rows if row["phase"]==phase]
        if not samples:raise ValueError("Нет фазы "+phase)
        nodes=[next(n for n in x["nodes"] if n["service"]==source) for x in samples]
        # Non-overlapping windows only for approximate traffic counts
        calls=[e for x in samples[::4] for e in x["edges"] if source in (e["caller"],e["callee"])]
        times=[e["p95_ms"] for e in calls if e["callee"]==source and e["p95_ms"] is not None]
        stats[phase]=dict(windows=len(samples),calls=sum(e["observed_spans"] for e in calls),
             errors=sum(e["error_count"] for e in calls),incoming_p95_median=median(times) if times else None,
             absence=sum(n["pod_count"]==0 for n in nodes),
             resources=sum(n["cpu_cores"]!=None and n["memory_bytes"]!=None for n in nodes),
             red=sum(n["has_server_metrics"] for n in nodes),
             cpu_peak=max((n["cpu_cores"] for n in nodes if n["cpu_cores"]!=None),default=None))
    b,a=stats["normal"],stats["incident"]
    if a["windows"]<(j["duration"]-20)//5+1 or stats["recovery"]["windows"]<(j["recovery"]-20)//5+1:
        issues.append("Неполная фаза")
    if b["calls"]<3:notes.append("Мало вызовов в норме")
    if j["cohort"]=="outage":
        if a["absence"]!=a["windows"]:issues.append("Не подтверждено отсутствие Pod")
        signal=a["errors"]>0 or (b["calls"]>=3 and a["calls"]==0)
    else:
        if a["calls"]<3:notes.append("Мало вызовов в опыте")
        if a["resources"]<.8*a["windows"]:notes.append("Пропуски kubelet")
        before,now=b["incoming_p95_median"],a["incoming_p95_median"]
        signal=(now>max(before*1.5,before+10) if None not in (before,now) else None)
        if a["calls"] and b["calls"] and a["errors"]/a["calls"]>b["errors"]/b["calls"]+.05:signal=True
    if not signal:notes.append("Слабый или неизвестный эффект")
    if errors:notes.append("Повторы Jaeger")
    if source in ("chatbot","mcp") and not traffic.get(source,{}).get("ok") and j["cohort"]!="outage":
        notes.append("Нет успешных фоновых запросов")
    report=dict(status="incomplete" if issues else "review" if notes else "captured",details=stats,
        issues=issues,notes=notes,windows=quality["windows"],baseline_calls=b["calls"],incident_calls=a["calls"],
        resources=a["resources"],signal=signal,traffic=traffic,changed=changed,errors=errors)
    dump(root/"audit.json",report)
    if issues:raise RuntimeError(str(issues))
    print(report["status"],source,j["cohort"],notes,flush=True)
