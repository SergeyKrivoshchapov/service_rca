import csv
from pathlib import Path
from capture import load
from scenarios import CASES,plan

PARTS=("train","validation","test")
EXPECTED={k:v[:2] for k,v in CASES.items() if v[0]}


def jobs(seed):
    items=[x for x in plan(seed=seed) if x["source"]]
    items.sort(key=lambda x:x["scenario"] in ("emailMemoryLeak","recommendationCacheFailure"))
    return items


def coverage(base):
    rows=[]
    for part in PARTS:
        path=base/part
        if not (path/"plan.json").exists():
            continue
        for i,j in enumerate(load(path/"plan.json")["jobs"],1):
            folder=path/f"{i:04d}"
            trial=None
            result={}
            if (folder/"done.json").exists():
                trial=folder/load(folder/"done.json")["trial"]
                result=load(trial/"audit.json")
            diag=result.get("diagnostic",{})
            rows.append(dict(split=part,scenario=j["scenario"],variant=j["variant"],source=j["source"],
                        status=result.get("status","pending"),signal=diag.get("signal_observed"),
                        recovery_high=diag.get("still_high"),windows=result.get("windows",{}).get("incident",0),
                        issues=" | ".join(result.get("issues",[]))))
    if rows:
        with (base/"coverage.csv").open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows)
    ok=[r for r in rows if r["status"] in ("captured","review") and r["windows"]>=12]
    print(f"Полные записи {len(ok)}/45, ожидаемый сигнал у {sum(r['signal'] is True for r in ok)}. См. {base/'coverage.csv'}",flush=True)
    return len(ok)==45
