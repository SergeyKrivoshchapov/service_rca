import csv,random,io
from capture import load,save
from scenarios import CASES,plan

COUNTS={"train":10,"validation":3,"test":5}
PARTS=tuple(COUNTS)
EXPECTED={k:v[:2] for k,v in CASES.items() if v[0]}
FAST=set("adFailure aiSlowResponse cartFailure intlShippingSlowdown paymentFailure paymentUnreachable productCatalogFailure".split())
PILOT={"emailMemoryLeak","failedReadinessProbe","aiRunawayAgent"}
LEVELS={"emailMemoryLeak":["10x","100x","1000x"]}
for k in ("cartFailure","paymentFailure"):
    LEVELS[k]=["25%","50%","75%"]
for k in ("aiSlowResponse","intlShippingSlowdown"):
    LEVELS[k]=["5sec","10sec"]

def schedule(part,seed,pilot=False):
    rng=random.Random(seed+PARTS.index(part)*1000)
    count=1 if pilot else COUNTS[part]
    def balanced(values):
        result=[]
        while len(result)<count:
            result+=rng.sample(values,len(values))
        return result
    rates=balanced([0,.5,1])
    variants={k:balanced(v) for k,v in LEVELS.items()}
    jobs=[]
    for i in range(count):
        block=[j for j in plan(seed=rng.randrange(2**32)) if j["source"] and (not pilot or j["scenario"] in PILOT)]
        for j in block:
            k=j["scenario"]
            if k in variants and not pilot:
                j["variant"]=variants[k][i]
            d,r=(120,60) if k in FAST else (300,180) if k=="emailMemoryLeak" else (180,120)
            j.update(repeat=i+1,duration=d,recovery=r,extra_rps=rates[i] if not pilot else .5)
        jobs.extend(block)
    return jobs

def coverage(base):
    rows=[]
    for part in PARTS:
        path=base/part
        if not (path/"plan.json").exists():continue
        for i,j in enumerate(load(path/"plan.json")["jobs"],1):
            folder=path/f"{i:04d}"
            result={}
            trial=""
            if (folder/"done.json").exists():
                trial=load(folder/"done.json")["trial"]
                result=load(folder/trial/"audit.json")
            diag=result.get("diagnostic",{})
            rows.append(dict(split=part,id=i,trial=trial,scenario=j["scenario"],variant=j["variant"],
                source=j["source"],repeat=j["repeat"],extra_rps=j["extra_rps"],
                status=result.get("status","pending"),signal=diag.get("signal_observed"),
                recovery_high=diag.get("still_high"),windows=result.get("windows",{}).get("incident",0),
                calls=result.get("calls"),issues=" | ".join(result.get("issues",[]))))
    buf=io.StringIO()
    w=csv.DictWriter(buf,fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)
    save(base/"coverage.csv",buf.getvalue().encode())
    ok=[r for r in rows if r["trial"]]
    print(f"Приняты {len(ok)}/{len(rows)}, сигнал {sum(r['signal'] is True for r in ok)}",flush=True)
    return len(ok)==len(rows)
