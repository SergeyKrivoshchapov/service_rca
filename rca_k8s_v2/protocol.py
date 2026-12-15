"""Pre-registered, blocked experiment. One target and one intervention per trial."""
import random,csv,io
from capture import save,load
SERVICES=tuple("frontend frontend-proxy cart checkout payment shipping currency quote product-catalog recommendation ad email image-provider accounting fraud-detection agent chatbot mcp".split())
FAULTS={"outage":"0 replicas","delay":"150ms","cpu":"50m"}
COUNTS={"train":3,"validation":1,"test":1}
PARTS=tuple(COUNTS)
STEPS=33
EXPECTED={s+"."+f for s in SERVICES for f in FAULTS}
QUICK=(("cart","outage"),("product-catalog","delay"),("currency","cpu"))

def schedule(part,seed,pilot=False):
    if pilot=="quick":
        return [dict(source=s,scenario=s+"."+kind,cohort=kind,variant=FAULTS[kind],
                     repeat=1,block=1,duration=60,recovery=60) for s,kind in QUICK]
    rng=random.Random(seed+100*PARTS.index(part))
    result=[]
    for rep in range(1,1+(1 if pilot else COUNTS[part])):
        # Each block contains every service exactly once. Rotation balances mechanisms.
        starts=list(range(3))*6
        rng.shuffle(starts)
        for block in range(1 if pilot else 3):
            batch=[]
            for s,index in zip(SERVICES,starts):
                kind=list(FAULTS)[(index+block)%3]
                batch.append(dict(source=s,scenario=s+"."+kind,cohort=kind,variant=FAULTS[kind],
                                  repeat=rep,block=3*(rep-1)+block+1,
                                  duration=60 if pilot else 180,recovery=60 if pilot else 120))
            rng.shuffle(batch)
            result.extend(batch)
    return result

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
            rows.append(dict(split=part,id=i,source=j["source"],fault=j["cohort"],variant=j["variant"],
                repeat=j["repeat"],status=result.get("status","pending"),signal=result.get("signal"),
                windows=result.get("windows",{}).get("incident",0),baseline_calls=result.get("baseline_calls"),
                incident_calls=result.get("incident_calls"),resources=result.get("resources"),
                notes=" | ".join(result.get("notes",[])),trial=trial))
    buf=io.StringIO()
    w=csv.DictWriter(buf,fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)
    save(base/"coverage.csv",buf.getvalue().encode())
    ok=[r for r in rows if r["trial"]]
    print(f"Принято {len(ok)}/{len(rows)}, review {sum(r['status']=='review' for r in ok)}",flush=True)
