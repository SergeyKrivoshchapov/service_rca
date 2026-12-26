#!/usr/bin/env python3
"""Read-only RCA observability audit. Run from service_rca. Requires NumPy."""
import argparse
import csv
import gzip
import hashlib
import itertools
import json
import math
import os
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
import tempfile
import sys

# Small matrix multiplications; avoid spawning a large BLAS pool.
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np

MODES = ("full", "fixed", "variable")
PARTS = ("train", "validation", "test")
SERVICES = ("frontend frontend-proxy cart checkout payment shipping currency quote "
            "product-catalog recommendation ad email image-provider accounting "
            "fraud-detection agent chatbot mcp").split()
ACTIVE = [s for s in SERVICES if s not in ("accounting", "fraud-detection")]
METHODS = ("mlp", "lstm", "transformer", "flow_v2_local", "mlp_pool",
           "graphsage", "gat", "graph_transformer", "flow_v1", "flow_v2",
           "flow_v2_ce", "flow_v3")
SEEDS = (42, 43, 44)
FIXED = {"payment", "cart", "email"}
METRICS = ("accuracy", "macro_f1", "auroc", "mean_rank", "median_ms")
NS = 10**9
INPUTS = ("incident.json", "audit.json", "fine/dataset/snapshots.jsonl",
          "combined/dataset/snapshots.jsonl", "combined/graph/spans.jsonl.gz",
          "combined/graph/async_timing.csv")


def req(ok, what):
    if not ok:
        raise ValueError(what)


def js(path):
    return json.loads(path.read_text())


def read(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    rows = list(rows)
    if not rows:
        return
    with path.open("x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def stamp(s):
    return int(datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp())


def plan(run, base, repo, verify):
    cfg = js(run / "settings.json")
    req(cfg["candidates"] == ACTIVE and cfg["methods"] == list(METHODS)
        and cfg["seeds"] == list(SEEDS), "Неожиданный протокол")
    req(cfg["series"] == sha(base / "series.json"), "Изменился series.json")
    changes = [p for p, h in cfg["code"].items()
               if not (repo / p).is_file() or sha(repo / p) != h]
    original = ("rca_observe/inputs.py", "rca_observe/experiment.py")
    req(all(p in cfg["code"] for p in original), "Нет отпечатков исходного кода")
    if changes:
        print("ВНИМАНИЕ: отличаются файлы кода:", ", ".join(changes))
    rows = read(run / "masks.csv")
    req(len(rows) == 384 and len({(r["split"], r["trial"]) for r in rows}) == 384,
        "Неверное число инцидентов")
    recorded = cfg["plan"]
    req(len(recorded) == len(rows) and all(
        {k: str(v) for k, v in a.items()} == b for a, b in zip(recorded, rows)),
        "masks.csv отличается от settings.json")
    specs = js(base / "series.json")["jobs"]
    manifests = {}
    verified = {}
    intervals = defaultdict(set)
    last = -1
    for part, count in zip(PARTS, (192, 96, 96)):
        chosen = [r for r in rows if r["split"] == part]
        req(len(chosen) == count, part)
        req(Counter(r["source"] for r in chosen) == Counter({s: count//16 for s in ACTIVE}), part)
        n = count // 32
        req(Counter((r["source"], r["fault"]) for r in chosen) ==
            Counter({(s, f): n for s in ACTIVE for f in ("delay", "outage")}), part+" баланс")
        req(all(not r["full"] and set(r["fixed"].split()) == FIXED and
                len(r["variable"].split()) == len(set(r["variable"].split())) == 3 and
                set(r["variable"].split()) <= set(ACTIVE) for r in chosen), part+" маски")
        for fault in ("delay", "outage"):
            subset = [r for r in chosen if r["fault"] == fault]
            req(Counter(s for r in subset for s in r["variable"].split()) ==
                Counter({s: 3*n for s in ACTIVE}), part+" баланс масок")
            req(sum(r["source"] in r["variable"].split() for r in subset) == 3*n,
                part+" баланс скрытых целей")
        print(part, count, "маски OK")
        for r in chosen:
            subset = base / part
            root = subset / r["trial"]
            marker = root.parent / "done.json"
            req(root.resolve().is_relative_to(subset.resolve()) and
                sha(marker) == r["marker"], "Изменён маркер "+str(marker))
            done = js(marker)
            job = specs[part][int(root.parent.name)-1]
            req(root.name == done["trial"] and job == done["job"] and
                (job["source"], job["cohort"], str(job["variant"])) ==
                (r["source"], r["fault"], r["variant"]), "Разметка "+str(root))
            m = js(root / "incident.json")
            a, b = stamp(m["baseline_start"]), stamp(m["start"])
            req(stamp(m["baseline_end"]) == a+120 <= b and stamp(m["end"]) == b+60,
                str(root))
            ref = subset / m["reference"]
            req(ref.resolve().parent == subset.resolve(), str(ref))
            intervals[part].update(((a, a+120, "normal"), (b, b+60, "incident")))
            manifests[part, r["trial"]] = (root, ref, a, b)
            if verify:
                files = [root / p for p in INPUTS]
                files += [p / "modalities" / (phase+ext)
                          for p, phase in ((root,"incident"),(ref,"normal"))
                          for ext in (".json",".jsonl.gz")]
                for p in files:
                    req(p.resolve().is_relative_to(subset.resolve()), str(p))
                    if p not in verified:
                        verified[p] = sha(p)
                    req(verified[p] == done["sha256"][str(p.relative_to(subset))],
                        "Изменилось содержимое "+str(p))
        cur = intervals[part]
        req(len([x for x in cur if x[2] == "incident"]) == count, part+" повтор инцидента")
        for x,y in itertools.combinations(sorted(cur),2):
            req(x[1] <= y[0] or y[1] <= x[0], part+" пересечение интервалов "+str((x,y)))
        req(min(x[0] for x in cur) >= last, "Пересечение разделов или нарушение хронологии")
        last = max(x[1] for x in cur)
    print("Разделение train/validation/test OK. SHA256 входов:", len(verified))
    return rows, manifests, changes


def coverage(run, rows, out):
    details = {}
    sums = []
    for mode in MODES:
        for part in PARTS:
            data = read(run / mode / (part+"_coverage.csv"))
            expected = {r["trial"]: r for r in rows if r["split"] == part}
            req(len(data) == len(expected) and {r["trial"] for r in data} == set(expected),
                mode+"/"+part)
            c = Counter()
            for r in data:
                m = expected[r["trial"]]
                req(set(r["hidden"].split()) == set(m[mode].split()), str(r))
                nums = {k:int(r[k]) for k in ("clients", "paired", "peer_only", "hidden_peer",
                                                "unresolved", "kafka", "edges")}
                req(min(nums.values()) >= 0 and
                    nums["clients"] == nums["paired"]+nums["peer_only"]+nums["unresolved"]
                    and nums["hidden_peer"] <= nums["peer_only"], str(r))
                details[mode,part,r["trial"]] = nums
                c.update(nums)
            sums.append(dict(mode=mode,split=part,**c,
                             unresolved_pct=100*c["unresolved"]/max(c["clients"],1),
                             resolved_pct=100*(c["paired"]+c["peer_only"])/max(c["clients"],1)))
    write(out/"client_coverage.csv", sums)
    print("\nCLIENT — спаны, допущенные по времени и наблюдаемости")
    print(f'{"Сценарий":12} {"Split":12} {"Всего":>10} {"Пары":>10} {"Peer":>10} {"Без ребра":>10} {"%":>8} {"К скрытым":>10}')
    for r in sums:
        print(f'{r["mode"]:12} {r["split"]:12} {r["clients"]:10} {r["paired"]:10} '
              f'{r["peer_only"]:10} {r["unresolved"]:10} {r["unresolved_pct"]:8.2f} {r["hidden_peer"]:10}')
    return details


def peer_name(raw):
    peer = (raw or "").lower().split(":")[0].rstrip(".")
    if peer.endswith((".otel-demo.svc.cluster.local",".otel-demo.svc",".otel-demo")):
        peer = peer.split(".")[0]
    return peer


def raw_spans(root,a,b):
    # Reproduce time and kind filtering in the original graph() while retaining
    # excluded and boundary-crossing SERVERs for diagnosis only.
    spans = [{},{}]
    all_servers = defaultdict(list)
    context = {}
    with gzip.open(root/"combined/graph/spans.jsonl.gz","rt") as f:
        for line in f:
            r = json.loads(line)
            if r["kind"] in ("PRODUCER", "CONSUMER", "INTERNAL"):
                context[r["trace_id"],r["span_id"]] = r
            if r["kind"] == "SERVER":
                all_servers[r["trace_id"],r["parent"]].append(r)
            if r["service"] not in SERVICES or r["operation"].lower().startswith("k6/"):
                continue
            if r["kind"] not in ("CLIENT","SERVER","PRODUCER","CONSUMER"):
                continue
            j = int(r["start_ns"] >= b*NS)
            x = (a,b)[j]*NS
            if x <= r["start_ns"] <= r["end_ns"] <= x+(60 if j else 120)*NS:
                spans[j][r["trace_id"],r["span_id"]] = r
    return spans, all_servers, context


def classify(spans, all_servers, hide):
    # Each retained CLIENT is counted once, not once per overlapping window.
    mapping = defaultdict(set)
    reasons = Counter()
    by_service = Counter()
    totals = Counter()
    for j,d in enumerate(spans):
        sp = {k:r for k,r in d.items() if r["service"] not in hide}
        children = defaultdict(list)
        for r in sp.values():
            if r["kind"] == "SERVER":
                children[r["trace_id"],r["parent"]].append(r)
        for k,r in sp.items():
            if r["kind"] != "CLIENT":
                continue
            u = r["service"]
            ds = [x for x in children[k] if x["service"] != u]
            if j == 0:
                if len(ds) == 1:
                    mapping[u,r["operation"]].add(ds[0]["service"])
                continue
            totals["clients"] += 1
            if len(ds) == 1:
                reason = "paired"
            else:
                peer = peer_name(r.get("peer"))
                options = mapping[u,r["operation"]]
                if not peer and len(options) == 1:
                    peer = next(iter(options))
                if peer in SERVICES and peer != u and not ds:
                    reason = "peer_only"
                    totals["hidden_peer"] += peer in hide
                elif len(ds) > 1:
                    reason = "ambiguous_visible_servers"
                else:
                    other = [x for x in all_servers.get(k, []) if x["service"] != u]
                    # Priority is explicit; categories are mutually exclusive.
                    if (peer and peer not in SERVICES and peer != u):
                        reason = ("known_infrastructure" if peer in
                                  {"astronomy-db","valkey-cart","kafka","opensearch","flagd"}
                                  else "external_or_unrecognized_peer")
                    elif any(x["service"] not in SERVICES for x in other):
                        reason = "server_outside_model"
                    elif any(x["service"] in hide for x in other):
                        reason = "server_hidden_no_valid_peer"
                    elif other:
                        reason = "server_outside_phase_or_boundary"
                    elif children[k] or peer == u:
                        reason = "same_service"
                    elif len(options) > 1:
                        reason = "ambiguous_normal_operation"
                    elif not peer:
                        reason = "no_server_no_peer"
                    else:
                        reason = "unresolved_other"
            totals[reason if reason in ("paired","peer_only") else "unresolved"] += 1
            reasons[reason] += 1
            by_service[u,reason] += 1
    return totals,reasons,by_service


def async_check(root, spans, context, hide, a, b, graph):
    """Compare retained precomputed async pairs with independent visible matching."""
    def obj(r):
        r=dict(r)
        for k in ("links","link_ids"):
            r[k]=tuple(tuple(x) for x in r.get(k,()))
        return graph.Span(**r)
    ctx={k:obj(r) for k,r in context.items() if r["service"] not in hide}
    saved=Counter()
    for r in read(root/"combined/graph/async_timing.csv"):
        k=(r["producer_trace"],r["producer_span"])
        l=(r["consumer_trace"],r["consumer_span"])
        if k in spans[1] and l in spans[1] and k in ctx and l in ctx:
            if ctx[k].kind=="PRODUCER" and ctx[l].kind=="CONSUMER":
                saved[k,l]+=1
    def rematch(context):
        matcher=graph.delivery.Matcher(context)
        result=Counter()
        for k,r in context.items():
            if k not in spans[1] or r.kind!="CONSUMER":
                continue
            refs=graph.producer_refs(r,context,Counter())
            for p,_,_ in matcher.match(r,refs):
                if p.key in spans[1] and p.key in context:
                    result[p.key,k]+=1
        return result
    same=rematch(ctx)
    local=rematch({k:r for k,r in ctx.items()
                   if b*NS<=r.start_ns<=r.end_ns<=(b+60)*NS})
    return dict(saved=sum(saved.values()),visible_context=sum(same.values()),
                visible_phase=sum(local.values()),
                saved_only_visible_context=sum((saved-same).values()),
                visible_context_only=sum((same-saved).values()),
                saved_only_visible_phase=sum((saved-local).values()),
                visible_phase_only=sum((local-saved).values()))


def deep(rows, manifests, details, out, all_traces):
    sys.path.insert(0,str(Path.cwd()/"rca_fast_v5/rca_6h/collector"))
    import jaeger_graph as old_graph
    counts, by = Counter(), Counter()
    async_rows=[]
    relevant = [r for r in rows if all_traces or r["split"]=="test"]
    for i,r in enumerate(relevant,1):
        p,t = r["split"],r["trial"]
        root,_,a,b = manifests[p,t]
        spans,other,ctx = raw_spans(root,a,b)
        for mode in MODES:
            total,reason,service = classify(spans,other,set(r[mode].split()))
            old = details[mode,p,t]
            req(all(total[k]==old[k] for k in ("clients","paired","peer_only","hidden_peer","unresolved")),
                "Не совпала реконструкция "+str((mode,p,t,total,old)))
            ac=async_check(root,spans,ctx,set(r[mode].split()),a,b,old_graph)
            req(ac["saved"]==old["kafka"],"Не совпало число async "+str((mode,p,t)))
            async_rows.append(dict(mode=mode,split=p,trial=t,**ac))
            counts.update({(mode,p,k):v for k,v in reason.items()})
            by.update({(mode,p,s,k):v for (s,k),v in service.items()})
        if i%12==0 or i==len(relevant):
            print("Разбор исходных CLIENT",i,"/",len(relevant),flush=True)
    rr = [dict(mode=m,split=p,reason=k,count=v) for (m,p,k),v in sorted(counts.items())]
    write(out/"client_reasons.csv",rr)
    write(out/"client_reasons_by_service.csv",
          (dict(mode=m,split=p,service=s,reason=k,count=v) for (m,p,s,k),v in sorted(by.items())))
    write(out/"async_recheck.csv",async_rows)
    print("\nAsync: сохранённых / не подтверждены по видимому контексту / не подтверждены внутри фазы")
    for mode in MODES:
        rr=[r for r in async_rows if r["mode"]==mode and r["split"]=="test"]
        print(mode, *(sum(r[k] for r in rr) for k in ("saved","saved_only_visible_context","saved_only_visible_phase")))
    print("\nПричины отсутствия ребра, TEST")
    for mode in MODES:
        c = sorted(((k,v) for (m,p,k),v in counts.items()
                    if m==mode and p=="test" and k not in ("paired","peer_only")), key=lambda x:-x[1])
        print(mode, " | ".join(f"{k} {v}" for k,v in c))


def scores(run, chosen, mode):
    # Layout: seed, model, incident, candidate.
    n=len(chosen)
    truth=np.array([ACTIVE.index(r["source"]) for r in chosen])
    idx={r["trial"]:i for i,r in enumerate(chosen)}
    models={m:i for i,m in enumerate(METHODS)}
    top=np.full((3,len(METHODS),n,16),np.nan)
    rank=top.copy()
    ms=np.full(top.shape[:-1],np.nan)
    for j,seed in enumerate(SEEDS):
        folder=run/mode/f"seed-{seed}"
        for m in METHODS:
            path=folder/(m+".pt")
            req(path.is_file() and sha(path)==path.with_suffix(".sha256").read_text().strip(),
                str(path)+" изменились веса")
        for r in read(folder/"test_predictions.csv"):
            k=(j,models[r["method"]],idx[r["trial"]],ACTIVE.index(r["service"]))
            req(np.isnan(top[k]), "Дублирование предсказания")
            top[k]=float(r["top_weight"])
            rank[k]=float(r["rank"])
        for r in read(folder/"test_incidents.csv"):
            k=(j,models[r["method"]],idx[r["trial"]])
            req(r["source"]==chosen[k[2]]["source"] and np.isnan(ms[k]),"Инцидент")
            ms[k]=float(r["ms"])
            tr=truth[k[2]]
            req(abs(float(r["accuracy"])-top[k+(tr,)])<1e-8 and
                abs(float(r["rank"])-rank[k+(tr,)])<1e-8 and
                abs(float(r["auroc"])-(16-rank[k+(tr,)])/15)<1e-8,"Ранжирование")
    req(np.isfinite(top).all() and np.isfinite(rank).all() and np.isfinite(ms).all()
        and (top>=0).all() and (rank>=1).all() and (rank<=16).all()
        and np.allclose(top.sum(-1),1), "Неполные предсказания")
    tr=np.broadcast_to(truth,top.shape[:-1])
    acc=np.take_along_axis(top,tr[...,None],-1)[...,0]
    mr=np.take_along_axis(rank,tr[...,None],-1)[...,0]
    auc=(16-mr)/15
    return truth,top,acc,auc,mr,ms


def bootstrap_indices(groups, nrep, rng, clusters=False):
    if clusters:
        # Draw whole common-normal blocks. Unequal block sizes are retained.
        picks=rng.integers(len(groups),size=(nrep,len(groups)))
        weights=np.zeros((nrep,sum(map(len,groups))),dtype=np.float64)
        for i,g in enumerate(groups):
            weights[:,g]=(picks==i).sum(1)[:,None]
        return weights
    n=sum(map(len,groups))
    w=np.zeros((nrep,n),dtype=np.float64)
    for g in groups:
        picks=rng.choice(g,size=(nrep,len(g)),replace=True)
        for j in g:
            w[:,j]=(picks==j).sum(1)
    return w


def estimates(data,w):
    truth,top,acc,auc,mr,ms=data
    # weights [bootstrap,incident]; statistics averaged across seeds
    k=len(w)
    den=w.sum(1)
    gain=np.stack((acc,auc,mr),-1)
    out=np.empty((k,len(METHODS),5))
    means=(w @ gain.transpose(0,1,3,2).reshape(-1,len(truth)).T
           ).reshape(k,3,len(METHODS),3)/den[:,None,None,None]
    out[:,:,0]=means[:,:,:,0].mean(1)
    out[:,:,2]=means[:,:,:,1].mean(1)
    out[:,:,3]=means[:,:,:,2].mean(1)
    target=np.eye(16)[truth]
    support=w@target
    for i in range(len(METHODS)):
        fs=[]
        med=[]
        for j in range(3):
            pr=top[j,i]
            tp=w@(pr*target)
            pd=w@pr
            f=np.divide(2*tp,support+pd,out=np.zeros_like(tp),where=(support+pd)>0)
            fs.append((f*(support>0)).sum(1)/(support>0).sum(1))
            ix=np.argsort(ms[j,i])
            cum=np.cumsum(w[:,ix],axis=1)
            lo=(cum>=(np.floor((den+1)/2))[:,None]).argmax(1)
            hi=(cum>=(np.floor(den/2)+1)[:,None]).argmax(1)
            med.append((ms[j,i,ix[lo]]+ms[j,i,ix[hi]])*0.5)
        out[:,i,1]=np.mean(fs,axis=0)
        out[:,i,4]=np.mean(med,axis=0)
    return out


def bounds(samples):
    return np.percentile(samples,[2.5,97.5],axis=0)


def paired(run,rows,manifests,out,reps):
    chosen=[r for r in rows if r["split"]=="test"]
    groups=defaultdict(list)
    blocks=defaultdict(list)
    for i,r in enumerate(chosen):
        groups[r["source"],r["fault"]].append(i)
        blocks[manifests["test",r["trial"]][2]].append(i)
    print("\nBootstrap",reps,"observations",len(chosen),"normal blocks",len(blocks))
    req(len(blocks)>1,"Нет независимых блоков нормы")
    estimates_all={}
    points={}
    subgroup=[]
    for mode in MODES:
        d=scores(run,chosen,mode)
        point=estimates(d,np.ones((1,len(chosen))))[0]
        points[mode]=point
        original={r["method"]:r for r in read(run/mode/"summary.csv")}
        for i,m in enumerate(METHODS):
            req(all(abs(float(original[m][k])-point[i,j])<1e-6 for j,k in enumerate(METRICS)),
                "Не удалось воспроизвести summary "+mode+"/"+m)
        print(mode,"все 5 метрик воспроизведены")
        for label in ("hidden","visible"):
            hit=np.array([r["source"] in r[mode].split() for r in chosen])
            sel=hit if label=="hidden" else ~hit
            if sel.any():
                for j,m in enumerate(METHODS):
                    subgroup.append(dict(mode=mode,group=label,method=m,n=int(sel.sum()),
                                         accuracy=d[2][:,j,sel].mean(),auroc=d[3][:,j,sel].mean(),
                                         mean_rank=d[4][:,j,sel].mean()))
        for scheme in ("incident_stratified","normal_block"):
            rng=np.random.default_rng(20261224)
            cluster=scheme=="normal_block"
            g=list((blocks if cluster else groups).values())
            w=bootstrap_indices(g,reps,rng,cluster)
            estimates_all[mode,scheme]=np.concatenate(
                [estimates(d,w[i:i+500]) for i in range(0,reps,500)])
    write(out/"hidden_targets.csv",subgroup)
    all_pairs=[]
    marginal=[]
    for (mode,scheme),sim in estimates_all.items():
        p=points[mode]
        for i,m in enumerate(METHODS):
            l,u=bounds(sim[:,i])
            for k,metric in enumerate(METRICS):
                marginal.append(dict(mode=mode,bootstrap=scheme,method=m,metric=metric,
                                     estimate=p[i,k],lo=l[k],hi=u[k]))
        for i,j in itertools.combinations(range(len(METHODS)),2):
            # Put Flow v3 first in its comparisons, others in stable order.
            if METHODS[j]=="flow_v3":
                i,j=j,i
            delta=p[i]-p[j]
            lo,hi=bounds(sim[:,i]-sim[:,j])
            for k,metric in enumerate(METRICS):
                all_pairs.append(dict(mode=mode,bootstrap=scheme,method=METHODS[i],vs=METHODS[j],
                                      metric=metric,delta=delta[k],lo=lo[k],hi=hi[k],
                                      excludes_zero=bool(lo[k]>0 or hi[k]<0)))
    write(out/"paired_ci.csv",all_pairs)
    write(out/"model_ci.csv",marginal)
    cross=[]
    for scheme in ("incident_stratified","normal_block"):
        for mode in ("fixed","variable"):
            sim=estimates_all[mode,scheme]-estimates_all["full",scheme]
            delta=points[mode]-points["full"]
            lo,hi=bounds(sim)
            for i,m in enumerate(METHODS):
                for k,metric in enumerate(METRICS):
                    cross.append(dict(mode=mode,vs="full",bootstrap=scheme,method=m,
                                      metric=metric,delta=delta[i,k],lo=lo[i,k],hi=hi[i,k]))
    write(out/"scenario_ci.csv",cross)
    for mode in MODES:
        print("\n",mode.upper(),"Flow v3 − baseline, Accuracy, п.п.")
        print(f'{"Модель":22} {"Δ":>7} {"95% ДИ по опытам":>24} {"95% ДИ по блокам":>24}')
        for m in METHODS:
            if m=="flow_v3": continue
            a,b=[next(r for r in all_pairs if r["mode"]==mode and r["method"]=="flow_v3"
                       and r["vs"]==m and r["metric"]=="accuracy" and r["bootstrap"]==s)
                 for s in ("incident_stratified","normal_block")]
            print(f'{m:22} {100*a["delta"]:+7.2f} '
                  f'[{100*a["lo"]:+7.2f},{100*a["hi"]:+7.2f}]    '
                  f'[{100*b["lo"]:+7.2f},{100*b["hi"]:+7.2f}]')
    print("\nAccuracy только для скрытых источников")
    for r in subgroup:
        if r["group"]=="hidden" and r["method"] in ("flow_v3","mlp_pool","mlp","graph_transformer"):
            print(f'{r["mode"]:10} {r["method"]:20} n={r["n"]:2} {r["accuracy"]:7.2%}')


def mask_only(rows,out):
    # Fixed hyperparameter, trained on masks (no telemetry), evaluated on test.
    # This is a diagnostic of label information in the realized mask schedule.
    tr=[r for r in rows if r["split"]=="train"]
    te=[r for r in rows if r["split"]=="test"]
    result=[]
    for mode in MODES:
        X=lambda rows: np.array([[1]+[int(s in r[mode].split()) for s in ACTIVE] for r in rows],float)
        y=lambda rows: np.eye(16)[[ACTIVE.index(r["source"]) for r in rows]]
        x=X(tr); yy=y(tr)
        beta=np.linalg.solve(x.T@x+np.eye(x.shape[1]),x.T@yy)
        scores=X(te)@beta
        tied=np.isclose(scores,scores.max(1,keepdims=True),atol=1e-10,rtol=0)
        acc=np.mean((tied*y(te)).sum(1)/tied.sum(1))
        result.append(dict(mode=mode,accuracy=acc,chance=1/16))
    write(out/"mask_only.csv",result)
    print("\nДиагностика mask-only (train→test, случайный ориентир 6.25%)")
    for r in result:
        print(r["mode"],f'{r["accuracy"]:.2%}')


def feature_check(run,rows,manifest,out):
    # Use the original implementation unchanged. No writes to the campaign.
    sys.path.insert(0,str(Path.cwd()/"rca_observe"))
    import experiment as obs
    torch=obs.torch
    report=[]
    for mode in MODES:
        r=next(r for r in rows if r["split"]=="test" and
               (mode=="full" or r["source"] in r[mode].split()))
        root,ref,a,b=manifest["test",r["trial"]]
        contract=js(run/mode/"contract.json")
        voc=contract["vocab"]
        before=json.dumps(voc,sort_keys=True)
        info=dict(a=a,b=b,source=r["source"],cohort=r["fault"],trial=r["trial"],
                  marker=r["marker"],variant=r["variant"],signal="True")
        hide=r[mode].split()
        c,layout,_=obs.prepare(root,ref,info,hide,voc,False)
        req(layout==contract["schema"], "Схема признаков "+mode)
        alt=dict(info,source=next(x for x in ACTIVE if x!=r["source"]),
                 cohort="delay" if r["fault"]=="outage" else "outage",
                 variant="POISON",signal="False",trial="POISON",marker="POISON",
                 status="POISON",target=999)
        changed,layout2,_=obs.prepare(root,ref,alt,hide,voc,False)
        req(layout==layout2 and before==json.dumps(voc,sort_keys=True),"Словарь "+mode)
        x=c.inputs[obs.KEY]; y=changed.inputs[obs.KEY]
        for k in ("x","links","attr","ops","logs","calls","candidates"):
            req(torch.equal(getattr(x,k),getattr(y,k)),"Утечка через метаданные "+mode+"/"+k)
        local=obs.local([c])[0].inputs[obs.KEY]
        req(not local.links.numel() and not local.attr.numel() and not local.ops.numel()
            and torch.equal(local.x,x.x),"Локальный профиль")
        report.append(dict(mode=mode,trial=r["trial"],label_perturbation="pass",
                           test_vocabulary_frozen="pass",local_without_edges="pass"))
        print(mode,"реальные входы не меняются при подмене метаданных и цели",flush=True)
    write(out/"feature_invariance.csv",report)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run",type=Path)
    ap.add_argument("--campaign",type=Path,default=Path("campaigns_rca/stable_v5"))
    ap.add_argument("--reps",type=int,default=10000)
    ap.add_argument("--quick",action="store_true",help="omit raw trace breakdown and input hashing")
    ap.add_argument("--all-traces",action="store_true",help="also diagnose train and validation CLIENT")
    a=ap.parse_args()
    req(a.reps>=1000,"Не менее 1000 bootstrap")
    out=Path(tempfile.mkdtemp(dir=a.run.parent,prefix="observe-audit-"))
    print("Результаты",out,flush=True)
    rows,manifest,changes=plan(a.run,a.campaign,Path.cwd(),not a.quick)
    detail=coverage(a.run,rows,out)
    mask_only(rows,out)
    paired(a.run,rows,manifest,out,a.reps)
    if not a.quick:
        feature_check(a.run,rows,manifest,out)
        deep(rows,manifest,detail,out,a.all_traces)
    (out/"audit.json").write_text(json.dumps(dict(
        original_code_matches=not changes, changed_code=changes, input_hashes_checked=not a.quick,
        trace_reconstruction_checked=not a.quick, feature_invariance_checked=not a.quick, all_trace_splits=a.all_traces and not a.quick,
        split_time_check=True, mask_balance_check=True, summary_reproduced=True,
        caveats=[
          "Variable masks use source and fault when constructing schedule; mask-only diagnostic cannot prove independence.",
          "Async pairs were computed from full trace context before masking, then both endpoints filtered.",
          "Repeatedly examined test set; intervals conditional on trained weights and fixed mask schedule.",
          "Bootstrap with incidents paired across methods and seeds. Block variant resamples shared normal windows.",
          "All 95% intervals are pointwise, without familywise correction. Ranking metrics are per incident."
        ]),ensure_ascii=False,indent=2))
    print("Готово",out)

if __name__=="__main__":
    main()
