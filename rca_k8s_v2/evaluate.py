"""Fixed training, checkpoint selection on validation, frozen evaluation on test."""
import argparse,csv,sys,time,math,copy
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/"collector"))
import torch
import torch.nn.functional as F
from protocol import PARTS,EXPECTED,COUNTS,STEPS,SERVICES,schedule
from capture import load
import journal
from rca_baselines import data,methods
from rca_baselines.evaluation import measures,ranking,summary,timed
from rca_baselines.__main__ import table,dump,sha


def inputs(base):
    paths=[base/x for x in PARTS]
    checks=load(base/"complete.json")
    for p in paths:
        for key in ("labels.csv","dataset.jsonl"):
            if journal.checksum(p/key)!=checks[p.name][key]:
                raise ValueError(f"Изменён {p/key}. Пересоберите bundle")
    allcases,excluded=data.load(paths,STEPS)
    sets=[]
    for name,p in zip(PARTS,paths):
        cases=[c for c in allcases if c.batch==name]
        with (p/"labels.csv").open(newline="") as f:
            rows=[r for r in csv.DictReader(f) if r["phase"]=="incident"]
        jobs=load(p/"plan.json")["jobs"]
        if jobs!=schedule(name,load(base/"series.json")["seed"]):
            raise ValueError(f"{name}: план отличается от паспорта серии")
        expected={}
        for i,job in enumerate(jobs,1):
            trial=load(p/f"{i:04d}"/"done.json")["trial"]
            expected[f"{i:04d}/{trial}"]=(job["scenario"],job["source"],job["variant"])
        for r in rows:
            if expected.get(r["trial"])!=(r["scenario"],r["source"],r["variant"]):
                raise ValueError(f"{name}: ошибочная метка")
        if ({c.trial for c in cases}!=set(expected) or any(c.width!=20 for c in cases)
            or any(sum(c.scenario==k for c in cases)!=COUNTS[name] for k in EXPECTED)):
            raise ValueError(f"{name}: неполное покрытие {excluded[:3]}")
        for c in cases:
            if not c.obs.adj.any() or not set(SERVICES).issubset(c.obs.names):
                raise ValueError(f"Нет графа или кандидатов в {c.uid}")
        sets.append(cases)
        print(name,len(cases),"опытов, review",sum(c.status=="review" for c in cases))
    list(data.folds(allcases))  # verify cross-split time disjointness
    return sets


def batches(cases):
    for n in sorted({len(c.obs.names) for c in cases}):
        rows=[c for c in cases if len(c.obs.names)==n]
        yield (torch.stack([c.obs.z for c in rows]),torch.stack([c.obs.adj for c in rows]),
               torch.tensor([c.target for c in rows]),
               torch.tensor([[s in SERVICES for s in c.obs.names] for c in rows],dtype=torch.bool))


def loss(net,blocks):
    return sum(F.cross_entropy(net(z,a).masked_fill(~allowed,-torch.inf),y,reduction="sum")
               for z,a,y,allowed in blocks)/sum(len(y) for z,a,y,allowed in blocks)


def train(name,tr,va,epochs,seed):
    torch.manual_seed(seed)
    net=methods.Scorer(name,STEPS)
    opt=torch.optim.AdamW(net.parameters(),lr=.005,weight_decay=.01)
    tb,vb=list(batches(tr)),list(batches(va))
    best=math.inf
    history=[]
    for epoch in range(1,epochs+1):
        net.train()
        opt.zero_grad()
        l=loss(net,tb)
        l.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        net.eval()
        with torch.no_grad():
            v=loss(net,vb).item()
        if not math.isfinite(v):
            raise ValueError("Нечисловая потеря")
        history.append(dict(method=name,epoch=epoch,train=l.item(),validation=v))
        if v<best:
            best,weights,chosen=v,copy.deepcopy(net.state_dict()),epoch
    net.load_state_dict(weights)
    return net.eval(),history,chosen


def run(base,epochs=60,seed=42):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    tr,va,te=inputs(base)
    out=base/f"evaluation-{time.time_ns()}"
    out.mkdir()
    dump(out/"splits.json",{p:dict(ids=[c.uid for c in cases],dataset=sha(base/p/"dataset.jsonl"),labels=sha(base/p/"labels.csv")) for p,cases in zip(PARTS,(tr,va,te))})
    models={}
    chosen={}
    losses=[]
    for name in methods.DEFAULT:
        if name in methods.CLASSICAL:
            models[name]=None
        else:
            models[name],history,chosen[name]=train(name,tr,va,epochs,seed)
            torch.save(models[name].state_dict(),out/f"{name}.pt")
            losses.extend(history)
    dump(out/"models.json",dict(methods=methods.DEFAULT,steps=STEPS,width=20,epochs=epochs,seed=seed,
         candidates=SERVICES,best_epoch=chosen,torch=str(torch.__version__),selection="minimum validation cross entropy"))
    table(out/"loss.csv",losses)
    for part,cases in [("validation",va),("test",te)]:
        scores=[]
        predictions=[]
        report=[]
        for name,net in models.items():
            subset=[]
            for c in cases:
                raw,ms=timed(name,net,c.obs,11)
                order=ranking(SERVICES,[raw[c.obs.names.index(s)] for s in SERVICES])
                metric,votes=measures(order,c.source)
                info=dict(method=name,trial=c.uid)
                predictions.extend(dict(**info,**row) for row in order)
                row=dict(**info,source=c.source,scenario=c.scenario,status=c.status,
                         candidates=len(order),ms=ms,**metric)
                scores.append(row)
                subset.append(dict(**row,votes=votes))
            report.append(dict(method=name,**summary(subset)))
        table(out/f"{part}_predictions.csv",predictions)
        table(out/f"{part}_incidents.csv",scores)
        table(out/f"{part}_summary.csv",report)
    print("Тест по месту внесения сбоя. Проверьте фактический сигнал в coverage.csv")
    print((out/"test_summary.csv").read_text())
    print(out)
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("series",type=Path)
    p.add_argument("--epochs",type=int,default=60)
    p.add_argument("--seed",type=int,default=42)
    a=p.parse_args()
    if a.epochs<1:
        p.error("--epochs >= 1")
    try:
        run(a.series,a.epochs,a.seed)
    except (ValueError,RuntimeError,OSError,KeyError) as e:
        sys.exit(f"Ошибка оценки: {e}")
