import csv, tempfile, json, unittest, time
from pathlib import Path
from unittest.mock import patch
from contextlib import contextmanager,redirect_stdout
from types import SimpleNamespace
import io
import run, telemetry, rapid, journal, runtime
import jaeger_graph as graph
import otel_rca_v2 as prom
from protocol import schedule,PARTS,EXPECTED,SERVICES,FAULTS
import inject,copy


class Clock:
    now=1780000000
    def time(self):return self.now
    def time_ns(self):return self.now*10**9
    def monotonic(self):return self.now


class Monitor:
    def __init__(self,root,*args):
        self.history=[]
        (root/"kubernetes.jsonl").write_text("")
    def changed(self):return []
    def sample(self,*args):
        return {k+"-demo-1":{"ready":True} for k in ("jaeger","prometheus","load-generator")}
    def wait(self,phase,until,*args,**kwargs):
        rapid.time.now=until


def metrics(url,path,query,start,end,step):
    assert "[20s]" in query and step==5
    return dict(result=[dict(metric=dict(service_name=s,status_code="STATUS_CODE_UNSET"),
           values=[[t,"1"] for t in range(start,end+1,step)]) for s in sorted(SERVICES)])


def download(args,begin,end,spans,*etc):
    for t in range(begin,end,10*graph.NS):
        for kind,name,ident,parent in [(3,"checkout","c",""),(2,"cart","s","c")]:
            raw=dict(traceId=str(t),spanId=ident,parentSpanId=parent,kind=kind,
                     startTimeUnixNano=t,endTimeUnixNano=t+10000000,name="op")
            v=graph.decode_span(raw,name)
            spans[v.key]=v
    return ["checkout","cart"]


class Suite(unittest.TestCase):
    def test_config(self):
        raw="connectors:\n  span_metrics: {}\nservice:\n  pipelines:\n    traces:\n      exporters: [span_metrics]\n"
        controller=dict(kind="DaemonSet",metadata=dict(name="otel-collector-agent"),
            spec=dict(template=dict(spec=dict(volumes=[dict(configMap=dict(name="cfg"))]))))
        current={"x":raw}
        def cmd(*args,**kwargs):
            if args[0]=="get":
                return json.dumps(dict(items=[controller],data=dict(relay=current["x"])))
            if args[0]=="patch":
                test,replace=json.loads(kwargs["data"])
                self.assertEqual(test["value"],current["x"])
                current["x"]=replace["value"]
        with patch.object(telemetry,"command",cmd):
            cfg=telemetry.discover()
            telemetry.change(cfg)
            self.assertEqual(telemetry.yaml.safe_load(current["x"])["connectors"]["span_metrics"]["metrics_flush_interval"],"5s")
            telemetry.change(cfg,True)
            self.assertEqual(raw,current["x"])
            current["x"]="new"
            with self.assertRaises(RuntimeError):
                telemetry.change(cfg,True)

    def test_slow_stream(self):
        with patch.object(prom,"api",return_value=dict(result=[])):
            with self.assertRaises(RuntimeError):
                telemetry.verify("mock",-1)

    def test_design(self):
        for p,n in zip(PARTS,(3,1,1)):
            jobs=schedule(p,42)
            self.assertEqual(len(jobs),54*n)
            self.assertEqual(jobs,schedule(p,42))
            for k in EXPECTED:
                self.assertEqual(sum(j["scenario"]==k for j in jobs),n)
            for block in {j["block"] for j in jobs}:
                self.assertEqual(set(j["source"] for j in jobs if j["block"]==block),set(SERVICES))

    def test_kill(self):
        import subprocess,sys,signal
        with tempfile.TemporaryDirectory() as d:
            base=Path(d)
            conf=run.init(base,42,False)
            script="""import run,os,signal,sys
from pathlib import Path
base=Path(sys.argv[1])
conf=run.init(base,42,False)
p,i,j=run.pending(base,conf)[0]
root=base/p/f'{i:04d}'/('try-'+sys.argv[2])
root.mkdir(parents=True)
run.dump(root/'planned.json',j)
run.set_active(base,root)
os.kill(os.getpid(),signal.SIGKILL)"""
            for i in range(3):
                r=subprocess.run([sys.executable,"-c",script,d,str(i)],cwd=Path(__file__).parent)
                self.assertEqual(r.returncode,-signal.SIGKILL)
                with patch.object(inject,"rollback"):
                    run.clean(base)
                self.assertEqual(len(run.pending(base,conf)),270)

    def test_after_commit_kill(self):
        import subprocess,sys,signal
        with tempfile.TemporaryDirectory() as d:
            base=Path(d)
            conf=run.init(base,42,False)
            script="""import run,os,signal,sys,journal
from pathlib import Path
base=Path(sys.argv[1])
conf=run.init(base,42,False)
p,i,j=run.pending(base,conf)[0]
root=base/p/f'{i:04d}'/'try-1'
ref=base/p/'reference-test'
for f in journal.files(root)+journal.files(ref):run.dump(f,{})
run.dump(root/'planned.json',j)
run.dump(root/'job.json',j)
run.dump(root/'incident.json',dict(reference=ref.name,**j))
run.dump(root/'audit.json',dict(status='review',issues=[]))
run.set_active(base,root)
journal.commit(root,j,ref)
os.kill(os.getpid(),signal.SIGKILL)"""
            for i in range(3):
                r=subprocess.run([sys.executable,"-c",script,d],cwd=Path(__file__).parent)
                self.assertEqual(r.returncode,-signal.SIGKILL)
                with patch.object(inject,"rollback"):run.clean(base)
                self.assertEqual(run.pending(base,conf)[0][1],i+2)

    def test_structure(self):
        from structure import centralities
        values=centralities(["a","b","c"],[dict(caller="a",callee="b"),dict(caller="b",callee="c")])
        self.assertAlmostEqual(sum(r["pagerank"] for r in values.values()),1)
        self.assertAlmostEqual(values["b"]["betweenness"],.5)
        self.assertAlmostEqual(values["a"]["closeness"],2/3)

    def test_one(self):
        for kind in FAULTS:
            with self.subTest(kind=kind):
                self.simulated(kind)

    def test_quick(self):
        for kind in FAULTS:
            with self.subTest(kind=kind):
                self.simulated(kind,True)

    def test_clock(self):
        for mode,seconds in [(False,93900),(True,3020),("quick",590)]:
            self.assertEqual(run.minimum(run.plans(42,mode)),seconds)
        with tempfile.TemporaryDirectory() as d:
            base=Path(d)/"quick"
            conf=run.init(base,42,"quick")
            self.assertEqual(run.init(base,1,"quick"),conf)
            self.assertEqual(len(run.pending(base,conf)),3)
            for part,i,j in run.pending(base,conf):
                folder=base/part/f"{i:04d}"
                run.dump(folder/"done.json",dict(job=j,trial="try-one"))
                run.dump(folder/"try-one/elapsed.json",dict(reference_s=140,trial_s=150))
            with redirect_stdout(io.StringIO()):
                run.forecast(base)
            self.assertAlmostEqual(run.load(base/"forecast.json")["estimated_hours"],26.08)

    def simulated(self,kind,quick=False):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/"mock"
            clock=Clock()
            @contextmanager
            def ports():yield ("prom","jaeger")
            conf=run.init(path,42,"quick" if quick else True)
            j=next(j for j in conf["train"]["jobs"] if j["cohort"]==kind)
            if not quick:j={**j,"duration":180,"recovery":120}
            class RecordedMonitor(Monitor):
                def __init__(self,root,*a):
                    super().__init__(root,*a)
                    self.root=root
                def wait(self,phase,until,*args,**kwargs):
                    for t in range(int(clock.time())+1,int(until),10):
                        pod=j["source"]+"-demo-1"
                        pods={} if phase=="incident" and kind=="outage" else {pod:dict(ready=True,restarts=0)}
                        row=dict(time=prom.iso(t),phase=phase,pods=pods)
                        self.history.append(row)
                        with (self.root/"kubernetes.jsonl").open("a") as out:print(json.dumps(row),file=out)
                    clock.now=until
            def measured(*a,**kw):
                result=metrics(*a,**kw)
                if kind=="outage" and kw["end"]-kw["start"]==j["duration"]-20:
                    result["result"]=[r for r in result["result"] if r["metric"]["service_name"]!=j["source"]]
                return result
            conf={"train":{"jobs":[j],"settings":conf["train"]["settings"]}}
            with patch.object(run,"ports",ports),patch.object(rapid,"time",clock),patch.object(inject,"enabled"),patch.object(inject,"verify"),patch.object(rapid,"Monitor",RecordedMonitor),patch.object(rapid,"Stream",**{"return_value.errors":[]}),patch.object(graph,"download",download),patch.object(graph,"render",return_value=1),patch.object(prom,"api",measured),patch.object(telemetry,"verify",return_value={}),patch.object(runtime,"ready"),patch.object(runtime,"traffic",**{"return_value.__enter__.return_value":{"chatbot":{"ok":99}}}),patch.object(runtime,"stable"),patch.object(run.monitor,"guard"),redirect_stdout(io.StringIO()):
                run.session(path,run.pending(path,conf),conf,1,None)
                self.assertFalse(run.pending(path,conf))
                run.rebuild(path,conf)
                run.rebuild(path,conf)
            with (path/"train/labels.csv").open() as f:
                self.assertEqual(sum(r["phase"]=="incident" for r in csv.DictReader(f)),j["duration"]//5-3)
            row=json.loads((path/"train/dataset.jsonl").read_text().splitlines()[0])
            self.assertNotIn("source",row)
            self.assertNotIn("phase",row)
            self.assertTrue(set(SERVICES).issubset({n["service"] for n in row["nodes"]}))
            if kind=="outage":
                incident=json.loads((path/"train/dataset.jsonl").read_text().splitlines()[21 if quick else 57])
                n=next(n for n in incident["nodes"] if n["service"]==j["source"])
                self.assertEqual(n["pod_count"],0)
                self.assertIsNone(n["p95_ms"])
            self.assertIn("p99_ms",row["edges"][0])
            self.assertIn("pagerank",row["nodes"][0])
            next((path/"train/0001").glob("try-*/metrics.csv")).write_text("corrupt")
            with self.assertRaises(RuntimeError):run.pending(path,conf)
    def test_unmatched(self):
        def span(s,k,id,parent="",peer="",error=False):
            return graph.decode_span(dict(traceId="test",spanId=id,parentSpanId=parent,
                kind=k,startTimeUnixNano=1,endTimeUnixNano=3,name="Charge",
                status=dict(code=2 if error else 0),attributes=[dict(key="server.address",value=dict(stringValue=peer))]),s)
        c=span("checkout",3,"a")
        pay=span("payment",2,"s","a")
        bad=span("checkout",3,"b",error=True)
        explicit=span("checkout",3,"e",peer="payment.otel-demo.svc.cluster.local",error=True)
        sel={x.key:x for x in [c,pay,bad,explicit]}
        ev=[("sync",c,pay,"","","")]
        def links():
            return [x[1:] for x in graph.failed_calls(sel,sel,set(sel)-{pay.key},ev,graph.Period(0,5,10,1,1))]
        self.assertEqual(links(),[("payment","normal_unique"),("payment","peer")])
        ev.append(("sync",c,span("ad",2,"z"),"","",""))
        self.assertEqual(links(),[("payment","peer")])

    def test_exclude_transition(self):
        period=graph.Period(0,400,760,20,5,580,300,640,True)
        rows=list(period.windows())
        self.assertEqual(len(rows),57+33+21)
        self.assertTrue(all(b<=300 or (400<=a and b<=580) or a>=640 for a,b,_ in rows))

    def test_pilot(self):
        jobs=schedule("train",42,True)
        self.assertEqual(set(SERVICES),{x["source"] for x in jobs})
        for fault in FAULTS:
            self.assertEqual(sum(j["cohort"]==fault for j in jobs),6)

    def test_wait_for_old_pod(self):
        r=dict(name="cart",kind="delay")
        with patch.object(inject,"get",return_value=dict(spec=dict(replicas=1))),patch.object(inject,"settled",return_value=True),patch.object(inject,"target_pods",side_effect=[[{"metadata":{"deletionTimestamp":"now"}}],[{"metadata":{}}]]),patch.object(inject.time,"sleep") as pause:
            inject.wait(r,True)
            pause.assert_called_once()

    def test_patch(self):
        original=dict(metadata=dict(name="cart",namespace="otel-demo",uid="u",generation=1,resourceVersion="9",
                    annotations={"keep":"v"}),spec=dict(replicas=1,template=dict(spec=dict(containers=[
                    dict(name="cart",resources=dict(limits={"memory":"100Mi"},requests={"cpu":"100m"}))]))))
        def api(*args,data=None,**kwargs):
            nonlocal current
            v=copy.deepcopy(current)
            for op in json.loads(data):
                ks=op["path"][1:].replace("~1","@").split("/")
                x=v
                for k in ks[:-1]:x=x[int(k)] if isinstance(x,list) else x[k]
                k=ks[-1].replace("@","/")
                if op["op"]=="test":self.assertEqual(x[k],op["value"])
                elif op["op"]=="remove":del x[k]
                else:x[k]=op["value"]
            if "--dry-run=server" not in args:current=v
            return json.dumps(v)
        with tempfile.TemporaryDirectory() as d,patch.object(inject,"command",api),patch.object(inject,"get",lambda n:copy.deepcopy(current)),patch.object(inject,"wait"),patch.object(inject,"verify"):
            for kind in FAULTS:
                current=copy.deepcopy(original)
                root=Path(d)/kind
                root.mkdir()
                with self.assertRaises(KeyboardInterrupt):
                    with inject.enabled(root,dict(source="cart",cohort=kind)) as r:
                        self.assertEqual(inject.read(current,r["path"]),r["new"])
                        self.assertTrue((root/"undo.json").exists())
                        raise KeyboardInterrupt
                self.assertEqual(current,original)
                inject.rollback(root)
                self.assertEqual(current,original)
                inject.patch(current,r)
                inject.rollback(root)
                self.assertEqual(current,original)
                inject.patch(current,r)
                current["metadata"]["annotations"][inject.OWNER]="other"
                with self.assertRaises(RuntimeError):inject.rollback(root)
            with self.assertRaises(RuntimeError):inject.make(original,dict(source="flagd",cohort="cpu"))

if __name__=="__main__":unittest.main()
