import csv, tempfile, json, unittest, time
from pathlib import Path
from unittest.mock import patch
from contextlib import contextmanager,redirect_stdout
from types import SimpleNamespace
import io
import run, telemetry, rapid, journal, runtime
import jaeger_graph as graph
import otel_rca_v2 as prom
from protocol import schedule,PARTS,EXPECTED


class Clock:
    now=1780000000
    def time(self):return self.now
    def time_ns(self):return self.now*10**9
    def monotonic(self):return self.now


class Flags:
    original=b"x"
    def __init__(self,*args):
        self.cfg={"flags":{k:{"variants":{v:1}} for k,(s,v) in EXPECTED.items()}}
    def read(self):return self.original
    def validate(self,*args):pass
    def verify(self,*args):pass
    @contextmanager
    def enabled(self,*args):
        yield None


class Monitor:
    def __init__(self,root,*args):
        self.history=[]
        (root/"kubernetes.jsonl").write_text("")
    def changed(self):return []
    def sample(self,*args):
        return {k+"-demo-1":{"ready":True} for k in ("jaeger","flagd","prometheus","load-generator")}
    def wait(self,phase,until,*args):
        rapid.time.now=until


def metrics(url,path,query,start,end,step):
    assert "[20s]" in query and step==5
    return dict(result=[dict(metric=dict(service_name=s,status_code="STATUS_CODE_UNSET"),
           values=[[t,"1"] for t in range(start,end+1,step)]) for s in sorted({s for s,v in EXPECTED.values()})])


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
        for p,n in zip(PARTS,(10,3,5)):
            jobs=schedule(p,42)
            self.assertEqual(len(jobs),15*n)
            self.assertEqual(jobs,schedule(p,42))
            for k in EXPECTED:
                self.assertEqual(sum(j["scenario"]==k for j in jobs),n)
            self.assertEqual({j["variant"] for j in jobs if j["scenario"]=="cartFailure"},{"25%","50%","75%"})
            self.assertEqual({j["extra_rps"] for j in jobs},{0,.5,1})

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
                with patch.object(runtime,"reset_leak"):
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
                with patch.object(runtime,"reset_leak"):run.clean(base)
                self.assertEqual(run.pending(base,conf)[0][1],i+2)

    def test_lease(self):
        import control,subprocess,hashlib
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/"flag"
            f.write_bytes(b"old")
            args=["sh",str(f),control.digest(b"old"),control.digest(b"new"),"0","try-1"]
            subprocess.run(["sh","-c",control.LEASE.replace("/app/data",d),*args],input=b"new",check=True)
            self.assertEqual(f.read_bytes(),b"old")
            f.write_bytes(b"new")
            subprocess.run(["sh","-c",control.RESTORE.replace("/app/data",d),"sh",str(f),args[3],args[2]],input=b"old",check=True)
            self.assertEqual(f.read_bytes(),b"old")

    def test_structure(self):
        from structure import centralities
        values=centralities(["a","b","c"],[dict(caller="a",callee="b"),dict(caller="b",callee="c")])
        self.assertAlmostEqual(sum(r["pagerank"] for r in values.values()),1)
        self.assertAlmostEqual(values["b"]["betweenness"],.5)
        self.assertAlmostEqual(values["a"]["closeness"],2/3)

    def test_one(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/"mock"
            clock=Clock()
            @contextmanager
            def ports():yield ("prom","jaeger","flags")
            conf=run.init(path,42,True)
            j=conf["train"]["jobs"][0]
            conf={"train":{"jobs":[j]}}
            with patch.object(run,"ports",ports),patch.object(rapid,"time",clock),patch.object(run,"Flags",Flags),patch.object(rapid,"Monitor",Monitor),patch.object(rapid,"Stream",**{"return_value.errors":[]}),patch.object(graph,"download",download),patch.object(graph,"render",return_value=1),patch.object(prom,"api",metrics),patch.object(telemetry,"verify",return_value={}),patch.object(runtime,"ready"),patch.object(runtime,"traffic",**{"return_value.__enter__.return_value":{"ok":99}}),patch.object(runtime,"stable"),patch.object(runtime,"reset_leak"),patch.object(run.monitor,"guard"),redirect_stdout(io.StringIO()):
                run.session(path,run.pending(path,conf),conf,1)
                self.assertFalse(run.pending(path,conf))
                run.rebuild(path,conf)
                run.rebuild(path,conf)
            with (path/"train/labels.csv").open() as f:
                self.assertEqual(sum(r["phase"]=="incident" for r in csv.DictReader(f)),j["duration"]//5-3)
            row=json.loads((path/"train/dataset.jsonl").read_text().splitlines()[0])
            self.assertIn("p99_ms",row["edges"][0])
            self.assertIn("pagerank",row["nodes"][0])
            next((path/"train/0001").glob("try-*/metrics.csv")).write_text("corrupt")
            with self.assertRaises(RuntimeError):run.pending(path,conf)
if __name__=="__main__":unittest.main()
