import csv, tempfile, json, unittest, time
from pathlib import Path
from unittest.mock import patch
from contextlib import contextmanager,redirect_stdout
from types import SimpleNamespace
import io
import run, evaluate, telemetry, rapid
import jaeger_graph as graph
import otel_rca_v2 as prom
from protocol import jobs,PARTS,EXPECTED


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
        return {k+"-demo":{"ready":True} for k in ("jaeger","flagd","prometheus","load-generator")}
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

    def test_all(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/"mock"
            clock=Clock()
            @contextmanager
            def ports():yield ("prom","jaeger","flags")
            with patch.object(run,"ports",ports),patch.object(run,"time",clock),patch.object(rapid,"time",clock),patch.object(run,"Flags",Flags),patch.object(rapid,"Monitor",Monitor),patch.object(rapid,"Stream",**{"return_value.errors":[]}),patch.object(graph,"download",download),patch.object(graph,"render",return_value=1),patch.object(prom,"api",metrics),patch.object(telemetry,"discover",return_value={"old":"x"}),patch.object(telemetry,"change") as change,patch.object(telemetry,"verify",return_value={}),patch.object(run.app,"preflight"),patch.object(run.subprocess,"call",return_value=0),redirect_stdout(io.StringIO()):
                self.assertEqual(run.collect(path,42),0)
                self.assertEqual(change.call_count,2)
            self.assertEqual(clock.now-Clock.now,6000)
            for part in PARTS:
                with (path/part/"labels.csv").open() as f:
                    rows=list(csv.DictReader(f))
                self.assertEqual(sum(r["phase"]=="incident" for r in rows),180)
                self.assertEqual(len(rows),33+15*18)
            out=evaluate.run(path,epochs=3)
            with (out/"test_incidents.csv").open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),90)
            bad=path/"test/labels.csv"
            bad.write_text(bad.read_text().replace('cartFailure','bad'))
            with self.assertRaises(ValueError):
                evaluate.inputs(path)

if __name__=="__main__":
    unittest.main()
