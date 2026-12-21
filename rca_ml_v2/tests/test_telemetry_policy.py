"""Regression: changing generator data cannot change any model input or score."""
import copy
import gzip
import json
from datetime import datetime, timezone
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

import ingest
import timing as tm
from rca_features.schema import SERVICES, GRAPH
from rca_features.policy import POLICY, clean_snapshot, check_feature
from rca_bench.models import ALGORITHMS, NETWORKS, diagfusion_otel as diag
from rca_bench.net import Ranker, classic
from rca_bench.data import batch
from rca_bench.train import train


def iso(t):
    return datetime.fromtimestamp(t, timezone.utc).isoformat()


def node(s, value):
    return dict(service=s, p95_ms=value, error_fraction=0.0, requests_per_second=5.0,
                p50_ms=value, p99_ms=value, pod_count=1, ready=True, restarts=0,
                cpu_cores=0.1, memory_bytes=1000000, has_server_metrics=True,
                trace_activity={"SERVER": dict(observed=20, observed_per_second=5,
                                              error_fraction=0.0, p50_ms=value,
                                              p95_ms=value, p99_ms=value)},
                **dict.fromkeys(GRAPH, 0.123))


def edge(a, b, op, value, kind="sync"):
    return dict(caller=a, callee=b, operation=op, kind=kind, system="", topic="",
                consumer_group="", observed_spans=20, observed_per_second=5,
                error_count=0, error_fraction=0., p50_ms=value, p95_ms=value,
                p99_ms=value, mean_ms=value, median_ms=value, server_p95_ms=value,
                server_error_fraction=0., in_baseline=True)


def fixture(root, poison=False, target="cart"):
    a, b = 10000, 10400
    meta = dict(baseline_start=iso(a), baseline_end=iso(a+120), start=iso(b), end=iso(b+60))
    root.mkdir()
    (root/"incident.json").write_text(json.dumps(meta))
    for folder, width, step in (("fine", 4, 2), ("combined", 20, 5)):
        where = root/folder/"dataset"
        where.mkdir(parents=True)
        with (where/"snapshots.jsonl").open("w") as f:
            for phase, start, duration in (("normal",a,120),("incident",b,60)):
                for t in range(start, start+duration-width+1, step):
                    val = 10 if phase == "normal" else 450
                    nodes = [node(s,val if s == target else 10) for s in SERVICES]
                    nodes += [node("valkey-cart", 8)]
                    edges = [edge("frontend",target,"real_rpc",val),
                             edge("cart","valkey-cart","GET",8,"client_only")]
                    if poison:
                        nodes += [node("rca-load", 98765), node("load-generator", 999),
                                  node("jaeger", 500)]
                        # Corrupt ALL precomputed graph features, not just load node.
                        for node_ in nodes:
                            node_.update(dict.fromkeys(GRAPH, 9999))
                        edges.extend([edge("rca-load","frontend-proxy","k6/browse",99999,"client_only"),
                                      edge("load-generator","agent","fake",99999),
                                      edge("frontend","jaeger","export",99999),
                                      edge("frontend","cart","k6/renamed",99999,"client_only")])
                    # Deliberately add labels to raw snapshot; must be ignored.
                    row = dict(window_start_utc=iso(t), window_end_utc=iso(t+width), phase=phase,
                               source="agent" if poison else "cart", signal=poison,
                               nodes=nodes, edges=edges, messaging=[])
                    f.write(json.dumps(row)+"\n")
    g = root/"combined/graph"
    g.mkdir()
    (g/"async_timing.csv").write_text("caller,callee,consume_start_ns,consume_end_ns,start_delta_ms\n")
    with gzip.open(g/"spans.jsonl.gz","wt") as f:
        for i, t in enumerate((a+5,a+20,b+5,b+20)):
            val = 10 if t < b or i == 2 else 450
            parent = "loadroot" if poison else ""
            spans = [dict(trace_id=str(i),span_id="root",parent=parent,service="frontend",
                          operation="request",start_ns=t*10**9,end_ns=t*10**9+int(val*1e6)),
                     dict(trace_id=str(i),span_id="child",parent="root",service=target,
                          operation="real_rpc",start_ns=t*10**9,end_ns=t*10**9+int(val*1e6))]
            if poison:
                spans.append(dict(trace_id=str(i),span_id="loadroot",parent="",service="rca-load",
                                  operation="k6/browse",start_ns=t*10**9-1,end_ns=t*10**9+999999999))
            for s in spans:
                f.write(json.dumps(s)+"\n")
    m = root/"modalities"
    m.mkdir()
    places = {s: dict(uid=s,pod=s,container=s) for s in SERVICES}
    for phase,x,y in (("normal",a,a+120),("incident",b,b+60)):
        rows = [dict(service=target,uid=target,pod=target,container=target,
                     time_ns=(x+5)*10**9,template="a"*24,severity="ERROR")]
        with gzip.open(m/(phase+".jsonl.gz"),"wt") as f:
            for row in rows:
                f.write(json.dumps(row)+"\n")
        index = dict(version=1,phase=phase,start=x,end=y,placements=places,absent=[],
                     records={s:int(s == target) for s in SERVICES})
        # Deliberately omit the probe index in clean data: live inference needs none.
        if poison:
            index.update(probes=[dict(service=target,code=500,start_ns=x*10**9,
                                      end_ns=(x+1)*10**9)],k6={"fake":999})
        (m/(phase+".json")).write_text(json.dumps(index))
    return dict(a=a,b=b,target=SERVICES.index(target),cohort="delay")


class PolicyTest(unittest.TestCase):
    def test_invariance(self):
        torch.set_num_threads(1)
        tm.WIDTH, tm.STEP = 4, 2
        with tempfile.TemporaryDirectory() as tmp:
            tmp=Path(tmp)
            data=[]
            for name,poison,target in (("clean",False,"cart"),("poison",True,"cart"),
                                       ("other",False,"payment")):
                root=tmp/name
                info=fixture(root,poison,target)
                f=tmp/(name+".npz")
                ingest.build(root,root,info,f)
                case,schema,_=ingest.loadcase(f,info)
                data.append((case,schema))
                with np.load(f,allow_pickle=False) as z:
                    self.assertEqual(z["feature_policy"].item(),POLICY)
                    self.assertIn("valkey-cart",z["names"])
                    self.assertNotIn("rca-load",z["names"])
                    self.assertFalse(any("k6/" in e for e in z["edge_keys"][:,2]))
                    self.assertEqual(z["extra_fields"][0],"logs.count")
                    self.assertFalse(any("probe." in e for e in z["extra_fields"]))
            (a,sa),(b,sb),(other,so)=data
            self.assertEqual(sa,sb)
            self.assertEqual(sa,so)
            self.assertEqual(a.events,b.events)
            for k in ("red","p95","dst","adj"):
                torch.testing.assert_close(getattr(a.raw,k),getattr(b.raw,k),equal_nan=True)
            for method in ALGORITHMS:
                torch.testing.assert_close(classic(method,a.raw),classic(method,b.raw),equal_nan=True)
            vocab=diag.fit_vocab([a,other])
            for c in (a,b,other):
                diag.encode(c,vocab)
            for profile in a.inputs:
                for k,v in vars(a.inputs[profile]).items():
                    torch.testing.assert_close(v,getattr(b.inputs[profile],k),rtol=0,atol=0)
                if profile=="events":
                    methods=["diagfusion_otel"]
                else:
                    methods=list(NETWORKS)
                for method in methods:
                    torch.manual_seed(42)
                    x=a.inputs[profile]
                    model=Ranker(method,x.x.shape[-1],x.attr.shape[-1],hidden=16)
                    faults=None
                    if profile=="events":
                        faults=torch.tensor([1,1])
                        model.embedding.weight.copy_(diag.supervised_embedding([a,other],vocab,16))
                    batches=[batch([a,other],profile)]
                    train(model,batches,batches,1,faults)
                    model.eval()
                    with torch.no_grad():
                        torch.testing.assert_close(model(x),model(b.inputs[profile]),rtol=0,atol=0)
            self.assertFalse(torch.equal(a.inputs["extended"].x,other.inputs["extended"].x))
            # An old cache without policy ID must not be accepted.
            with np.load(tmp/"clean.npz",allow_pickle=False) as z:
                obsolete={k:z[k] for k in z.files if k!="feature_policy"}
            np.savez(tmp/"old.npz",**obsolete)
            with self.assertRaisesRegex(ValueError,"Старый кэш"):
                ingest.loadcase(tmp/"old.npz",{})

    def test_schema_rejects_controls(self):
        for name in ("probe.n","coarse.cpu_cores","log.memory_bytes","k6.http",
                     "target","source","fault","cohort","status","variant","signal"):
            with self.assertRaises(ValueError):
                check_feature(name)
        for name in ("z.error_fraction","logs.error","log.ready","z.restarts","async.delta"):
            check_feature(name)


if __name__=="__main__":
    unittest.main()
