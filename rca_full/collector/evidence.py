"""Descriptive, non-causal checks. Never use these fields as GNN inputs."""
from collections import defaultdict
from statistics import median

# Name of direction, expected operations, and a scenario-specific diagnostic.
RULES={
    "adFailure":("ad","GetAds","errors"),
    "adHighCpu":("ad","GetAds","cpu"),
    "adManualGc":("ad","GetAds","latency"),
    "aiRunawayAgent":("agent","","traffic"),
    "aiSlowResponse":("agent","","latency"),
    "cartFailure":("cart","EmptyCart","errors"),
    "emailMemoryLeak":("email","","memory"),
    "failedReadinessProbe":("cart","","readiness"),
    "imageSlowLoad":("image-provider","","latency"),
    "intlShippingSlowdown":("shipping","","latency"),
    "kafkaQueueProblems":("fraud-detection","","latency"),
    "loadGeneratorFloodHomepage":("frontend-proxy","","traffic"),
    "paymentFailure":("payment","Charge","errors"),
    "paymentUnreachable":("checkout","PlaceOrder","errors"),
    "productCatalogFailure":("product-catalog","GetProduct","errors"),
    "productCatalogLockContention":("product-catalog","ListProducts","latency"),
    "recommendationCacheFailure":("recommendation","","memory"),
}


def assess(job,samples,history):
    key=job["scenario"]
    target,op,indicator=RULES[key]
    values=defaultdict(list)
    for s in samples:
        edges=[e for e in s["edges"] if e["callee"]==target and op in e["operation"]]
        if key=="aiRunawayAgent":
            edges=[e for e in s["edges"] if e["caller"]=="agent"]
        if key=="kafkaQueueProblems":
            edges=[e for e in edges if e["kind"]=="async"]
        if not edges:
            continue
        if indicator=="errors":
            v=max(max(e["error_fraction"],e["server_error_fraction"] or 0) for e in edges)
        elif indicator=="traffic":
            v=sum(e["observed_per_second"] for e in edges)
        elif indicator=="latency":
            v=max(e["p95_ms"] for e in edges)
        else:
            continue
        values[s["phase"]].append(v)
    if indicator in ("cpu","memory","readiness"):
        for record in history:
            for name,p in record["pods"].items():
                if not name.startswith(target+"-"):
                    continue
                if indicator=="readiness":
                    v=int(not p["ready"])
                else:
                    v=record.get("resources",{}).get(name,{}).get(
                        "cpu_nanocores" if indicator=="cpu" else "memory_bytes")
                if v is not None:
                    values[record["phase"]].append(v)
    def mid(phase):
        return median(values[phase]) if values[phase] else None
    normal=mid("normal")
    peak=max(values["incident"],default=None)
    recovery=mid("recovery")
    # Thresholds are triage hints. No inference about the true cause.
    threshold=None
    if normal is not None:
        threshold={"errors":normal+.001,"readiness":1,"traffic":normal*1.5,
                   "cpu":normal*1.5,"memory":normal*1.15,
                   "latency":max(normal*2,normal+10)}[indicator]
    observed=None if threshold is None or peak is None else peak>=threshold and peak>normal
    return dict(indicator=indicator,target=target,operation=op,normal_median=normal,
                incident_max=peak,recovery_median=recovery,threshold=threshold,
                signal_observed=observed,still_high=(None if recovery is None or threshold is None
                                                    else recovery>=threshold and recovery>normal))
