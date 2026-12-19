"""Inference-only removal of service telemetry. The graph and spans remain visible."""

from dataclasses import replace
import random
import torch
from .data import N, SERVICES
from .metrics import measures, ranking, summary
from .net import classic


def mask_case(c, schema, hidden):
    raw = c.raw.red.clone()
    raw[:, hidden] = torch.nan
    inputs = {}
    for profile, b in c.inputs.items():
        if profile == "events":
            continue
        x = b.x.clone()
        cols = [
            i
            for i, f in enumerate(schema[profile]["x"])
            if f.split(".")[-1]
            in {
                "p50_ms",
                "p95_ms",
                "p99_ms",
                "requests_per_second",
                "error_fraction",
                "memory_bytes",
                "cpu_cores",
            }
            and f.startswith(("z.", "log."))
            and f.count(".") == 1
        ]
        x[torch.tensor(hidden)[:, None], :, torch.tensor(cols)[None, :]] = 0.0
        inputs[profile] = replace(b, x=x)
    changed = replace(c, raw=replace(c.raw, red=raw), inputs=inputs)
    if "events" in c.inputs:
        changed.events = [
            e for e in c.events if not (e[2].startswith("M:") and SERVICES.index(e[1]) in hidden)
        ]
    return changed


@torch.inference_mode()
def run(cases, models, schema, vocab):
    from .models.diagfusion_otel import encode

    totals = []
    for group in ("target_only", "random_1", "random_5", "random_9", "all_18"):
        rows = {k: [] for k in models}
        for n, c in enumerate(cases):
            # The target-only experiment is a separate, label-conditioned stress test.
            ids = (
                [int(c.info["target"])]
                if group == "target_only"
                else random.Random(73000 + n).sample(range(N), int(group.split("_")[1]))
            )
            masked = mask_case(c, schema, ids)
            if vocab:
                encode(masked, vocab)
            for (method, profile), model in models.items():
                scores = (
                    classic(method, masked.raw)
                    if model is None
                    else model(masked.inputs[profile])[0]
                )
                result, votes = measures(ranking(SERVICES, scores.tolist()), c.info["source"])
                rows[method, profile].append(
                    dict(**result, votes=votes, source=c.info["source"], ms=0)
                )
        for (method, profile), r in rows.items():
            res = summary(r)
            del res["median_ms"]
            totals.append(
                dict(split="test", group=group, method=method, profile=profile, n=len(cases), **res)
            )
    return totals
