import random

import numpy as np
import torch
from torch.nn import functional as F

from rca.batching import atomic, join
from rca.data import Case, Inputs, require, sha
from rca.evaluate import table
from rca.ingest import manifest
from rca.inputs import ACTIVE as ACTIVE
from rca.inputs import FIXED as FIXED
from rca.inputs import IDS as IDS
from rca.inputs import KEY as KEY
from rca.inputs import schedule
from rca.models.flow_v2 import FlowV2
from rca.models.network import Network, objective

PLAIN = ("mlp", "lstm", "transformer")


def model(m, s, voc):
    if m == "flow_v3":
        return FlowV2(s, voc, h=24)
    return Network(m, s, voc, 24)


def local(cs):
    result = []
    for c in cs:
        b = c.inputs[KEY]
        z = Inputs(b.x, b.links[:, :0], b.attr[:0], b.candidates)
        z.ops, z.logs, z.calls = b.ops[:0], b.logs, b.calls
        result.append(Case(c.info, None, {KEY: z}))
    return result


def fit(m, seed, tr, va, s, voc, dest, epochs):
    path = dest / (m + ".pt")
    digest = path.with_suffix(".sha256")
    if path.exists() and digest.exists() and digest.read_text() == sha(path):
        return
    if m in PLAIN:
        tr, va = local(tr), local(va)
    torch.manual_seed(seed)
    net = model(m, s, voc)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.01)
    rng = random.Random(seed)
    best = float("inf")
    chosen = 0
    history = []
    aux = m == "flow_v3"
    for ep in range(1, epochs + 1):
        ids = list(range(len(tr)))
        rng.shuffle(ids)
        net.train()
        total = 0.0
        for i in range(0, len(ids), 12):
            b, y, f = join([tr[j] for j in ids[i : i + 12]])
            opt.zero_grad(set_to_none=True)
            z, q = net(b, True) if aux else (net(b), None)
            l1, l2 = (0.1, 0.1) if m == "flow_v3" else (0.0, 0.0)
            loss, _ = objective(z, y, q, f, l1, l2)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
            opt.step()
            total += len(y) * loss.item()
        net.eval()
        with torch.no_grad():
            ce = 0.0
            for j in range(0, len(va), 12):
                b, y, _ = join(va[j : j + 12])
                ce += F.cross_entropy(net(b), y, reduction="sum").item()
        ce /= len(va)
        require(np.isfinite(ce), "validation")
        history.append(dict(epoch=ep, train=total / len(tr), validation=ce))
        if ce < best:
            chosen, best = ep, ce
            state = {k: x.detach().clone() for k, x in net.state_dict().items()}
        if ep - chosen >= 10:
            break
    table(dest / (m + "_history.csv"), history)
    atomic(path, dict(method=m, seed=seed, epoch=chosen, state=state, validation=best))
    digest.write_text(sha(path))
    print(seed, m, "эпоха", chosen, "CE", round(best, 5), flush=True)


def plan(base):
    seen = set()
    parts = {}
    masks = {}
    for part in ("train", "validation", "test"):
        entries = []
        for entry in manifest(base, part):
            r = entry[2]
            if r["source"] not in ACTIVE:
                continue
            require(r["marker"] not in seen and r["b"] not in seen, "Повтор инцидента")
            seen.update((r["marker"], r["b"]))
            entries.append(entry)
        parts[part] = entries
        masks[part] = schedule([x[2] for x in entries], part)
    return parts, masks


def hidden(mode, mask, trial):
    return {"full": (), "fixed": FIXED, "variable": mask[trial]}[mode]
