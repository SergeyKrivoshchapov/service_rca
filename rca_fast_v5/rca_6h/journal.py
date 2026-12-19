"""One durable marker per trial. Never append to the training set during capture."""

import os, hashlib, ctypes
from capture import load, dump


def barrier(path):
    fd = os.open(path, os.O_DIRECTORY)
    try:
        if ctypes.CDLL(None, use_errno=True).syncfs(fd):
            raise OSError(ctypes.get_errno(), "syncfs failed")
    finally:
        os.close(fd)


def checksum(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def files(root):
    phases = ["normal"] if root.name.startswith("reference-") else ["incident", "recovery"]
    extra = [root / "modalities" / (s + ext) for s in phases for ext in (".json", ".jsonl.gz")]
    return extra + [
        root / name
        for name in (
            "incident.json",
            "kubernetes.jsonl",
            "metrics.csv",
            "fine/metrics.csv",
            "fine/dataset/snapshots.jsonl",
            "fine/dataset/quality.json",
            "fine/dataset/tail_support.csv",
            "combined/dataset/tail_support.csv",
            "combined/graph/async_timing.csv",
            "combined/dataset/snapshots.jsonl",
            "combined/dataset/quality.json",
            "combined/graph/spans.jsonl.gz",
            "support.csv",
            "combined/graph/relations.csv",
            "combined/graph/topology.csv",
            "combined/graph/delivery.json",
        )
    ]


def commit(root, job, ref):
    audit = load(root / "audit.json")
    if audit["status"] not in ("captured", "review") or audit["issues"]:
        raise ValueError("Попытка неполная")
    path = root.parent / "done.json"
    if path.exists():
        raise RuntimeError("Уже принято")
    meta = load(root / "incident.json")
    if meta["reference"] != ref.name or any(meta[k] != v for k, v in job.items()):
        raise RuntimeError("Параметры опыта не совпали")
    items = files(root) + files(ref) + [root / "audit.json", root / "job.json"]
    if (root/"recovery_full.json").exists():items.extend([root/"recovery_full.json",root/"recovery_full.jsonl.gz"])
    manifest = {str(p.relative_to(root.parent.parent)): checksum(p) for p in items}
    barrier(root)
    dump(path, dict(trial=root.name, status=audit["status"], job=job, sha256=manifest))


def verify(folder, job, seen):
    marker = folder / "done.json"
    if not marker.exists():
        return False
    m = load(marker)
    if m["job"] != job or not m["sha256"]:
        raise ValueError(f"Изменён план {marker}")
    for key, h in m["sha256"].items():
        p = folder.parent / key
        if p not in seen:
            seen[p] = checksum(p)
        if seen[p] != h:
            raise RuntimeError(f"Повреждён файл {p}. Восстановите из копии")
    return True
