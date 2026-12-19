"""One future-model example with a separate target and no intervention metadata."""

import csv, json, hashlib
from pathlib import Path
import numpy as np
from .prepare import model_input
from .schema import SERVICES, SPLITS


def examples(folder, result, split="train", resources=True, logs=True):
    """Yield node time series, directed multigraph and messages. No raw target in the view."""
    root, out = Path(folder), Path(result)
    if split not in SPLITS:
        raise ValueError(split)
    meta = json.loads((out / "readiness.json").read_text())
    checks = json.loads((out / "checksums.json").read_text())
    if logs and not meta["logs"]:
        raise ValueError("Нет логов. Для старой серии используйте logs=False.")

    def verify(name):
        path = root / name
        if checks[name] != hashlib.sha256(path.read_bytes()).hexdigest():
            raise ValueError(f"Файлы из разных серий или изменены — {path}")
        return path

    with verify("index.csv").open(encoding="utf-8-sig", newline="") as f:
        for record in csv.DictReader(f):
            if record["split"] != split:
                continue
            name = record["file"]
            with np.load(verify(name), allow_pickle=False) as data:
                view = model_input({k: data[k] for k in data.files}, "extended")
                view["names"] = data["names"]
                view["edge_keys"] = data["edge_keys"]
                view["message_keys"] = data["message_keys"]
            excluded = {"restarts", "ready", "pod_count", "has_server_metrics"}
            if not resources:
                excluded.update(("cpu_cores", "memory_bytes"))
            cols = [i for i, f in enumerate(view["x_fields"]) if f.split(".")[-1] not in excluded]
            view["x_fields"] = [view["x_fields"][i] for i in cols]
            for k in ("x", "x_valid"):
                view[k] = view[k][:, :, cols]
            if logs:
                path = out / "logs" / name
                if checks["logs/" + name] != hashlib.sha256(path.read_bytes()).hexdigest():
                    raise ValueError("Изменены логовые признаки")
                with np.load(path, allow_pickle=False) as data:
                    z = data["x"]
                    view["x_fields"] += data["fields"].tolist()
                    view["x"] = np.concatenate([view["x"], z], axis=-1)
                    valid = np.ones_like(z, dtype=bool)
                    valid[:, len(SERVICES) :] = False
                    view["x_valid"] = np.concatenate([view["x_valid"], valid], axis=-1)
            yield view, int(record["target"])
