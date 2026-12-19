"""Prepare 0–20, 20–40 and 40–60 second views with a common experiment ID."""

import argparse, csv, json, os, tempfile, hashlib
from pathlib import Path
import numpy as np
import timing as tm
from rca_features.source import verify, validate, stamp
from rca_features.prepare import pack
from rca_bench.modalities import load_log, log_features, anomaly_events, LOG_FIELDS
from rca_features.schema import SERVICES, SPLITS


def prepare(base, out):
    if out.exists():
        raise FileExistsError(out)
    verify(base)
    tm.select(False)
    out.parent.mkdir(parents=True, exist_ok=True)
    records = []
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        dest = Path(temp) / "fine"
        for part in SPLITS:
            subset = base / part
            (dest / part).mkdir(parents=True)
            plan = json.loads((subset / "plan.json").read_text())
            if len(plan["jobs"]) != (216 if part == "train" else 108):
                raise ValueError("Неполный план")
            for i, job in enumerate(plan["jobs"], 1):
                parent = subset / f"{i:04d}"
                done = json.loads((parent / "done.json").read_text())
                if job != done["job"]:
                    raise ValueError("План расходится с журналом")
                root = parent / done["trial"]
                meta = json.loads((root / "incident.json").read_text())
                ref = subset / meta["reference"]
                for file in [root / "incident.json", root / "fine/dataset/snapshots.jsonl"] + [
                    f / "modalities" / (p + ext)
                    for f, p in ((ref, "normal"), (root, "incident"))
                    for ext in (".json", ".jsonl.gz")
                ]:
                    if (
                        hashlib.sha256(file.read_bytes()).hexdigest()
                        != done["sha256"][str(file.relative_to(subset))]
                    ):
                        raise ValueError(file)
                a, b = (int(stamp(meta[k])) for k in ("baseline_start", "start"))
                norm, _ = load_log(ref, "normal", a, a + 120, set())
                logs, _ = load_log(root, "incident", b, b + 60, set())
                rows = [
                    json.loads(line)
                    for line in (root / "fine/dataset/snapshots.jsonl").read_text().splitlines()
                ]
                before = [r for r in rows if r["phase"] == "normal"]
                incident = [r for r in rows if r["phase"] == "incident"]
                for seq, start, count in ((before, a, 59), (incident, b, 29)):
                    if len(seq) != count:
                        raise ValueError("Неполная сетка")
                    for k, r in enumerate(seq):
                        validate(r, str(root))
                        if (stamp(r["window_start_utc"]), stamp(r["window_end_utc"])) != (
                            start + 2 * k,
                            start + 2 * k + 4,
                        ):
                            raise ValueError("Сдвиг окна")
                for j in range(3):
                    t = b + 20 * j
                    segment = incident[j * 10 : j * 10 + 9]
                    data = pack(before, segment)
                    selected = [r for r in logs if t * 10**9 <= r["time_ns"] < (t + 20) * 10**9]
                    x, tokens = log_features(norm, selected, t, len(data["names"]))
                    target = dest / part / f"{i:04d}-{j}.npz"
                    np.savez_compressed(
                        target,
                        **data,
                        logs=x.transpose(0, 1).numpy(),
                        log_fields=np.array(LOG_FIELDS),
                    )
                    target.with_suffix(".json").write_text(
                        json.dumps(sorted(tokens + anomaly_events(data, t)), ensure_ascii=False)
                    )
                    records.append(
                        dict(
                            split=part,
                            group=f"{part}/{i:04d}",
                            offset_s=j * 20,
                            file=str(target.relative_to(dest)),
                            source=job["source"],
                            target=SERVICES.index(job["source"]),
                            fault=job["cohort"],
                            variant=job["variant"],
                            status=done["status"],
                        )
                    )
            print(part, len(plan["jobs"]), "опытов", flush=True)
        with (dest / "index.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=records[0].keys())
            w.writeheader()
            w.writerows(records)
        dest.rename(out)
    print(len(records), "отрезков по 20 с", out)


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("--campaign", type=Path, default=Path("campaigns_rca/stable_v5"))
    p.add_argument("--out", type=Path, default=Path("results/fine_v5"))
    args = p.parse_args()
    prepare(args.campaign, args.out)
