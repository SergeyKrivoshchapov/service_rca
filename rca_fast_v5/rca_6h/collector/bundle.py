"""Consolidate completed trials. One copy per reference window. Labels kept separately."""

import csv
import json
from pathlib import Path
import tempfile

from capture import load


def build(base, config):
    labels = []
    refs = set()
    with tempfile.TemporaryDirectory(dir=base) as tmp:
        tmp = Path(tmp)
        with (tmp / "dataset.jsonl").open("w") as out:

            def add(path, trial, reference, status, job, normal_only=False):
                with path.open() as f:
                    for line in f:
                        row = json.loads(line)
                        phase = row.pop("phase")
                        if normal_only and phase != "normal":
                            continue
                        if phase == "normal" and trial != reference:
                            continue
                        sample_id = len(labels) + 1
                        print(
                            json.dumps(
                                {"id": sample_id, **row}, ensure_ascii=False, allow_nan=False
                            ),
                            file=out,
                        )
                        incident = phase == "incident"
                        labels.append(
                            dict(
                                id=sample_id,
                                trial=trial,
                                reference=reference,
                                status=status,
                                phase=phase,
                                scenario=job.get("scenario") if incident else "",
                                variant=job.get("variant") if incident else "",
                                source=job.get("source") if incident else "",
                                cohort=job.get("cohort") if incident else "",
                            )
                        )

            for i, job in enumerate(config["jobs"], 1):
                parent = base / f"{i:04d}"
                marker = parent / "done.json"
                if not marker.exists():
                    continue
                state = load(marker)
                trial = parent / state["trial"]
                data = trial / "combined/dataset/snapshots.jsonl"
                if not data.exists():
                    continue
                name = str(trial.relative_to(base))
                reference = load(trial / "incident.json").get("reference", name)
                if reference != name and reference not in refs:
                    refs.add(reference)
                    add(
                        base / reference / "combined/dataset/snapshots.jsonl",
                        reference,
                        reference,
                        "reference",
                        {},
                        True,
                    )
                add(data, name, reference, state["status"], job)
        with (tmp / "labels.csv").open("w", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames="id trial reference status phase scenario variant source cohort".split(),
            )
            writer.writeheader()
            writer.writerows(labels)
        for file in ("labels.csv", "dataset.jsonl"):
            (tmp / file).replace(base / file)
    print("Сводных окон:", len(labels), base / "dataset.jsonl", flush=True)
    return len(labels)
