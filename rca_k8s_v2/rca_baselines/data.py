"""Adapters for the joined v3 dataset, grouping and experiment splitting."""

import csv
import json
from pathlib import Path
from dataclasses import dataclass
from collections import defaultdict
from .features import Observation, prepare


@dataclass
class Case:
    batch: str
    trial: str
    reference: str
    scenario: str
    status: str
    source: str
    obs: Observation
    times: tuple
    width: float

    @property
    def uid(self):
        return f"{self.batch}/{self.trial}"

    @property
    def target(self):
        return self.obs.names.index(self.source)


def rows(path):
    with path.open(encoding="utf-8-sig") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def unique(items):
    result = {}
    for x in items:
        key = str(x["id"])
        if key in result:
            raise ValueError(f"Повтор id {key}")
        result[key] = x
    return result


def load(paths, steps=2, captured_only=False):
    cases, skipped = [], []
    seen = set()
    for path in map(Path, paths):
        batch = path.resolve().name
        if batch in seen:
            raise ValueError(f"Повтор имени серии {batch}")
        seen.add(batch)
        with (path / "labels.csv").open(encoding="utf-8-sig", newline="") as f:
            labels = unique(csv.DictReader(f))
        data = unique(rows(path / "dataset.jsonl"))
        if data.keys() != labels.keys():
            raise ValueError(f"{batch}: id в labels.csv и dataset.jsonl не совпадают")
        normal, episodes = defaultdict(list), defaultdict(list)
        for k, r in labels.items():
            phase = r["phase"]
            if phase == "normal":
                normal[r["reference"]].append(data[k])
            elif phase == "incident":
                episodes[r["trial"]].append(k)
            elif phase != "recovery":
                raise ValueError(f"Неизвестная фаза {phase}")
        index = path / "index.csv"
        if index.exists():
            with index.open(encoding="utf-8-sig", newline="") as f:
                for r in csv.DictReader(f):
                    if r["path"] not in episodes:
                        skipped.append(
                            (
                                batch,
                                r["path"],
                                r["scenario"],
                                "нет окон инцидента: " + r["status"],
                            )
                        )
        for trial, ids in sorted(episodes.items()):
            fields = ("reference", "scenario", "source", "status", "variant")
            meta = {tuple(labels[i][k] for k in fields) for i in ids}
            if len(meta) != 1:
                raise ValueError(f"{batch}/{trial}: разные метки одного опыта")
            ref, scenario, source, status, _ = meta.pop()
            try:
                if status != "captured" and (status != "review" or captured_only):
                    raise ValueError("статус " + status)
                if not source:
                    raise ValueError("нет единственного источника")
                obs, times, width = prepare(normal[ref], [data[i] for i in ids], steps)
                if source not in obs.names:
                    raise ValueError("источник отсутствует в норме")
                cases.append(
                    Case(batch, trial, ref, scenario, status, source, obs, times, width)
                )
            except ValueError as ex:
                skipped.append((batch, trial, scenario, str(ex)))
    if len({c.width for c in cases}) > 1:
        raise ValueError("Выберите серии с одинаковой шириной окон")
    by_time = sorted(cases, key=lambda c: c.times[2])
    for a, b in zip(by_time, by_time[1:]):
        if a.times[3] > b.times[2]:
            raise ValueError(f"Повтор или пересечение сбоев {a.uid} и {b.uid}")
    return cases, skipped


def overlap(a, b):
    return any(x < v and u < y for x, y in (a[:2], a[2:]) for u, v in (b[:2], b[2:]))


def folds(cases, holdout=None):
    if len(cases) < 2:
        raise ValueError("Для обучения и проверки нужны хотя бы два инцидента")
    batches = sorted({c.batch for c in cases})
    if holdout and (holdout not in batches or len(batches) < 2):
        raise ValueError("--holdout должен быть именем одной из нескольких серий")
    if len(batches) == 1:
        for c in cases:
            yield [x for x in cases if x is not c], [c]
    else:
        for batch in [holdout] if holdout else batches:
            train = [x for x in cases if x.batch != batch]
            test = [x for x in cases if x.batch == batch]
            if any(overlap(x.times, y.times) for x in train for y in test):
                raise ValueError(
                    "В train и test найдены общие интервалы. Проверьте копии серий"
                )
            yield train, test
