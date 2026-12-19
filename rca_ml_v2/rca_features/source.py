"""Integrity checks and pairing. Labels are never merged into observations."""

import timing as tm
import csv
import hashlib
import json
from collections import defaultdict
from datetime import datetime
from .schema import SERVICES, SPLITS, EDGE_KEY, MSG_KEY, identity


def check(ok, message):
    if not ok:
        raise ValueError(message)


def verify(base):
    tm.series(base)
    manifest = json.loads((base / "complete.json").read_text())
    for split in SPLITS:
        for name in ("dataset.jsonl", "labels.csv"):
            path = base / split / name
            with path.open("rb") as f:
                h = hashlib.sha256()
                for block in iter(lambda: f.read(1048576), b""):
                    h.update(block)
            check(
                h.hexdigest() == manifest[split][name],
                f"SHA-256 не совпадает для {path}",
            )
    return manifest


def stamp(s):
    t = datetime.fromisoformat(s.replace("Z", "+00:00"))
    check(t.tzinfo is not None, f"Нет часового пояса {s}")
    return t.timestamp()


def validate(row, where):
    names = [n["service"] for n in row["nodes"]]
    check(
        all(names) and len(names) == len(set(names)),
        f"{where} повтор или пустое имя узла",
    )
    for section, fields, ends in (("edges", EDGE_KEY, 2), ("messaging", MSG_KEY, 1)):
        ids = [identity(e, fields) for e in row[section]]
        check(len(ids) == len(set(ids)), f"{where} повтор записи {section}")
        check(
            all(set(k[:ends]) <= set(names) for k in ids),
            f"{where} нет узла для {section}",
        )


def load_split(path, occupied, audit):
    split = path.name
    lanes = json.loads((path.parent / "series.json").read_text()).get("lanes", {})
    labels = {}
    groups = defaultdict(list)
    meta = {}
    with (path / "labels.csv").open(newline="", encoding="utf-8-sig") as f:
        for item in csv.DictReader(f):
            i = int(item["id"])
            check(i not in labels, f"{split} повтор id {i}")
            labels[i] = item
    with (path / "dataset.jsonl").open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            i = row["id"]
            where = f"{split}/{i}"
            check(i in labels, f"{where} нет разметки или повтор")
            label = labels.pop(i)
            phase, trial = label["phase"], label["trial"]
            check(phase in ("normal", "incident", "recovery"), f"{where} неверная фаза")
            validate(row, where)
            start, end = (stamp(row[k]) for k in ("window_start_utc", "window_end_utc"))
            check(
                abs(end - start - tm.WIDTH) < 0.00001,
                f"{where} ширина окна отличается от {tm.WIDTH} с",
            )
            occupied.append(
                (start, end, split, trial, phase, lanes.get(split + "/" + trial, 0))
            )
            if phase == "normal":
                check(trial == label["reference"], f"{where} неверная ссылка на норму")
            elif phase == "incident":
                fields = (
                    "source",
                    "cohort",
                    "variant",
                    "scenario",
                    "reference",
                    "status",
                )
                cur = {k: label[k] for k in fields}
                check(
                    meta.setdefault(trial, cur) == cur,
                    f"{where} метка меняется в инциденте",
                )
            groups[phase, trial].append(row)
            audit.observe(split, phase, row)
    check(not labels, f"{split} разметка без данных")
    for (phase, trial), rows in groups.items():
        rows.sort(key=lambda r: stamp(r["window_end_utc"]))
        ts = [stamp(r["window_end_utc"]) for r in rows]
        expected = {"normal": tm.REFS, "incident": 9, "recovery": 3}[phase]
        check(
            len(rows) == expected
            and all(abs(b - a - tm.STEP) < 0.00001 for a, b in zip(ts, ts[1:])),
            f"{split}/{trial} неверное число окон или шаг в {phase}",
        )
    pairs = {(v["source"], v["cohort"]) for v in meta.values()}
    check(
        len(meta) == (216 if split == "train" else 108)
        and pairs == {(s, f) for s in SERVICES for f in ("outage", "delay")},
        f"{split} неполный план",
    )
    check(
        {t for p, t in groups if p == "recovery"} == set(meta),
        f"{split} неверный recovery",
    )
    cases = []
    for trial, m in sorted(meta.items()):
        check(
            m["scenario"] == m["source"] + "." + m["cohort"],
            f"{trial} неверный сценарий",
        )
        folder = trial.partition("/")[0]
        check(folder.isdigit(), f"Неверный номер опыта {trial}")
        marker = path / folder / "done.json"
        if marker.is_file():
            done = json.loads(marker.read_text())
            check(
                trial == folder + "/" + done["trial"]
                and all(
                    m[k] == done["job"][k]
                    for k in ("source", "cohort", "variant", "scenario")
                )
                and m["status"] == done["status"],
                f"{trial} метка отличается от done.json",
            )
        normal = groups.get(("normal", m["reference"]))
        inc = groups["incident", trial]
        rec = groups["recovery", trial]
        check(
            normal
            and stamp(normal[-1]["window_end_utc"]) <= stamp(inc[0]["window_start_utc"])
            and stamp(inc[-1]["window_end_utc"]) <= stamp(rec[0]["window_start_utc"]),
            f"{trial} нет нормы или нарушена хронология",
        )
        cases.append((dict(split=split, trial=trial, **m), normal, inc))
    return cases


def check_times(occupied):
    if occupied and len(occupied[0]) == 6:
        for lane in {r[-1] for r in occupied}:
            check_times([r[:-1] for r in occupied if r[-1] == lane])
        return
    latest = float("-inf")
    owner = None
    for start, end, *block in sorted(occupied):
        check(
            start >= latest or block == owner,
            f"Пересечение разных блоков {owner} и {block}",
        )
        latest, owner = end, block
