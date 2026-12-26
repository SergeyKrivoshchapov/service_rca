import sys, tempfile, argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import run, protocol, journal, offline
from capture import dump, load


def merge(paths, out):
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    spec = None
    jobs = {k: [] for k in protocol.PARTS}
    owners = {}
    seen = {}
    known = set()
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        dest = Path(temp) / "merged"
        for lane, folder in enumerate(paths, 1):
            folder = folder.resolve()
            if (folder / "active.json").exists():
                raise RuntimeError("Серия активна")
            s = load(folder / "series.json")
            plan = run.plan(False, lane)
            if s.pop("jobs") != plan:
                raise ValueError("Неверная часть " + str(lane))
            if spec and s != spec:
                raise ValueError("Различается протокол или нагрузка")
            spec = s
            hashes = load(folder / "complete.json")
            ids = set()
            for part, items in plan.items():
                target = dest / part
                target.mkdir(parents=True, exist_ok=True)
                for name in ("dataset.jsonl", "labels.csv"):
                    if journal.checksum(folder / part / name) != hashes[part][name]:
                        raise ValueError("Повреждён " + name)
                for i, job in enumerate(items, 1):
                    old = folder / part / f"{i:04d}"
                    if not journal.verify(old, job, seen):
                        raise ValueError("Нет опыта " + str(old))
                    done = load(old / "done.json")
                    rec = load(old / "record.json")
                    ids.add(
                        load(folder / "sessions" / rec["session"] / "session.json")[
                            "namespace"
                        ]
                    )
                    root = old / done["trial"]
                    ref = load(root / "incident.json")["reference"]
                    if not ref.startswith("reference-") or not ref[10:].isdigit():
                        raise ValueError("Неверная норма")
                    newref = target / ref
                    if not newref.exists():
                        newref.symlink_to(folder / part / ref, target_is_directory=True)
                    if newref.resolve() != (folder / part / ref).resolve():
                        raise ValueError("Дублируется идентификатор нормы")
                    jobs[part].append(job)
                    new = target / f"{len(jobs[part]):04d}"
                    new.mkdir()
                    (new / done["trial"]).symlink_to(root, target_is_directory=True)
                    done["sha256"] = {
                        new.name + k[len(old.name) :]
                        if k.startswith(old.name + "/")
                        else k: v
                        for k, v in done["sha256"].items()
                    }
                    dump(new / "done.json", done)
                    dump(new / "record.json", rec)
                    owners[part + "/" + new.name + "/" + done["trial"]] = lane
                    owners[part + "/" + ref] = lane
            if len(ids) != 1 or ids & known:
                raise ValueError(
                    "Нужны разные стабильные UID namespace у четырёх стендов"
                )
            known.update(ids)
        if len(known) != 4:
            raise ValueError("Нужны четыре части")
        dump(dest / "series.json", dict(spec, jobs=jobs, lanes=owners))
        for p, items in jobs.items():
            dump(dest / p / "plan.json", dict(jobs=items))
        offline.build(dest)
        dest.rename(out)
    print("Итоговый каталог", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs=4, type=Path)
    parser.add_argument("--out", type=Path, default=Path("campaigns_rca/full"))
    args = parser.parse_args()
    merge(args.paths, args.out)
