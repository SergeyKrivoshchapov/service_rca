import argparse
import json
import sys
import tempfile
from pathlib import Path
from datetime import datetime
import numpy as np
from .audit import Audit, save
from .source import verify, load_split, check_times
from .schema import SERVICES, SPLITS, EDGE_KEY, MSG_KEY, MIN_SCALE
from .prepare import pack, Availability


def write(path, obj):
    path.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )


def run(base, out, prepare=True):
    if out.exists():
        raise FileExistsError(f"Уже существует {out}. Выберите новый каталог для --out")
    manifest = verify(base)
    cases, intervals = [], []
    audit = Audit()
    for split in SPLITS:
        print("Проверяю", split, flush=True)
        for meta, normal, incident in load_split(base / split, intervals, audit):
            audit.target(meta, normal, incident)
            cases.append((meta, normal, incident))
    check_times(intervals)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        tmp = Path(tmp)
        summary = audit.reports(tmp)
        summary.update(input_sha256=manifest, prepared=False, schema_version=1)
        blocked = bool(summary["invalid"] or summary["unknown"])
        if prepare and not blocked:
            counts = Availability()
            index = []
            for meta, normal, incident in cases:
                split = meta["split"]
                if not (tmp / split).exists():
                    print("Подготовка", split, flush=True)
                    (tmp / split).mkdir()
                file = f"{split}/{len(index) + 1:04d}.npz"
                data = pack(normal, incident)
                counts.update(split, data)
                np.savez_compressed(tmp / file, **data)
                index.append(dict(file=file, target=SERVICES.index(meta["source"]), **meta))
            save(tmp / "index.csv", index)
            save(tmp / "prepared_coverage.csv", counts.report())
            summary.update(
                prepared=True,
                candidates=SERVICES,
                edge_columns=EDGE_KEY,
                message_columns=MSG_KEY,
                min_normal=3,
                floors=MIN_SCALE,
                default_floor=1.0,
            )
        write(tmp / "summary.json", summary)
        tmp.rename(out)
    print(f"Окон {len(intervals)}, опытов {len(cases)}, review {summary['review']}")
    print("Результаты", out)
    if blocked:
        print(
            "Есть некорректные значения или неизвестные поля. См. summary.json. Подготовка пропущена."
        )
        return 2
    return 0


def main():
    parser = argparse.ArgumentParser(description="Аудит и подготовка полных серий rca_6h")
    parser.add_argument("command", choices=("audit", "prepare", "all"))
    parser.add_argument("base", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    default = Path("results") / datetime.now().strftime("features-%Y%m%d-%H%M%S-%f")
    try:
        return run(args.base, args.out or default, args.command != "audit")
    except (OSError, ValueError, TypeError, KeyError) as e:
        print(f"Ошибка проверки {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
