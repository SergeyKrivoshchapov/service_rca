"""Offline Max-Deviation for a run recorded by otel_rca_v2.py (Python 3.10+)."""

import argparse
import csv
import json
import math
import statistics
import tempfile
from collections import defaultdict
from datetime import datetime
from pathlib import Path

METRICS = ("p95_ms", "error_fraction", "requests_per_second")


def timestamp(value):
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        raise ValueError(f"Нет часового пояса: {value}")
    return dt.timestamp()


def read_run(folder, meta):
    begin, start, end = [timestamp(meta[k]) for k in ("baseline_start", "start", "end")]
    window = int(meta["window_seconds"])
    if window <= 0 or not begin < start < end:
        raise ValueError("Проверьте границы интервалов и window_seconds")
    samples = defaultdict(lambda: {key: ([], []) for key in METRICS})
    seen = set()
    with (folder / "metrics.csv").open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        missing = {"service", "window_end_utc", *METRICS} - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Нет столбцов: {sorted(missing)}")
        for row in reader:
            name = row["service"].strip()
            t = timestamp(row["window_end_utc"])
            if not name or (name, t) in seen:
                raise ValueError(f"Пустое имя или дубликат, строка {reader.line_num}")
            seen.add((name, t))
            service = samples[name]
            # Используем только окна, целиком принадлежащие одной фазе.
            if begin <= t - window and t <= start:
                phase = 0
            elif start <= t - window and t <= end:
                phase = 1
            else:
                continue
            for key in METRICS:
                raw = row[key].strip()
                if raw.lower() in ("", "nan", "null", "na"):
                    continue
                value = float(raw)
                if (
                    not math.isfinite(value)
                    or value < 0
                    or (key == "error_fraction" and value > 1)
                ):
                    raise ValueError(f"Строка {reader.line_num}: {key}={raw}")
                service[key][phase].append(value)
    if not samples:
        raise ValueError("Пустой metrics.csv")
    return samples


def rank(samples, floors):
    results = []
    for name in sorted(samples):
        row = dict(rank=None, service=name, score=None, driver=None, metrics_used=0)
        scores = {}
        for key in METRICS:
            normal, incident = samples[name][key]
            row[key + "_normal_n"] = len(normal)
            row[key + "_incident_n"] = len(incident)
            floor = floors[key]
            row[key + "_floor"] = floor
            row[key + "_score"] = None
            if len(normal) < 3 or not incident:
                continue
            mean = statistics.mean(normal)
            scale = max(statistics.stdev(normal), floor)
            # У трафика учитываем падение и рост, у задержки и ошибок только рост.
            if key == "requests_per_second":
                delta = max(abs(v - mean) for v in incident)
            else:
                delta = max(0.0, max(incident) - mean)
            if delta < 1e-12:
                delta = 0.0
            scores[key] = delta / scale
            row[key + "_score"] = scores[key]
        if scores:
            row["metrics_used"] = len(scores)
            row["score"] = max(scores.values())
            row["driver"] = "+".join(
                k for k, v in scores.items() if v == row["score"] and v > 0
            )
        results.append(row)
    results.sort(
        key=lambda r: r["score"] if r["score"] is not None else -1, reverse=True
    )
    for i, row in enumerate(results):
        if row["score"] is None:
            continue
        if not i or row["score"] != results[i - 1]["score"]:
            position = i + 1
        row["rank"] = position
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Папка с metrics.csv и incident.json")
    parser.add_argument("--latency-floor", type=float, default=1.0, help="мс")
    parser.add_argument(
        "--error-floor", type=float, default=0.01, help="доля, 0.01 = 1 п.п."
    )
    parser.add_argument("--rps-floor", type=float, default=0.1, help="запросов/с")
    args = parser.parse_args()
    floors = dict(zip(METRICS, (args.latency_floor, args.error_floor, args.rps_floor)))
    if any(not math.isfinite(v) or v <= 0 for v in floors.values()):
        parser.error("Нижние границы должны быть конечными и положительными")
    try:
        meta = json.loads((args.run / "incident.json").read_text(encoding="utf-8"))
        results = rank(read_run(args.run, meta), floors)
        if all(r["score"] is None for r in results):
            raise ValueError(
                "Нет полных окон с данными для оценки. Проверьте даты и окно."
            )
        output = args.run / "ranking_multi.csv"
        with tempfile.TemporaryDirectory(dir=args.run) as tmp:
            file = Path(tmp) / output.name
            with file.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=results[0].keys())
                writer.writeheader()
                writer.writerows(results)
            file.replace(output)
    except (OSError, ValueError, KeyError, TypeError, csv.Error) as exc:
        parser.error(str(exc))
    print("Место  Сервис                 Балл    Метрик   Главный признак")
    for row in results:
        score = "—" if row["score"] is None else format(row["score"], ".3f")
        print(
            f"{row['rank'] or '—':>4}   {row['service']:<20} {score:>9}   "
            f"{row['metrics_used']}/3     {row['driver'] or '—'}"
        )
    print(output)
    # Правильный ответ используется только после расчёта рейтинга.
    source = meta.get("source")
    if source:
        place = next((r["rank"] for r in results if r["service"] == source), None)
        print(f"Источник {source}, место: {place or 'нет оценки'}")


if __name__ == "__main__":
    main()
