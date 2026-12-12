#!/usr/bin/env python3
"""
python3 otel_rca_v2.py check
python3 otel_rca_v2.py record --scenario productCatalogLockContention --source product-catalog
python3 otel_rca_v2.py export --start 2026-12-11T01:03:00+07:00 --end 2026-12-11T01:08:00+07:00
"""

import argparse
import csv
import json
import math
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import build_opener, ProxyHandler

# Порт kubectl открыт локально, системный HTTP-прокси для него не нужен.
http = build_opener(ProxyHandler({}))


def iso(ts):
    return datetime.fromtimestamp(ts, timezone.utc).isoformat()


def parse_time(value):
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        raise argparse.ArgumentTypeError("Укажите часовой пояс, например +07:00")
    return int(dt.timestamp())


def api(url, path, **params):
    endpoint = url.rstrip("/") + "/api/v1/" + path + "?" + urlencode(params)
    try:
        with http.open(endpoint, timeout=40) as response:
            result = json.load(response)
    except HTTPError as exc:
        raise ValueError(
            f"Prometheus HTTP {exc.code}: {exc.read(500).decode(errors='replace')}"
        ) from exc
    if result.get("status") != "success":
        raise ValueError(result.get("error", "Проверьте адрес Prometheus"))
    for message in result.get("warnings", []):
        print(message, file=sys.stderr)
    return result["data"]


COUNTER = "traces_span_metrics_duration_milliseconds_count"
BUCKET = "traces_span_metrics_duration_milliseconds_bucket"
FILTER = '{span_kind="SPAN_KIND_SERVER",service_name!=""}'


def diagnostics(url, end):
    print("Срез Prometheus на", iso(end))
    query = f"count by (span_kind) ({COUNTER})"
    kinds = api(url, "query", query=query, time=end)["result"]
    print(
        "Число рядов по типу спана:",
        {s["metric"].get("span_kind"): s["value"][1] for s in kinds},
    )
    for minutes in (1, 3, 5):
        query = (
            f"max by (service_name) (count_over_time({COUNTER}{FILTER}[{minutes}m]))"
        )
        result = api(url, "query", query=query, time=end)["result"]
        counts = {r["metric"]["service_name"]: int(r["value"][1]) for r in result}
        print(f"Максимум точек на один серверный ряд за {minutes} мин:", counts)


def collect(url, begin, end, window=1):
    latency = f"sum by (service_name, le) (rate({BUCKET}{FILTER}[{window}m]))"
    config = {
        "service_label": "service_name",
        "status_label": "status_code",
        "p95_ms": f"histogram_quantile(0.95, {latency})",
        "rates": f"sum by (service_name, status_code) (rate({COUNTER}{FILTER}[{window}m]))",
    }
    services = set()
    latency, rates, errors = {}, {}, {}
    status = config["status_label"]
    for field in ("p95_ms", "rates"):
        data = api(
            url,
            "query_range",
            query=config[field],
            start=begin + 60 * window,
            end=end,
            step=60,
        )
        for series in data["result"]:
            labels = series["metric"]
            name = labels[config["service_label"]]
            services.add(name)
            for timestamp, raw in series["values"]:
                value = float(raw)
                if not math.isfinite(value):
                    continue
                key = (int(timestamp), name)
                if field == "p95_ms":
                    latency[key] = value
                    continue
                rates[key] = rates.get(key, 0) + value
                code = labels.get(status, "").upper()
                if code in ("STATUS_CODE_ERROR", "ERROR", "2"):
                    errors[key] = errors.get(key, 0) + value
                elif code not in (
                    "STATUS_CODE_OK",
                    "OK",
                    "1",
                    "STATUS_CODE_UNSET",
                    "UNSET",
                    "0",
                ):
                    errors[key] = math.nan
    if not rates:
        raise ValueError(
            "Нет значений rate для SERVER. Проверьте число точек в окне, например check --window 3."
        )
    rows = []
    for ts in range(begin + 60 * window, end + 1, 60):
        for name in sorted(services):
            key = (ts, name)
            rps = rates.get(key)
            error_rate = errors.get(key, 0) / rps if rps and status else None
            if error_rate is not None and not math.isfinite(error_rate):
                error_rate = None
            rows.append(
                dict(
                    window_end_utc=iso(ts),
                    service=name,
                    p95_ms=latency.get(key),
                    requests_per_second=rps,
                    error_fraction=error_rate,
                )
            )
    return rows, config


def rank(rows, start, window=1):
    """Односторонний Max-Deviation по p95. Балл — максимальный z за инцидент."""
    result = []
    for name in sorted({r["service"] for r in rows}):
        normal, incident = [], []
        for row in rows:
            if row["service"] != name or row["p95_ms"] is None:
                continue
            ts = parse_time(row["window_end_utc"])
            # Пропускаем окна, пересекающие границу включения сбоя.
            if ts <= start:
                normal.append(row["p95_ms"])
            elif ts >= start + window * 60:
                incident.append(row["p95_ms"])
        mean = statistics.mean(normal) if normal else None
        std = statistics.stdev(normal) if len(normal) >= 2 else None
        peak = max(incident, default=None)
        score = None
        if len(normal) >= 3 and std and peak is not None:
            score = (peak - mean) / std
        result.append(
            dict(
                service=name,
                max_z=score,
                normal_mean_ms=mean,
                normal_std_ms=std,
                incident_peak_ms=peak,
                normal_minutes=len(normal),
                incident_minutes=len(incident),
            )
        )
    result.sort(
        key=lambda r: r["max_z"] if r["max_z"] is not None else -math.inf, reverse=True
    )
    for i, row in enumerate(result):
        if i == 0 or row["max_z"] != result[i - 1]["max_z"]:
            position = i + 1
        row["rank"] = position if row["max_z"] is not None else None
    return result


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def check(url, minutes, window):
    end = int(time.time())
    diagnostics(url, end)
    rows, config = collect(url, end - minutes * 60, end, window)
    print(config["p95_ms"], config["rates"], sep="\n")
    print("Сервисы с измеренным p95 за последние минуты:")
    active = {r["service"] for r in rows if r["p95_ms"] is not None}
    print(", ".join(sorted(active)))
    if not active:
        raise ValueError(
            "Нет значений p95. Проверьте генератор нагрузки и интервал сбора."
        )
    return active


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("mode", choices=["check", "record", "export"])
    parser.add_argument("--url", default="http://127.0.0.1:9090")
    parser.add_argument(
        "--baseline", type=int, default=5, help="минут до сбоя, минимум 3"
    )
    parser.add_argument(
        "--window",
        type=int,
        choices=[1, 2, 3, 4, 5],
        default=1,
        help="окно rate в минутах, шаг всегда 1 мин",
    )
    parser.add_argument("--start", type=parse_time)
    parser.add_argument("--end", type=parse_time)
    parser.add_argument("--scenario", help="название флага для разметки")
    parser.add_argument("--source", help="метка известного сервиса-источника")
    parser.add_argument("--out", type=Path, default=Path("runs"))
    args = parser.parse_args()
    if args.baseline < args.window + 2:
        parser.error("--baseline должен быть не меньше --window + 2")
    if args.mode != "export" and (args.start is not None or args.end is not None):
        parser.error("Время задаётся вручную только в режиме export")
    if args.mode == "check":
        check(args.url, args.baseline, args.window)
        return
    if args.mode == "record":
        active = check(args.url, args.baseline, args.window)
        if args.source and args.source not in active:
            raise ValueError(
                "У указанного сервиса пока нет p95. Проверьте имя и трафик."
            )
        input(
            f"После {args.baseline} мин штатной работы включите флаг и сразу нажмите Enter. "
        )
        start = int(time.time())
        print("Начало UTC", iso(start), "Через 5 мин выключите флаг.", flush=True)
        try:
            input("Сразу после выключения нажмите Enter. ")
        finally:
            print("Убедитесь, что флаг выключен.")
        end = int(time.time())
        print(
            "Для повторной выгрузки: export --window",
            args.window,
            "--baseline",
            args.baseline,
            "--start",
            iso(start),
            "--end",
            iso(end),
            flush=True,
        )
        print("Жду 45 секунд, пока поступят последние измерения.", flush=True)
        time.sleep(45)
    else:
        start, end = args.start, args.end
        if start is None or end is None:
            parser.error("Для export задайте --start и --end с часовым поясом")
    if end > time.time() or end - start < args.window * 60:
        parser.error("Нужно хотя бы одно полное окно сбоя в прошлом")
    begin = start - args.baseline * 60
    rows, config = collect(args.url, begin, end, args.window)
    ranking = rank(rows, start, args.window)
    meta = dict(
        baseline_start=iso(begin),
        start=iso(start),
        end=iso(end),
        scenario=args.scenario,
        source=args.source,
        queries=config,
        window_seconds=args.window * 60,
        step_seconds=60,
        scoring="max z of rolling server p95, sample std, min 3 normal windows",
    )
    args.out.mkdir(parents=True, exist_ok=True)
    target = args.out / f"{start}-{end}-{time.time_ns()}"
    with TemporaryDirectory(dir=args.out) as temp:
        folder = Path(temp)
        write_csv(folder / "metrics.csv", rows)
        write_csv(folder / "ranking.csv", ranking)
        (folder / "incident.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False) + "\n"
        )
        folder.rename(target)
    print("Результаты:", target)
    for item in ranking:
        value = item["max_z"]
        score = "нет оценки" if value is None else f"z={value:.2f}"
        print(item["rank"] or "—", item["service"], score)
    if args.source and not any(r["service"] == args.source for r in ranking):
        print("Внимание: сервис-источник отсутствует в выгрузке.")
    if not any(r["rank"] for r in ranking):
        raise ValueError(
            "Рейтинг пуст. Проверьте полноту обеих фаз и разброс p95 в норме."
        )


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, EOFError) as error:
        sys.exit(f"Ошибка: {error}")
