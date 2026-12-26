import argparse
import csv
import json
import math
import sys
from datetime import datetime, timezone
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import build_opener, ProxyHandler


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


def collect(
    url, begin, end, window=1, cache=None, step=60, seconds=False, allow_empty=False
):
    width = window if seconds else window * 60
    interval = f"{width}s" if seconds else f"{window}m"
    latency = f"sum by (service_name, le) (rate({BUCKET}{FILTER}[{interval}]))"
    config = {
        "service_label": "service_name",
        "status_label": "status_code",
        "p95_ms": f"histogram_quantile(0.95, {latency})",
        "rates": f"sum by (service_name, status_code) (rate({COUNTER}{FILTER}[{interval}]))",
    }
    extra = {"p50_ms": {}, "p99_ms": {}}
    if seconds:
        for q in (50, 99):
            config[f"p{q}_ms"] = f"histogram_quantile(0.{q}, {latency})"
    services = set()
    latency, rates, errors = {}, {}, {}
    status = config["status_label"]
    for field in ("p95_ms", "rates", *(extra if seconds else ())):
        params = dict(query=config[field], start=begin + width, end=end, step=step)

        def request():
            return api(url, "query_range", **params)

        data = cache.request("query_range", params, request) if cache else request()
        for series in data["result"]:
            labels = series["metric"]
            name = labels[config["service_label"]]
            services.add(name)
            for timestamp, raw in series["values"]:
                value = float(raw)
                if not math.isfinite(value):
                    continue
                key = (int(timestamp), name)
                if field in extra:
                    extra[field][key] = value
                    continue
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
    if not rates and allow_empty:
        from protocol import SERVICES

        services.update(SERVICES)
    if not rates and not allow_empty:
        raise ValueError(
            "Нет значений rate для SERVER. Проверьте число точек в окне, например check --window 3."
        )
    rows = []
    for ts in range(begin + width, end + 1, step):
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
                    **{k: v.get(key) for k, v in extra.items()},
                )
            )
    return rows, config


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
