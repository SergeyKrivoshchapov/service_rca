import json, time
import yaml
from control import command
import otel_rca_v2 as prom


def adjust(raw, conn, opts):

    def child(node, key):
        choices = [v for k, v in node.value if k.value == key]
        if len(choices) != 1:
            raise RuntimeError("Неоднозначный YAML Collector")
        return choices[0]

    value = child(child(yaml.compose(raw, Loader=yaml.SafeLoader), "connectors"), conn)
    replacement = " " + json.dumps(
        {**opts, "metrics_flush_interval": "1s"}, ensure_ascii=False
    )
    new = raw[: value.start_mark.index] + replacement + raw[value.end_mark.index :]
    if raw[value.start_mark.index : value.end_mark.index].endswith(("\n", " ")):
        new = (
            raw[: value.start_mark.index]
            + replacement
            + "\n"
            + " " * value.end_mark.column
            + raw[value.end_mark.index :]
        )
    expected = yaml.safe_load(raw)
    expected["connectors"][conn] = {**opts, "metrics_flush_interval": "1s"}
    if yaml.safe_load(new) != expected:
        raise RuntimeError("Нельзя безопасно заменить YAML Collector")
    return new


def discover():
    found = []
    objects = json.loads(command("get", "daemonsets,deployments", "-o", "json"))[
        "items"
    ]
    for obj in objects:
        name = obj["metadata"]["name"]
        if not name.startswith("otel-collector"):
            continue
        workload = obj["kind"].lower() + "/" + name
        for vol in obj["spec"]["template"]["spec"].get("volumes", []):
            if "configMap" not in vol:
                continue
            cm = vol["configMap"]["name"]
            cfg = json.loads(command("get", "configmap", cm, "-o", "json"))
            for key, raw in cfg.get("data", {}).items():
                try:
                    doc = yaml.safe_load(raw)
                except yaml.YAMLError:
                    continue
                if not isinstance(doc, dict):
                    continue
                pipes = (
                    doc.get("service", {}).get("pipelines", {})
                    if isinstance(doc.get("service"), dict)
                    else {}
                )
                for conn in doc.get("connectors") or {}:
                    if conn.split("/")[0] not in ("spanmetrics", "span_metrics"):
                        continue
                    if not any(
                        k.startswith("traces") and conn in v.get("exporters", [])
                        for k, v in pipes.items()
                    ):
                        continue
                    opts = doc["connectors"][conn] or {}
                    previous = opts.get("metrics_flush_interval", "60s")
                    doc["connectors"][conn] = {**opts, "metrics_flush_interval": "1s"}
                    new = raw if previous == "1s" else adjust(raw, conn, opts)
                    found.append(
                        dict(
                            workload=workload,
                            cm=cm,
                            key=key,
                            old=raw,
                            new=new,
                            previous=previous,
                        )
                    )
    if len(found) != 1:
        raise RuntimeError(
            f"Нужно одно активное подключение span_metrics. Найдено {len(found)}. Конфигурация не изменена"
        )
    return found[0]


def change(record, undo=False):
    old, new = (record[k] for k in (("new", "old") if undo else ("old", "new")))
    if old == new:
        return
    cm = record["cm"]
    key = record["key"]
    current = json.loads(command("get", "configmap", cm, "-o", "json"))["data"][key]
    if current != new:
        if current != old:
            raise RuntimeError(
                "ConfigMap изменён извне. Откат не перезапишет чужие изменения"
            )
        patch = [
            dict(op="test", path="/data/" + key, value=old),
            dict(op="replace", path="/data/" + key, value=new),
        ]
        command(
            "patch",
            "configmap",
            cm,
            "--type=json",
            "--patch-file=/dev/stdin",
            data=json.dumps(patch).encode(),
        )
    command("rollout", "restart", record["workload"])
    command("rollout", "status", record["workload"], "--timeout=90s", timeout=100)


def verify(url, seconds=240, check=None):
    end = time.monotonic() + seconds
    query = (
        "max by(service_name) (count_over_time("
        + prom.COUNTER
        + prom.FILTER
        + "[10s]))"
    )
    while True:
        if check:
            check()
        result = prom.api(url, "query", query=query)["result"]
        counts = {
            r["metric"]["service_name"]: int(float(r["value"][1])) for r in result
        }
        if all(counts.get(k, 0) >= 8 for k in ("frontend", "product-catalog")):
            return counts
        if time.monotonic() > end:
            raise RuntimeError(
                f"Не подтверждены 8 точек за 10 с для frontend и product-catalog: {counts}"
            )
        time.sleep(5)
