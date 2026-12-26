from pathlib import Path
import argparse, gzip, json, math, os, re, sqlite3, sys, time, copy
from contextlib import closing
from decimal import Decimal

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / "engine"), str(HERE / "engine/collector")]
import runtime, monitor, cgroups
from control import command
from protocol import SERVICES
from capture import dump, load

M = 1024**2
STATE = Path("campaigns_rca/memory-plan.json")
FLOORS = {
    "checkout": 256,
    "product-catalog": 128,
    "currency": 96,
    "shipping": 96,
    "quote": 96,
}


def mib(q):
    m = re.fullmatch(r"([0-9]+(?:[.][0-9]+)?)(Ki|Mi|Gi|Ti|k|M|G|T|m)?", q)
    if not m:
        raise ValueError(f"Формат лимита {q}")
    units = {
        None: 1,
        "Ki": 1024,
        "Mi": M,
        "Gi": 1024**3,
        "Ti": 1024**4,
        "k": 1000,
        "M": 10**6,
        "G": 10**9,
        "T": 10**12,
        "m": Decimal(".001"),
    }
    return float(Decimal(m[1]) * units[m[2]] / M)


def spare():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) // 1024
    raise RuntimeError("Нет MemAvailable")


def peaks(paths):
    result = {}
    for path in paths:
        with closing(
            sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
        ) as db:
            for (body,) in db.execute(
                "SELECT body FROM packets WHERE kind='pods' ORDER BY id DESC LIMIT 3600"
            ):
                for r in json.loads(gzip.decompress(body)):
                    for name, v in r.get("resources", {}).items():
                        s = name.rsplit("-", 2)[0]
                        n = v.get("memory_current") or v.get("memory_bytes")
                        if n and s in SERVICES:
                            result[s] = max(result.get(s, 0), n / M)
    return result


def recommend(s, limit, peak, oom):
    if not limit:
        return None
    goal = max(FLOORS.get(s, 0), 96 if limit <= 64 else 0)
    if peak >= limit * 0.75:
        goal = max(goal, 1.6 * peak)
    if oom:
        goal = max(goal, 1.5 * limit)
    if goal <= limit:
        return None
    return min(math.ceil(goal / 16) * 16, math.floor(limit) + 256)


def roster():
    data = json.loads(command("get", "deployments", "-o", "json"))["items"]
    return {d["metadata"]["name"]: d for d in data if d["metadata"]["name"] in SERVICES}


def observe(uid):
    runtime.ready(list(SERVICES))
    ds = roster()
    pods = monitor.pods()
    dbs = sorted(
        Path("campaigns_rca").glob("*/sessions/*/data.sqlite"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )[:8]
    peak = peaks(dbs)
    print("Сессий SQLite", len(dbs), "до 3600 последних замеров каждой")
    meter = cgroups.Counters()
    meter.sample(pods, {})
    time.sleep(1.1)
    live = monitor.resources()
    meter.sample(pods, live)
    items = {}
    print(
        f"{'Сервис':20} {'Сейчас':>8} {'Пик*':>8} {'Лимит':>8} {'План':>8}  Последнее завершение"
    )
    for s in SERVICES:
        names = [n for n in pods if n.rsplit("-", 2)[0] == s]
        d = ds[s]
        cs = d["spec"]["template"]["spec"]["containers"]
        if len(names) != 1 or len(cs) != 1 or d["spec"].get("replicas", 1) != 1:
            raise RuntimeError("Ожидался один Pod " + s)
        name = names[0]
        v = live.get(name, {})
        now = (v.get("memory_current") or v.get("memory_bytes") or 0) / M
        if not now:
            raise RuntimeError("Нет измерений " + s)
        top = max(now, peak.get(s, 0))
        c = cs[0]
        old = c.get("resources", {}).get("limits", {}).get("memory")
        limit = mib(old) if old else None
        reasons = pods[name]["last"]
        new = recommend(s, limit, top, "OOMKilled" in reasons)
        before = c.get("resources", {})
        after = copy.deepcopy(before)
        if new:
            after["limits"]["memory"] = f"{new}Mi"

            req = (
                pods[name]["resource_profile"][c["name"]]
                .get("requests", {})
                .get("memory")
            )
            if req:
                after.setdefault("requests", {}).setdefault("memory", req)
        items[s] = dict(
            uid=d["metadata"]["uid"],
            container=c["name"],
            old=old,
            new=f"{new}Mi" if new else old,
            peak=top,
            now=now,
            reasons=reasons,
            before=before,
            after=after,
        )
        print(
            f"{s:20} {now:8.1f} {top:8.1f} {old or '-':>8} {items[s]['new'] or '-':>8}  {reasons}"
        )
    extra = sum(
        mib(i["new"]) - mib(i["old"]) for i in items.values() if i["new"] != i["old"]
    )
    print(
        "* МиБ, максимум по доступным замерам. Включает кэш при наличии memory.current."
    )
    print(f"Доступно на хосте {spare()} MiB, рост суммы лимитов {extra:.0f} MiB")
    return dict(namespace=uid, items=items)


def change(s, item, undo=False, dry=False):
    old, new = item["old"], item["new"]
    if undo:
        old, new = new, old
    if old == new:
        return
    d = json.loads(command("get", "deployment", s, "-o", "json"))
    c = d["spec"]["template"]["spec"]["containers"][0]
    if d["metadata"]["uid"] != item["uid"] or c["name"] != item["container"]:
        raise RuntimeError("Сменился Deployment " + s)
    before, after = item["before"], item["after"]
    if undo:
        before, after = after, before
    if c["resources"] == after:
        return
    if c["resources"] != before:
        raise RuntimeError("Чужое изменение ресурсов " + s)
    path = "/spec/template/spec/containers/0"
    ops = [
        dict(op="test", path="/metadata/uid", value=item["uid"]),
        dict(op="test", path=path + "/name", value=c["name"]),
        dict(op="test", path=path + "/resources", value=before),
        dict(op="replace", path=path + "/resources", value=after),
    ]
    command(
        "patch",
        "deployment",
        s,
        "--type=json",
        "-p",
        json.dumps(ops),
        *(["--dry-run=server"] if dry else []),
    )
    if not dry:
        print(s, old, "→", new, flush=True)


def apply(spec, undo=False):
    items = spec["items"]
    if set(items) != set(SERVICES):
        raise RuntimeError("Проверьте состав плана")
    for s, i in items.items():
        if i["old"] == i["new"]:
            continue
        old = mib(i["old"])
        if recommend(s, old, i["peak"], "OOMKilled" in i["reasons"]) != mib(i["new"]):
            raise RuntimeError("План изменён " + s)
    changes = [s for s in SERVICES if items[s]["old"] != items[s]["new"]]
    if not undo:
        extra = sum(mib(items[s]["new"]) - mib(items[s]["old"]) for s in changes)
        if changes and spare() < extra + 1536:
            raise RuntimeError(
                "Недостаточно запаса RAM для плана с резервом 1536 MiB. Освободите память."
            )
    for s in changes:
        change(s, items[s], undo, True)
    if not undo:
        dump(STATE, spec)
    for s in changes:
        change(s, items[s], undo)
        command("rollout", "status", "deployment/" + s, "--timeout=150s", timeout=165)
    if undo:
        STATE.rename(STATE.with_name("restored-" + str(time.time_ns()) + ".json"))
    print("Изменения проверены. Deployment в плане", len(changes))


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument(
        "action", choices=("plan", "apply", "restore"), nargs="?", default="plan"
    )
    args = p.parse_args()
    with runtime.lock():
        uid = runtime.boot()
        if args.action == "plan":
            spec = observe(uid)
            if not STATE.exists():
                dump(STATE.with_name("memory-preview.json"), spec)
            else:
                print(
                    "Для повторного apply используется ранее зафиксированный план",
                    STATE,
                )
            return
        if (
            any(Path("campaigns_rca").glob("*/active.json"))
            or json.loads(command("get", "networkchaos.chaos-mesh.org", "-o", "json"))[
                "items"
            ]
        ):
            raise RuntimeError("Сначала завершите откат активной сессии")
        if STATE.exists():
            spec = load(STATE)
            if uid != spec["namespace"]:
                raise RuntimeError("Сменился UID namespace")
            print("Используется сохранённый план", STATE)
        elif args.action == "restore":
            raise RuntimeError("Нет сохранённого плана")
        else:
            preview = STATE.with_name("memory-preview.json")
            if preview.exists():
                spec = load(preview)
                if (
                    uid != spec["namespace"]
                    or time.time() - preview.stat().st_mtime > 1800
                ):
                    raise RuntimeError("Устарел план. Повторите memory.py plan")
            else:
                spec = observe(uid)
        apply(spec, args.action == "restore")
        STATE.with_name("memory-preview.json").unlink(missing_ok=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        sys.exit(f"Ошибка — {e}")
