import sys, os, signal, time, argparse, math, multiprocessing, hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "collector"))
sys.path.insert(0, str(HERE.parent))
import timing as tm
from contextlib import ExitStack, redirect_stdout
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from otlp_batch import CaptureInterrupted
import quality, cluster, runtime, monitor, telemetry, stream, offline, journal
from capture import dump, load
from control import forward
from otel_rca_v2 import iso
from protocol import SERVICES, PARTS, schedule


def plan(quick, lane=0):
    tm.select(True)
    jobs = {p: schedule(p) for p in PARTS}
    if lane:
        jobs = {
            p: [
                dict(j, duration=tm.DURATION, recovery=tm.RECOVERY, lane=lane)
                for j in v
                if (j["block"] - 1 + (2 if p == "test" else 0)) % 4 == lane - 1
            ]
            for p, v in jobs.items()
        }
    if quick:
        jobs = {
            "train": [
                dict(
                    next(
                        j
                        for j in jobs["train"]
                        if j["source"] == s and j["cohort"] == f
                    ),
                    block=1,
                    variant=v,
                )
                for s, f, v in [
                    ("cart", "outage", "partition"),
                    ("product-catalog", "delay", "150ms"),
                    ("mcp", "delay", "50ms"),
                ]
            ]
        }
    return jobs


def setup_plan(base, jobs, rates):
    spec = dict(
        version="rca-20h-v2",
        rates=rates,
        window=tm.WIDTH,
        step=tm.STEP,
        baseline=tm.BASE,
        duration=tm.DURATION,
        recovery=tm.RECOVERY,
        workload=journal.checksum(HERE / "workload.js"),
        jobs=jobs,
    )

    def fixed(f, data):
        if f.exists():
            if load(f) != data:
                raise RuntimeError("План изменён " + str(f))
        else:
            dump(f, data)

    fixed(base / "series.json", spec)
    for p, j in jobs.items():
        fixed(base / p / "plan.json", dict(jobs=j))


def pending(base, jobs):
    todo = []
    for p, items in jobs.items():
        for i, j in enumerate(items, 1):
            folder = base / p / f"{i:04d}"
            marker = folder / "record.json"
            if marker.exists():
                r = load(marker)
                if not (base / "sessions").exists() and (folder / "done.json").exists():
                    continue
                if (r["split"], r["id"], r["job"]) != (p, i, j) or not (
                    base / "sessions" / r["session"] / "data.sqlite"
                ).is_file():
                    raise RuntimeError("Нарушена целостность " + str(marker))
            else:
                todo.append((p, i, j))
    return todo


def bind_environment(base, uid, cfg, pods):

    images = {}
    names = set(SERVICES) | {
        "kafka",
        "astronomy-db",
        "valkey-cart",
        "load-generator",
        "prometheus",
        "jaeger",
    }
    for n, v in pods.items():
        service = n.rsplit("-", 2)[0]
        if service in names or n.startswith("otel-collector-"):
            key = "otel-collector" if n.startswith("otel-collector-") else service
            if key in images or not v["images"] or not all(v["images"]):
                raise RuntimeError("Неоднозначный образ " + key)
            images[key] = sorted(v["images"])
    if (names | {"otel-collector"}) - set(images):
        raise RuntimeError(
            "Не подтверждены образы "
            + str(sorted((names | {"otel-collector"}) - set(images)))
        )
    info = dict(
        namespace=uid,
        images=images,
        resources={
            n.rsplit("-", 2)[0]: v.get("resource_profile", {})
            for n, v in pods.items()
            if n.rsplit("-", 2)[0] in SERVICES
        },
        collector_sha256=hashlib.sha256(cfg[0]["old"].encode()).hexdigest(),
    )
    path = base / "environment.json"
    if path.exists() and load(path) != info:
        raise RuntimeError(
            "Сменились ресурсы, namespace, образы или конфигурация Collector. Проверьте environment.json и используйте отдельный --out для нового стенда."
        )
    if not path.exists():
        dump(path, info)


def pilot_forecast(base):
    paths = sorted((base / "train").glob("????/record.json"))
    if len(paths) != 3:
        return
    rows = [load(p) for p in paths]
    if len({r["session"] for r in rows}) != 1 or any(
        "recovered" not in r for r in rows
    ):
        return
    session = base / "sessions" / rows[0]["session"]
    baselines = sorted(session.glob("baseline-*.json"))
    if not baselines:
        return
    wall = rows[-1]["recovered"]["t"] - rows[0]["a"]

    cycle = max(90, (rows[-1]["recovered"]["t"] - rows[0]["recovered"]["t"]) / 2)
    extra = max(0, wall - 120 - 3 * cycle)
    hours = (72 * (120 + extra) + 432 * cycle) / 3600
    size = sum(p.stat().st_size for p in base.glob("train/**/*") if p.is_file())
    estimate = dict(
        pilot_span_s=wall,
        cycle_s=cycle,
        estimated_hours=round(hours, 2),
        projected_raw_gib=round(
            load(baselines[-1])["approx_raw_20h_gib"] * hours / 20, 2
        ),
        projected_derived_gib=round(size * 144 / 2**30, 2),
    )
    dump(base / "estimate.json", estimate)
    print(
        f"Оценка основной серии по трём пробам {hours:.1f} ч без подготовки, повторов и завершения обработки. См. estimate.json"
    )


def count(base, jobs):
    n = sum(map(len, jobs.values()))
    todo = pending(base, jobs)
    blocks = len({(p, j["block"]) for p, i, j in todo})
    left = len(todo) * (tm.DURATION + tm.RECOVERY) + blocks * tm.BASE
    print(
        f"Записано {n - len(todo)}/{n}. Собрано пакетов {len(list(base.glob('*/*/done.json')))}. Минимум ещё {left / 3600:.2f} ч без накладных расходов."
    )
    return todo


def freshness(folder, source, start, end):
    return len(
        {
            v.get("cpu_time")
            for r in stream.read(folder, "pods", start, end)
            for k, v in r["resources"].items()
            if k.rsplit("-", 2)[0] == source and v.get("cpu_time")
        }
    )


def readiness(folder, start, end, rates, baseline=None):
    k6 = stream.kstats(stream.read(folder, "k6", start, end))
    issues = []
    for k, r in rates.items():
        d = k6.get(k, {})
        if d.get("iterations", 0) < r * (end - start) * 0.65 or d.get("dropped", 0) > 0:
            issues.append("темп " + k)
        if d.get("ok", 0) < max(1, d.get("n", 0) * (0.55 if baseline else 0.80)):
            issues.append("ответы " + k)
        if baseline and (d.get("p95_ms") or 0) > max(450, baseline[k]["p95_ms"] * 4):
            issues.append("p95 " + k)
    return k6, issues


def report(folder, a, z, rates):
    quality.verify_interval(folder, a, z, rates, SERVICES)
    k6, issues = readiness(folder, a, z, rates)
    count = Counter()
    for r in stream.read(folder, "spans", a, z):
        if r["kind"] in ("SERVER", "CONSUMER"):
            count[r["service"]] += 1
    red = Counter(
        r["service"]
        for r in stream.read(folder, "metrics", a + tm.WIDTH, z + 1)
        if r["p95_ms"] != None
    )
    samples = list(stream.read(folder, "pods", a, z))
    times = {
        s: {
            key: len(
                {
                    v[key]
                    for r in samples
                    for n, v in r["resources"].items()
                    if n.rsplit("-", 2)[0] == s and v.get(key)
                }
            )
            for key in ("cpu_time", "memory_time")
        }
        for s in SERVICES
    }
    sparse = [
        s
        for s in SERVICES
        if count[s] < (z - a) * 0.5 and s not in ("agent", "chatbot", "mcp")
    ]
    if sparse:
        issues.append("мало SERVER/CONSUMER " + ",".join(sparse))
    if not any(stream.read(folder, "prom_raw", a, z)):
        issues.append("нет исходных гистограмм Prometheus")
    if not any(stream.read(folder, "logs", a, z)):
        issues.append("нет логов")
    for s in ("frontend", "product-catalog"):
        if red[s] < (z - a - tm.WIDTH + 1) * 0.8:
            issues.append("редкие RED " + s)
    if any(min(t.values()) < (z - a) * 0.45 for t in times.values()):
        issues.append("реальная частота CPU/RAM ниже 0.45 Гц")
    size = (folder / "data.sqlite").stat().st_size
    with stream.closing(stream.db(folder)) as db:
        size = (
            db.execute(
                "select sum(length(body)) from packets where written>=? and written<?",
                (a, z),
            ).fetchone()[0]
            or 0
        )
    estimate = size / (z - a)
    proposed = dict(rates)
    routes = {
        "accounting": "order",
        "fraud-detection": "order",
        "checkout": "order",
        "payment": "order",
        "email": "order",
        "shipping": "ship",
        "quote": "ship",
        "image-provider": "image",
        "recommendation": "recommend",
        "ad": "ad",
        "currency": "currency",
        "cart": "cart",
        "product-catalog": "browse",
    }
    overloaded = any(v["dropped"] for v in k6.values())
    if overloaded:
        proposed = {k: max(1, round(v * 0.7)) for k, v in rates.items()}
    else:
        for route in {routes[s] for s in sparse if s in routes}:
            proposed[route] = min(16, 2 * rates[route])
    if sum(proposed.values()) <= 65:
        dump(folder / "suggested_rates.json", proposed)
    out = dict(
        k6=k6,
        server_consumer=count,
        red=red,
        unique_resource_times=times,
        issues=issues,
        from_utc=iso(a),
        to_utc=iso(z),
        approx_raw_20h_gib=estimate * 72000 / 2**30,
    )
    path = folder / f"baseline-{a}.json"
    dump(path, out)
    print(
        f"Норма {path}. Прогноз БД за 20 ч около {out['approx_raw_20h_gib']:.1f} GiB. Минимум уникальных точек CPU за {z - a} с — {min(t['cpu_time'] for t in times.values())}"
    )
    if issues:
        raise RuntimeError("Проверка нагрузки — " + ", ".join(issues))
    return k6


def target_stats(folder, start, end, service):

    if service in ("mcp", "chatbot", "agent"):
        values = [
            (r["value"], not 200 <= r["code"] < 300)
            for r in stream.read(folder, "k6", start, end)
            if r["metric"] == "http_req_duration"
            and r["scenario"] == service
            and r["t"] - r["value"] / 1000 >= start
        ]
    else:
        values = [
            (
                (x["end_ns"] - x["start_ns"]) / 1e6,
                x["status"] in ("ERROR", "STATUS_CODE_ERROR", "2", 2),
            )
            for x in stream.read(folder, "spans", start, end)
            if x["service"] == service
            and x["kind"] in ("SERVER", "CONSUMER")
            and x["start_ns"] >= start * 10**9
        ]
    n = len(values)
    return dict(
        n=n,
        rps=n / (end - start),
        p95_ms=sorted(x for x, _ in values)[math.ceil(0.95 * n) - 1] if n else None,
        errors=sum(e for _, e in values) / n if n else None,
    )


def restored(ref, sample):
    return (
        ref["n"] >= 10
        and sample["n"] >= 3
        and sample["rps"] >= ref["rps"] * 0.5
        and sample["errors"] <= ref["errors"] + 0.1
        and sample["p95_ms"] <= max(100, ref["p95_ms"] * 4)
    )


def recover(st, c, rates, norm, service, ref):
    next_report = c + 45
    st.wait(c + tm.RECOVERY)

    while True:
        t = int(min(time.time(), st.mark["k6"], st.mark["pods"]))
        k6, issues = readiness(st.folder, max(c, t - 6), t, rates, norm)
        pods = list(stream.read(st.folder, "pods", max(c, t - 5), t + 1))
        if not pods or any(not monitor.healthy(pods[-1]["pods"], s) for s in SERVICES):
            issues.append("готовность Pod")
        prev, prior = readiness(st.folder, max(c, t - 12), t - 6, rates, norm)
        issues.extend(prior)

        stop = int(min(st.mark["spans"], st.mark["metrics"], t))
        if stop < c + 10:
            issues.append("ожидание экспорта")
        else:
            recent = Counter(
                x["service"]
                for x in stream.read(st.folder, "spans", stop - 10, stop)
                if x["kind"] in ("SERVER", "CONSUMER")
            )
            for name in (
                "frontend",
                "product-catalog",
                "checkout",
                "accounting",
                "fraud-detection",
            ):
                if not recent[name]:
                    issues.append("нет новых спанов " + name)
        if stop >= c + 16 and t - stop <= 20 and not issues:
            samples = [
                target_stats(st.folder, u, u + 8, service)
                for u in (stop - 16, stop - 8)
            ]
            if all(restored(ref, x) for x in samples):
                confirmed = int(time.time())
                print(
                    "Восстановление", service, confirmed - c, "с", samples, flush=True
                )
                return dict(
                    t=confirmed,
                    seconds=confirmed - c,
                    observed_until=stop,
                    reference=ref,
                    target=samples,
                    k6=k6,
                    prior=prev,
                    active=dict(recent),
                )
            issues.append("цель " + service + " " + str(samples))
        elif stop < c + 16 or t - stop > 20:
            issues.append("ожидание двух окон цели")
        now = time.time()
        if now >= next_report or now >= c + 300:
            routes = {msg.split()[-1] for msg in issues if msg.split()[-1] in rates}
            codes = {k: Counter() for k in routes}
            for row in stream.read(st.folder, "k6", max(c, t - 12), t):
                k = row["scenario"]
                if (
                    k in codes
                    and row["metric"] == "http_req_duration"
                    and row.get("name") != "add"
                ):
                    codes[k][row["code"]] += 1
            info = dict(
                elapsed=int(now - c),
                issues=sorted(set(issues)),
                service=service,
                routes={
                    k: dict(
                        http=dict(codes[k]),
                        prior=prev.get(k),
                        latest=k6.get(k),
                        p95_limit=max(450, norm[k]["p95_ms"] * 4),
                    )
                    for k in sorted(routes)
                },
            )
            dump(st.folder / f"recovery-check-{c}-{int(now)}.json", info)
            print("Ожидание восстановления", info, flush=True)
            next_report = now + 15
        if now >= c + 300:
            raise quality.Incomplete(
                "Нет восстановления за 300 с " + str(sorted(set(issues)))
            )
        st.wait(time.time() + 2)


def confirm_injection(owner, job, st, event_path):

    obj = cluster.create(cluster.chaos(owner, job, st.initial))
    uid = obj["metadata"]["uid"]
    start = time.monotonic()
    history = []
    diag = event_path.with_name("chaos-" + event_path.name)
    while True:
        st.check()
        obj = cluster.get(cluster.CHAOS, cluster.NAME)
        if not obj:
            dump(diag, dict(uid=uid, history=history, missing=True))
            raise quality.Incomplete("Объект NetworkChaos исчез до подтверждения")
        meta = obj["metadata"]
        if (
            meta.get("uid") != uid
            or meta.get("annotations", {}).get(cluster.TAG) != owner
        ):
            raise RuntimeError("Сменился владелец или UID NetworkChaos")
        status = obj.get("status") or {}
        cond = {v["type"]: v["status"] for v in status.get("conditions", [])}
        elapsed = time.monotonic() - start
        if not history or cond != history[-1]["conditions"]:
            history.append(dict(seconds=round(elapsed, 3), conditions=cond))
        if elapsed >= 20 or meta.get("deletionTimestamp"):
            dump(diag, dict(uid=uid, elapsed=elapsed, history=history, status=status))
            raise quality.Incomplete(
                f"Нет своевременного подтверждения Chaos Mesh {cond}, см. {diag}"
            )
        if cond.get("AllInjected") == "True" and cond.get("AllRecovered") != "True":
            return dict(uid=uid, elapsed=elapsed, history=history)
        time.sleep(0.5)


def post(base, record):
    parent = base / record["split"] / f"{record['id']:04d}"
    with (parent / "build.log").open("w") as f, redirect_stdout(f):
        offline.build_one(base, record)
    return load(parent / "done.json")["status"]


def acquire(base, todo, st, owner, rates, deadline, pool):
    waitlist = []
    futures = []

    def flush():
        while waitlist and min(st.mark.values()) >= waitlist[0]["recovered"]["t"]:
            r = waitlist.pop(0)
            p = base / r["split"] / f"{r['id']:04d}"
            st.check()
            r["watermarks"] = dict(st.mark)
            r["unique_cpu"] = freshness(
                st.folder, r["job"]["source"], r["b"], r["b"] + tm.DURATION
            )
            r["checks"] = {
                phase: quality.verify_interval(st.folder, x, y, rates, st.roster)
                for phase, x, y in [
                    ("incident", r["b"], r["b"] + tm.DURATION),
                    ("recovery", r["c"], r["recovered"]["t"]),
                ]
            }
            r["k6_incident"] = r["checks"]["incident"]["k6"]
            if not r["k6_incident"] or not any(
                stream.read(st.folder, "prom_raw", r["b"], r["b"] + tm.DURATION)
            ):
                raise RuntimeError("Не подтверждён сбор k6 или Prometheus")
            dump(p / "record.json", r)
            print(
                "Записано",
                r["split"],
                r["id"],
                "точек CPU",
                r["unique_cpu"],
                "пропусков k6",
                sum(x["dropped"] for x in r["k6_incident"].values()),
            )
            futures.append((r, pool.submit(post, base, r)))
        while futures and futures[0][1].done():
            r, f = futures.pop(0)
            print("Обработано", r["split"], r["id"], f.result())

    current = None
    for part, i, j in todo:
        flush()
        if (
            time.monotonic()
            + tm.DURATION
            + tm.RECOVERY
            + 52
            + (tm.BASE if current != (part, j["block"]) else 0)
            > deadline
        ):
            break
        if current != (part, j["block"]):
            current = part, j["block"]
            for attempt in range(1, 4):
                a = math.ceil(time.time())
                ref = "reference-" + str(time.time_ns())
                print(
                    part,
                    "блок",
                    j["block"],
                    "норма до",
                    iso(a + tm.BASE),
                    "попытка",
                    attempt,
                )
                st.wait(a + tm.BASE, True, flush)
                try:
                    norm = report(st.folder, a, a + tm.BASE, rates)
                    break
                except quality.Incomplete as err:
                    print("Норма отклонена", err)
                    dump(
                        st.folder / f"rejected-{a}.json", dict(start=a, reason=str(err))
                    )
                    if attempt == 3:
                        raise
                    if (
                        time.monotonic() + tm.BASE + tm.DURATION + tm.RECOVERY + 52
                        > deadline
                    ):
                        for _, f in futures:
                            f.result()
                        return
            flush()

        if waitlist:
            st.wait(waitlist[-1]["recovered"]["t"], True, flush)
            flush()
        while time.time() - st.mark["spans"] > 18:
            st.wait(time.time() + 0.5)
        st.check()
        if time.monotonic() + tm.DURATION + tm.RECOVERY + 52 > deadline:
            break
        from memory import spare

        if spare() < 1024:
            raise RuntimeError("Перед воздействием доступно менее 1024 MiB RAM")
        target_ref = target_stats(st.folder, a, a + tm.BASE, j["source"])
        if target_ref["n"] < 10:
            raise RuntimeError("Мало наблюдений цели в норме " + j["source"])
        parent = base / part / f"{i:04d}"
        print(
            part,
            i,
            j["scenario"],
            j["variant"],
            "осталось бюджета",
            round((deadline - time.monotonic()) / 60, 1),
            "мин",
        )
        path = parent / ("event-" + str(time.time_ns()) + ".json")
        ev = dict(
            id=i,
            split=part,
            job=j,
            session=st.folder.name,
            a=a,
            reference=ref,
            requested=time.time(),
            state="requested",
        )
        dump(path, ev)
        try:
            ev["chaos_confirmation"] = confirm_injection(owner, j, st, path)
            b = math.ceil(time.time())
            ev.update(b=b, confirmed=time.time(), state="active", checks_utc=[])
            dump(path, ev)
            for k in (*range(6, tm.DURATION, 6), tm.DURATION):
                st.wait(b + k, callback=flush)
                if not cluster.injected(owner):
                    raise quality.Incomplete("Сбой завершён раньше времени")
                ev["checks_utc"].append(iso(time.time()))
                dump(path, ev)
        finally:
            cluster.remove(cluster.CHAOS, cluster.NAME, owner)
        c = math.ceil(time.time())
        ev.update(c=c, off=time.time(), state="recovery")
        dump(path, ev)
        ev["recovered"] = recover(st, c, rates, norm, j["source"], target_ref)
        ev["state"] = "recovered"
        dump(path, ev)
        waitlist.append(ev)
    if waitlist:
        st.wait(waitlist[-1]["recovered"]["t"], True)
    flush()
    for r, f in futures:
        print("Обработано", r["split"], r["id"], f.result())


def run(args):
    base = args.out or Path("campaigns_rca") / (
        "quick_v5" if args.quick else f"lane-{args.lane}" if args.lane else "stable_v5"
    )
    jobs = plan(args.quick, args.lane)
    rates = {s: max(1, round(v * args.scale)) for s, v in cluster.RATES.items()}
    if args.rates:
        extra = load(args.rates)
        if (
            not isinstance(extra, dict)
            or not set(extra) <= set(rates)
            or any(type(v) != int or not 1 <= v <= 16 for v in extra.values())
        ):
            raise ValueError("Некорректные частоты k6")
        rates.update(extra)
    if sum(rates.values()) > 65:
        raise ValueError("Превышено 65 итераций/с на локальном стенде")
    if args.action == "status" and (base / "series.json").exists():
        spec = load(base / "series.json")
        tm.series(base)
        jobs, rates = spec["jobs"], spec["rates"]
    todo = count(base, jobs)
    if args.action in ("plan", "status"):
        print("k6", rates, "итого", sum(rates.values()), "итераций/с")
        if (base / "active.json").exists():
            print("Сохранён журнал активной сессии")
        return
    if args.action == "build":
        tm.series(base)
        offline.build(base)
        return
    deadline = time.monotonic() + args.hours * 3600
    if args.action == "collect":
        if (base / "series.json").exists() and not any(base.glob("*/*/record.json")):
            old = load(base / "series.json")
            if old["jobs"] == jobs and (
                old["rates"] != rates
                or old["workload"] != journal.checksum(HERE / "workload.js")
            ):
                (base / "series.json").rename(base / f"prior-{time.time_ns()}.json")
        setup_plan(base, jobs, rates)
        if not todo and not (base / "active.json").exists():
            return offline.build(base)
    print("Проверка локального kind-otel")
    uid = runtime.boot()
    cluster.restore(base, uid)
    if args.action == "restore":
        return
    if args.action == "collect" and not todo:
        return offline.build(base)
    monitor.guard(Path.cwd(), 5)
    from memory import spare

    if spare() < 1536:
        raise RuntimeError("До запуска освободите не менее 1536 MiB RAM")
    runtime.ready(list(SERVICES) + ["kafka", "astronomy-db", "valkey-cart"])
    cfg = cluster.inspect()
    if args.action == "check":
        print(
            "Проверены namespace, Pod, Service, Collector и dry-run NetworkChaos. Реальный трафик проверяет calibrate."
        )
        return
    if args.action == "collect":
        bind_environment(base, uid, cfg, monitor.pods())
    seconds = int(args.hours * 3600)
    folder = base / "sessions" / str(time.time_ns())
    folder.mkdir(parents=True)
    dump(
        folder / "session.json",
        dict(
            namespace=uid,
            rates=rates,
            started=time.time(),
            mode=args.action,
            transport="otlp-batch-v4",
        ),
    )
    try:
        print("Подключение OTLP и запуск k6")
        owner, token = cluster.setup(base, uid, cfg, seconds, rates)
        with ExitStack() as stack:
            url = stack.enter_context(forward("svc/prometheus", 9090))
            tap = stack.enter_context(forward("pod/rca-tap", 4318))
            st = stack.enter_context(stream.Stream(folder, url, tap, token))
            print("Проверка поступления метрик 1 Гц")
            telemetry.verify(url, check=st.check)
            st.wait(st.t0 + 10)
            if args.action == "calibrate":
                a = math.ceil(time.time())
                st.wait(a + tm.BASE, True)
                report(folder, a, a + tm.BASE, rates)
            else:
                with ProcessPoolExecutor(
                    1, mp_context=multiprocessing.get_context("spawn")
                ) as pool:
                    acquire(base, todo, st, owner, rates, deadline, pool)
    finally:
        print("Откат NetworkChaos, k6 и конфигурации Collector")
        cluster.restore(base, uid)
    if args.action == "collect":
        todo = count(base, jobs)
        offline.build(base)
        if todo:
            print("Пауза по бюджету. Повторите исходную команду.")
            return 2
        if args.quick:
            pilot_forecast(base)
        print(
            "Запись завершена",
            base,
            "См. quality.json и by_variant.csv для проверки эффекта.",
        )


def main():
    os.umask(0o077)
    sys.stdout.reconfigure(line_buffering=True)
    p = argparse.ArgumentParser()
    p.add_argument(
        "action",
        choices=["plan", "status", "check", "build", "restore", "calibrate", "collect"],
    )
    p.add_argument("--hours", type=float, default=20)
    p.add_argument("--out", type=Path)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--quick", action="store_true")
    group.add_argument("--lane", type=int, choices=(1, 2, 3, 4), default=0)
    p.add_argument("--rates", type=Path)
    p.add_argument("--scale", type=float, default=1)
    args = p.parse_args()
    if not 0.25 <= args.scale <= 2 or not 0.1 <= args.hours <= 24:
        p.error("scale 0.25–2, hours 0.1–24")

    def cancel(*a):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        raise KeyboardInterrupt

    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, cancel)
    if args.action in ("plan", "status"):
        return run(args)
    with runtime.lock():
        if args.action != "collect":
            return run(args)
        deadline = time.monotonic() + args.hours * 3600
        oom_seen = False
        for retry in range(4):
            try:
                return run(args)
            except (quality.Incomplete, CaptureInterrupted, stream.AppOOM) as err:
                if isinstance(err, stream.AppOOM):
                    if oom_seen:
                        raise RuntimeError(
                            "Повторный OOM за запуск. Проверьте ресурсы. " + str(err)
                        ) from err
                    oom_seen = True
                    monitor.guard(Path.cwd(), 5)
                    from memory import spare

                    if spare() < 1536:
                        raise RuntimeError(
                            "После OOM доступно менее 1536 MiB. " + str(err)
                        ) from err
                if retry == 3:
                    raise
                remaining = deadline - time.monotonic() - 20
                if remaining < max(360, tm.BASE + tm.DURATION + tm.RECOVERY + 120):
                    print("Пауза по бюджету", err)
                    return 2
                print(
                    "Неполная запись",
                    err,
                    "повтор с новой нормой через 20 с",
                    retry + 1,
                    "из 3",
                )
                time.sleep(20)
                args.hours = (deadline - time.monotonic()) / 3600


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit("Пауза. Повторите команду.")
    except Exception as e:
        sys.exit(f"Ошибка — {type(e).__name__} {e}. Повторите команду после проверки.")
