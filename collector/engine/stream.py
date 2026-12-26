import gzip, json, sqlite3, threading, time, subprocess
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime
from urllib.request import Request
import timing as tm
import otlp_batch
import cgroups, app_logs, monitor, otel_rca_v2 as prom
from protocol import SERVICES
from control import HTTP, PREFIX, stop


def db(folder):
    c = sqlite3.connect(folder / "data.sqlite", timeout=30)
    c.execute("pragma synchronous=FULL")
    return c


def init(folder):
    folder.mkdir(parents=True, exist_ok=True)
    with closing(db(folder)) as c:
        c.executescript("""pragma journal_mode=WAL;
        create table if not exists packets(id integer primary key, kind text, lo real, hi real, body blob, n integer, written real);
        create index if not exists time_idx on packets(kind,hi,lo);""")


def write(folder, kind, lo, hi, rows):
    data = gzip.compress(
        json.dumps(
            rows, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        ).encode(),
        1,
        mtime=0,
    )
    with closing(db(folder)) as c, c:
        c.execute(
            "insert into packets(kind,lo,hi,body,n,written) values (?,?,?,?,?,?)",
            (kind, lo, hi, data, len(rows), time.time()),
        )


def read(folder, kind, lo, hi):
    with closing(db(folder)) as c:
        for (body,) in c.execute(
            "select body from packets where kind=? and hi>=? and lo<=? order by id",
            (kind, lo, hi),
        ):
            for row in json.loads(gzip.decompress(body)):
                t = row["t"]
                if lo <= t < hi:
                    yield row


def kpoint(line):
    if not line.startswith(b"{"):
        return
    p = json.loads(line)
    metric = p.get("metric")
    if p.get("type") != "Point" or metric not in (
        "http_req_duration",
        "dropped_iterations",
        "iterations",
    ):
        return
    d = p["data"]
    tags = d["tags"]
    t = datetime.fromisoformat(d["time"].replace("Z", "+00:00")).timestamp()
    return dict(
        t=t,
        metric=metric,
        value=d["value"],
        scenario=tags["scenario"],
        name=tags.get("name"),
        code=int(tags.get("status") or 0),
    )


def kstats(rows):
    by = {}
    for r in rows:
        key = r["scenario"]
        a = by.setdefault(key, dict(n=0, ok=0, dropped=0, iterations=0, ms=[]))
        if r["metric"] == "dropped_iterations":
            a["dropped"] += int(r["value"])
        elif r["metric"] == "iterations":
            a["iterations"] += int(r["value"])
        elif r["name"] != "add":
            a["n"] += 1
            a["ok"] += 200 <= r["code"] < 300
            a["ms"].append(r["value"])
    for a in by.values():
        times = sorted(a.pop("ms"))
        a["p95_ms"] = times[int(0.95 * (len(times) - 1))] if times else None
    return by


class AppOOM(RuntimeError):
    pass


def detect_restart(name, old, new, folder, previous):
    if (
        new
        and new.get("uid") == old["uid"]
        and new.get("resource_profile") != old.get("resource_profile")
    ):
        raise RuntimeError("Ресурсы изменены во время сбора " + name)
    if new and all(new.get(k) == old[k] for k in ("uid", "ip", "restarts")):
        return
    from capture import dump

    event = dict(
        t=time.time(), pod=name, before=old, after=new, previous_sample=previous
    )
    dump(folder / ("restart-" + str(time.time_ns()) + ".json"), event)
    if (
        new
        and name.rsplit("-", 2)[0] in SERVICES
        and new.get("uid") == old["uid"]
        and new.get("restarts", 0) > old["restarts"]
        and "OOMKilled" in new.get("last", [])
    ):
        raise AppOOM("OOMKilled " + name + " — " + str(folder))
    raise RuntimeError("Смена или перезапуск Pod " + name)


class Stream:
    def __init__(self, folder, url, tap, token):
        init(folder)
        self.folder, self.url, self.tap, self.token = folder, url, tap, token
        self.t0 = int(time.time())
        self.last_span = self.t0
        self.otlp = {}
        self.clock = time.time() - time.monotonic()
        self.stopping = threading.Event()
        self.errors = []
        self.mark = {k: self.t0 for k in ("pods", "k6", "logs", "metrics", "spans")}
        self.process = None
        self.initial = monitor.pods()
        self.roster = app_logs.roster(self.initial)
        if set(self.roster) != set(SERVICES):
            raise RuntimeError("Состав Pod изменился")

    def __enter__(self):
        def launch(f):
            try:
                f()
            except Exception as e:
                if not self.stopping.is_set():
                    self.errors.append((f.__name__, e))

        self.threads = [
            threading.Thread(target=launch, args=(f,), daemon=True)
            for f in (self.pods, self.k6, self.logs, self.metrics, self.spans)
        ]
        for t in self.threads:
            t.start()
        return self

    def __exit__(self, *args):
        self.stopping.set()
        if self.process:
            stop(self.process)
        for t in self.threads:
            t.join(timeout=12)
        if any(t.is_alive() for t in self.threads):
            raise RuntimeError("Не остановились фоновые сборщики")

    def check(self):
        if self.errors:
            name, exc = self.errors[0]
            if isinstance(exc, (AppOOM, otlp_batch.CaptureInterrupted)):
                raise exc
            raise RuntimeError(f"{name} {exc!r}") from exc
        if abs(time.time() - time.monotonic() - self.clock) > 1:
            raise RuntimeError("Скачок часов")
        now = time.time()
        other = {
            k: round(now - v, 2)
            for k, v in self.mark.items()
            if k != "spans" and now - v > 40
        }
        if other:
            raise otlp_batch.CaptureInterrupted(f"Отставание, с {other}")

        if now - self.last_span > 75 or now - self.mark["spans"] > 85:
            raise otlp_batch.CaptureInterrupted(
                f"OTLP не догнал поток, возраст последнего спана {now - self.last_span:.1f} с, {self.otlp}"
            )

    def wait(self, until, drain=False, callback=None):
        while time.time() < until or (drain and min(self.mark.values()) < until):
            self.check()
            if callback:
                callback()
            time.sleep(0.2)
        self.check()

    def pods(self):
        counter = cgroups.Counters()
        previous = {}
        while not self.stopping.is_set():
            ts = time.time()
            monitor.guard(self.folder, 5)
            state = monitor.pods()
            for n, p in self.initial.items():
                if (
                    n in ("rca-load", "rca-tap")
                    or n.startswith(
                        (
                            "otel-collector",
                            "prometheus-",
                            "jaeger-",
                            "kafka-",
                            "load-generator-",
                            "valkey-cart-",
                            "astronomy-db-",
                        )
                    )
                    or n.rsplit("-", 2)[0] in SERVICES
                ):
                    detect_restart(n, p, state.get(n), self.folder, previous.get(n))
            resources = monitor.resources()
            counter.sample(state, resources)
            previous = resources
            t = time.time()
            write(
                self.folder, "pods", t, t, [dict(t=t, pods=state, resources=resources)]
            )
            self.mark["pods"] = t
            self.stopping.wait(max(0.05, ts + 1.1 - time.time()))

    def k6(self):
        self.process = p = subprocess.Popen(
            [*PREFIX, "logs", "-f", "rca-load", "--tail=-1"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        try:
            rows = []
            for line in p.stdout:
                if self.stopping.is_set():
                    return
                r = kpoint(line)
                if not r:
                    continue
                rows.append(r)
                if r["t"] - rows[0]["t"] >= 0.75:
                    times = [x["t"] for x in rows]
                    write(self.folder, "k6", min(times), max(times), rows)
                    self.mark["k6"] = max(times) - 1
                    rows = []
            raise RuntimeError("k6 остановлен. kubectl logs rca-load")
        finally:
            stop(p)

    def logs(self):
        start = self.t0
        with ThreadPoolExecutor(max_workers=5) as pool:
            while not self.stopping.is_set():
                end = start + 7
                if self.stopping.wait(max(0, end + 2 - time.time())):
                    return
                rows = []
                for batch in pool.map(
                    lambda s: app_logs.fetch(self.roster[s], start, end), SERVICES
                ):
                    rows.extend(dict(r, t=r["time_ns"] / 1e9) for r in batch)
                write(self.folder, "logs", start, end, rows)
                self.mark["logs"] = start = end

    def metrics(self):
        start = self.t0
        while not self.stopping.is_set():
            end = start + 6
            if self.stopping.wait(max(0, end + 6 - time.time())):
                return
            raw_query = '{__name__=~"traces_span_metrics_duration_milliseconds_(bucket|sum|count)|traces_span_metrics_calls_total",service_name!=""}[6s]'
            raw = prom.api(self.url, "query", query=raw_query, time=end)["result"]
            by_time = {}
            for item in raw:
                for t, value in item["values"]:
                    by_time.setdefault(t, []).append([item["metric"], value])
            write(
                self.folder,
                "prom_raw",
                start,
                end,
                [dict(t=t, values=v) for t, v in by_time.items()],
            )
            for width, table in ((tm.WIDTH, "metrics"), (4, "metrics4")):
                rows, _ = prom.collect(
                    self.url,
                    start + 1 - width,
                    end,
                    window=width,
                    step=1,
                    seconds=True,
                    allow_empty=True,
                )
                data = [dict(r, t=prom.parse_time(r["window_end_utc"])) for r in rows]
                write(self.folder, table, start + 1, end, data)
            self.mark["metrics"] = start = end

    def request(self, path, body=None):
        with HTTP.open(
            Request(self.tap + path, body, headers={"X-RCA": self.token}), timeout=8
        ) as r:
            if int(r.headers.get("X-Rejects", 0)):
                raise RuntimeError("OTLP queue overflow")
            return int(r.headers.get("X-Seq", 0)), r.read()

    def spans(self):
        otlp_batch.receive(self, db)
